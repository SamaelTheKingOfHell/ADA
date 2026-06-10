"""ADA — gateway reranker: retrieve-then-rerank for the one measured retrieval failure
(a stored fact ranked below distractors for one phrasing → M1 confabulated).

Hybrid recall OVER-FETCHES candidates; a frozen cross-scorer reorders them; top-k go to
the executive. Model: prefers `nvidia/llama-nemotron-rerank-vl-1b-v2` (Commander's pick;
VL — also the door to reranking what the eyes see in Phase 3b). The gateway has no
/v1/rerank route and doesn't list the rerank id yet, so scoring runs via ONE
chat-completion (JSON scores) over a fallback chain ending in a listed free Nemotron;
the moment the registry adds the rerank id, it is used automatically.

OPT-IN by design: reranking sends query + candidate snippets through the gateway to an
external provider. The deliberative path (manual thinking / eval) opts in — quality over
speed and exposure; plain fast chat stays local-only.
Failure mode: identity order (never worse than no reranker).
"""

from __future__ import annotations

import json
import re

import httpx

MODELS = [
    "nvidia/llama-nemotron-rerank-vl-1b-v2:free",      # the Commander's pick
    "nvidia/nvidia/llama-nemotron-rerank-vl-1b-v2",    # gateway provider spelling
    "openrouter/nvidia/nemotron-nano-9b-v2:free",      # listed, free, small
]


class LocalReranker:
    """The Commander's pick, run LOCALLY: nvidia/llama-nemotron-rerank-vl-1b-v2
    (cross-encoder, downloaded to models/reranker-vl-1b). Private — belief snippets
    never leave the machine — and no gateway latency. CPU by default so it never
    competes with M1/M2 for VRAM (ADA_RERANK_DEVICE=cuda to override). VL-capable:
    the same model can rerank what the eyes see (Phase 3b)."""

    def __init__(self, model_path: str = "models/reranker-vl-1b",
                 device: str | None = None) -> None:
        import os
        self.model_path = model_path
        self.device = device or os.environ.get("ADA_RERANK_DEVICE", "cpu")
        self._model = None

    def _ensure(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_path, trust_remote_code=True,
                                       device=self.device)
        return self._model

    def rerank(self, query: str, candidates: list[str], top_k: int | None = None) -> list[int]:
        idx = list(range(len(candidates)))
        if len(candidates) < 2:
            return idx[:top_k]
        try:
            scores = self._ensure().predict([(query, c) for c in candidates])
            order = sorted(idx, key=lambda i: -float(scores[i]))
            return order[:top_k]
        except Exception:
            return idx[:top_k]   # identity order — never worse than no reranker


class GatewayReranker:
    def __init__(self, base_url: str = "http://127.0.0.1:4827/v1",
                 api_key: str = "delegator-admin", timeout_s: float = 60.0) -> None:
        self._client = httpx.Client(base_url=base_url, timeout=timeout_s,
                                    headers={"Authorization": f"Bearer {api_key}"})
        self._model: str | None = None   # first model that answers, cached

    def _ask(self, model: str, prompt: str) -> str | None:
        try:
            r = self._client.post("/chat/completions", json={
                "model": model, "max_tokens": 120,
                "messages": [{"role": "user", "content": prompt}]})
            content = r.json()["choices"][0]["message"]["content"]
            return None if "[Delegator Error]" in content else content
        except Exception:
            return None

    def rerank(self, query: str, candidates: list[str], top_k: int | None = None) -> list[int]:
        """→ candidate indices, best first. Identity order on any failure."""
        idx = list(range(len(candidates)))
        if len(candidates) < 2:
            return idx[:top_k]
        numbered = "\n".join(f"Passage {i + 1}: {c[:300]}" for i, c in enumerate(candidates))
        prompt = (f"Query: {query}\n{numbered}\n\nScore each passage 0-10 for relevance "
                  f"to the query. Reply ONLY a JSON array of {len(candidates)} numbers.")
        content = None
        for m in ([self._model] if self._model else MODELS):
            content = self._ask(m, prompt)
            if content is not None:
                self._model = m
                break
        if content is None:
            return idx[:top_k]
        m = re.search(r"\[[\d.,\s]+\]", content)
        if not m:
            return idx[:top_k]
        try:
            scores = [float(x) for x in json.loads(m.group(0))]
        except Exception:
            return idx[:top_k]
        if len(scores) != len(candidates):
            return idx[:top_k]
        order = sorted(idx, key=lambda i: -scores[i])
        return order[:top_k]

    def close(self) -> None:
        self._client.close()
