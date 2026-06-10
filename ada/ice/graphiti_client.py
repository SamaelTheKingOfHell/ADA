"""ADA — Graphiti client (temporal knowledge graph).

Routes are the documented daemon contract (ai-memory-venv/README):
    POST /v1/sessions/{id}/episodes     ingest text → entities/relationships
    POST /v1/search                     retrieve → {entities, relationships}
    GET  /v1/sessions/{id}/graph        fetch the session graph

The daemon's result→{entities, relationships} mapping may vary slightly by
graphiti-core version (the README warns of this), so response parsing here is
defensive: relationships/entities may be dicts or strings.
"""

from __future__ import annotations

from typing import Any

import httpx

from ada.representation import KnowledgeChunk


class GraphitiClient:
    def __init__(self, base_url: str, session_id: str = "ada-default",
                 timeout_s: float = 20.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.session_id = session_id
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout_s)

    # ── lifecycle ────────────────────────────────────────────────────
    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "GraphitiClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def health(self) -> bool:
        try:
            r = self._client.get("/health")
            return r.status_code < 500
        except httpx.HTTPError:
            return False

    # ── ingest (write) ───────────────────────────────────────────────
    def add_episode(self, text: str, timestamp: str | None = None) -> dict[str, Any]:
        """Add an episode to the session graph (LLM extracts entities/relationships)."""
        payload: dict[str, Any] = {"text": text}
        if timestamp:
            payload["timestamp"] = timestamp
        r = self._client.post(f"/v1/sessions/{self.session_id}/episodes", json=payload)
        r.raise_for_status()
        return r.json()

    # ── retrieve (read) ──────────────────────────────────────────────
    def search(self, query: str, top_k: int = 5) -> list[KnowledgeChunk]:
        r = self._client.post("/v1/search", json={"query": query, "limit": top_k})
        r.raise_for_status()
        return self._to_chunks(r.json(), top_k)

    # ── parsing ──────────────────────────────────────────────────────
    @staticmethod
    def _stringify_rel(rel: Any) -> str:
        if isinstance(rel, str):
            return rel
        if isinstance(rel, dict):
            # The daemon puts the human-readable edge fact in attributes.fact;
            # source/target are node UUIDs (useless as text). Prefer the fact.
            fact = (rel.get("attributes") or {}).get("fact") or rel.get("fact")
            if fact:
                return str(fact)
            s = rel.get("source") or rel.get("subject") or rel.get("from") or "?"
            p = rel.get("relationship") or rel.get("name") or rel.get("predicate") or "—"
            o = rel.get("target") or rel.get("object") or rel.get("to") or "?"
            return f"{s} {p} {o}".strip()
        return str(rel)

    @classmethod
    def _to_chunks(cls, data: dict[str, Any], top_k: int) -> list[KnowledgeChunk]:
        rels = data.get("relationships") or data.get("edges") or []
        ents = data.get("entities") or data.get("nodes") or []
        ent_names = [e.get("name", str(e)) if isinstance(e, dict) else str(e)
                     for e in ents]
        rel_texts = [cls._stringify_rel(r) for r in rels]

        if rel_texts:
            return [
                KnowledgeChunk(
                    text=t,
                    score=float(rels[i].get("score", 0.0)) if isinstance(rels[i], dict) else 0.0,
                    source="graphiti",
                )
                for i, t in enumerate(rel_texts[:top_k])
            ]
        # No relationships → fall back to a single entity-list chunk.
        if ent_names:
            return [KnowledgeChunk(text=", ".join(ent_names[:top_k]),
                                   source="graphiti", entities=ent_names[:top_k])]
        return []
