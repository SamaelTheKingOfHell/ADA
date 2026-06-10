"""ADA — Imperial Memory Fabric facade (ICE).

Composes the Delegator gateway, Graphiti, and Letta into one ICE interface the
pipeline consumes:

    recall(query)   → list[KnowledgeChunk]   (read; injected as text)
    remember(text)  → candidate submission   (write; governed, never direct)
    health()        → component health map

Read strategy: prefer the Delegator gateway when ``use_gateway`` is set (it fans
out server-side); otherwise query Graphiti directly. Writes always go through the
gateway candidate queue.
"""

from __future__ import annotations

from typing import Any

import re

from ada.config import ICEConfig
from ada.ice.delegator_gateway import DelegatorGateway
from ada.ice.graphiti_client import GraphitiClient
from ada.ice.letta_client import LettaClient
from ada.ice.passage_store import PassageStore
from ada.representation import KnowledgeChunk

# A taught statement is "procedural" (store verbatim) if it carries a formula, code, or
# step language; otherwise it is a plain fact. Procedures don't survive graph extraction.
_PROCEDURAL = re.compile(
    r"[=+\-*/×÷]|->|=>|\bdef\b|\bfunç|\bpasso\b|\bstep\b|\bprimeiro\b|\bdepois\b|\bentão\b",
    re.IGNORECASE)


class MemoryFabric:
    def __init__(self, cfg: ICEConfig | None = None,
                 passages_path: str = "memory/ada_passages.jsonl") -> None:
        self.cfg = cfg or ICEConfig()
        self.gateway = DelegatorGateway(self.cfg.delegator_url, self.cfg.timeout_s)
        self.graphiti = GraphitiClient(self.cfg.graphiti_url, self.cfg.session_id,
                                       self.cfg.timeout_s)
        self.letta = LettaClient(self.cfg.letta_url, self.cfg.timeout_s)
        self.passages = PassageStore(passages_path)  # verbatim ICE (procedures/skills)

    # ── read ─────────────────────────────────────────────────────────
    def recall(self, query: str, top_k: int | None = None) -> list[KnowledgeChunk]:
        k = top_k or self.cfg.top_k
        try:  # ICE is best-effort — if ADA's isolated memory daemons are down, no-op
            if self.cfg.use_gateway and self.gateway.health():
                return self.gateway.recall(query, k)
            return self.graphiti.search(query, k)
        except Exception:
            return []

    def as_context(self, query: str, top_k: int | None = None) -> str:
        """Recall and render an injection-ready context block for M1 — verbatim passages
        (procedures/skills) AND graph facts, the two ICE stores unified."""
        k = top_k or self.cfg.top_k
        passages = self.passages.search(query, top_k=k)   # instant, verbatim
        chunks = self.recall(query, k)                     # graph (best-effort)
        parts = []
        if passages:
            parts.append("\n".join(f"- {t}" for t in passages))
        if chunks:
            parts.append("\n---\n".join(c.as_context() for c in chunks))
        if not parts:
            return ""
        body = "\n".join(parts)
        return f"\n=== CONHECIMENTO RECUPERADO (ICE) ===\n{body}\n=====================================\n"

    # ── teach (instant, verbatim) ────────────────────────────────────
    def learn(self, text: str, kind: str = "auto", subject: str = "taught") -> dict:
        """Teach ADA a fact or procedure — written verbatim to the passage store so it is
        recallable IMMEDIATELY (the child-learning loop). `kind`: fact|procedure|auto.
        (Graph consolidation is a separate, slow curator step — not on the live path.)"""
        if kind == "auto":
            kind = "procedure" if _PROCEDURAL.search(text) else "fact"
        units = self.passages.add(text, subject=subject)
        return {"stored": True, "store": "passage", "kind": kind, "units": units}

    # ── write (governed) ─────────────────────────────────────────────
    def remember(self, content: str, source: str = "knowledge",
                 metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        """Submit a memory candidate for curator review (never a direct write)."""
        return self.gateway.submit_candidate(content, source, metadata)

    # ── health ───────────────────────────────────────────────────────
    def health(self) -> dict[str, bool]:
        return {
            "gateway": self.gateway.health(),
            "graphiti": self.graphiti.health(),
            "letta": self.letta.health(),
        }

    def close(self) -> None:
        self.gateway.close()
        self.graphiti.close()
        self.letta.close()
