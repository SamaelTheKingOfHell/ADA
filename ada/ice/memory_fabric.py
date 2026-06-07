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

from ada.config import ICEConfig
from ada.ice.delegator_gateway import DelegatorGateway
from ada.ice.graphiti_client import GraphitiClient
from ada.ice.letta_client import LettaClient
from ada.representation import KnowledgeChunk


class MemoryFabric:
    def __init__(self, cfg: ICEConfig | None = None) -> None:
        self.cfg = cfg or ICEConfig()
        self.gateway = DelegatorGateway(self.cfg.delegator_url, self.cfg.timeout_s)
        self.graphiti = GraphitiClient(self.cfg.graphiti_url, self.cfg.session_id,
                                       self.cfg.timeout_s)
        self.letta = LettaClient(self.cfg.letta_url, self.cfg.timeout_s)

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
        """Recall and render an injection-ready context block for M1."""
        chunks = self.recall(query, top_k)
        if not chunks:
            return ""
        body = "\n---\n".join(c.as_context() for c in chunks)
        return f"\n=== CONHECIMENTO RECUPERADO (ICE) ===\n{body}\n=====================================\n"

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
