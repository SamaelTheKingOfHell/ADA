"""ADA — Delegator memory gateway (governance path for WRITES).

Per the imperial governance model, workers are read-only and memory writes are
quarantined in a pre-shared candidate queue; a curator promotes durable memories
into Letta/Graphiti. ADA therefore submits *candidates* rather than writing
directly.

The Delegator's HTTP routes below are PLACEHOLDERS to confirm against the running
Delegator API (port 4827). They are intentionally isolated as constants so wiring
is a one-line change once verified.
"""

from __future__ import annotations

from typing import Any

import httpx

from ada.representation import KnowledgeChunk

# CONFIRM against the Delegator HTTP API (maps to the store/recall MCP tools).
_CANDIDATE_PATH = "/api/memory/candidates"
_RECALL_PATH = "/api/memory/recall"


class DelegatorGateway:
    def __init__(self, base_url: str, timeout_s: float = 20.0) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout_s)

    def close(self) -> None:
        self._client.close()

    def health(self) -> bool:
        try:
            r = self._client.get("/health")
            return r.status_code < 500
        except httpx.HTTPError:
            return False

    def submit_candidate(self, content: str, source: str = "knowledge",
                         metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        """Queue a memory write for curator review (does NOT write durable memory)."""
        r = self._client.post(_CANDIDATE_PATH, json={
            "content": content, "proposedSource": source,
            "metadata": metadata or {},
        })
        r.raise_for_status()
        return r.json()

    def recall(self, query: str, top_k: int = 5) -> list[KnowledgeChunk]:
        """Recall via the gateway (fans out to Letta + Graphiti server-side)."""
        r = self._client.post(_RECALL_PATH, json={"query": query, "limit": top_k})
        r.raise_for_status()
        rows = r.json()
        rows = rows if isinstance(rows, list) else rows.get("results", [])
        return [
            KnowledgeChunk(
                text=row.get("content", str(row)) if isinstance(row, dict) else str(row),
                score=float(row.get("score", 0.0)) if isinstance(row, dict) else 0.0,
                source=row.get("source", "gateway") if isinstance(row, dict) else "gateway",
                metadata=row if isinstance(row, dict) else {},
            )
            for row in rows[:top_k]
        ]
