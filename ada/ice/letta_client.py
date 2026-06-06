"""ADA — Letta client (stateful operational recall).

Targets the stock Letta server (documented contract: native ``/v1/agents``). The
exact archival-memory query path differs across Letta versions, so the recall
route is a single constant here — confirm/adjust against the running server.
"""

from __future__ import annotations

from typing import Any

import httpx

from ada.representation import KnowledgeChunk

# Stock-Letta archival-memory query path. CONFIRM against the deployed version.
_ARCHIVAL_PATH = "/v1/agents/{agent_id}/archival-memory"


class LettaClient:
    def __init__(self, base_url: str, timeout_s: float = 20.0) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout_s)

    def close(self) -> None:
        self._client.close()

    def health(self) -> bool:
        try:
            r = self._client.get("/v1/agents")
            return r.status_code < 500
        except httpx.HTTPError:
            return False

    def list_agents(self) -> list[dict[str, Any]]:
        r = self._client.get("/v1/agents")
        r.raise_for_status()
        data = r.json()
        return data if isinstance(data, list) else data.get("agents", [])

    def recall(self, query: str, agent_id: str, top_k: int = 5) -> list[KnowledgeChunk]:
        """Query an agent's archival memory for relevant passages."""
        r = self._client.get(
            _ARCHIVAL_PATH.format(agent_id=agent_id),
            params={"search": query, "limit": top_k},
        )
        r.raise_for_status()
        data = r.json()
        rows = data if isinstance(data, list) else data.get("passages", [])
        return [
            KnowledgeChunk(
                text=row.get("text", str(row)) if isinstance(row, dict) else str(row),
                source="letta",
                metadata=row if isinstance(row, dict) else {},
            )
            for row in rows[:top_k]
        ]
