"""ADA — PM (Puppet Master): the lightweight orchestrator.

Operates over the shared, sequence-valued representation. Three competences:

* **Routing** — classify the query → M1 / M2 / M1+M2 / ICE / NONE.
* **Memory control** — decide *whether* to recall (gate) and *what* to ask
  (``ice_query`` tokens). This is the controller trained with GRPO (MemFactory /
  Memory-R1), reward = decoded-answer correctness − unnecessary-recall penalty.
* **Synthesis** — *assemble* the specialists' and knowledge token sequences into an
  ordered instruction sequence by letting K instruction queries cross-attend over
  the concatenated inputs. This is the SMAI keystone fix: assembly, not averaging.

The PM never generates text or performs logic itself — its instruction tokens
condition M1's generation (via the M1 adapter's ``decode``).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class _QueryAttention(nn.Module):
    """K learned queries cross-attend over a memory sequence → ``(B, K, D)``."""

    def __init__(self, dim: int, k: int, n_heads: int = 8) -> None:
        super().__init__()
        self.queries = nn.Parameter(torch.randn(k, dim) * 0.02)
        self.attn = nn.MultiheadAttention(dim, n_heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))
        self.ffn_norm = nn.LayerNorm(dim)

    def forward(self, memory: torch.Tensor,
                key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        q = self.queries.unsqueeze(0).expand(memory.size(0), -1, -1)
        attended, _ = self.attn(q, memory, memory,
                                key_padding_mask=key_padding_mask)
        x = self.norm(q + attended)
        return self.ffn_norm(x + self.ffn(x))


class PM(nn.Module):
    def __init__(self, shared_dim: int = 1024, k_tokens: int = 16,
                 hidden: int = 512, num_routes: int = 5, dropout: float = 0.1,
                 n_heads: int = 8, n_encoder_layers: int = 2) -> None:
        super().__init__()
        self.shared_dim = shared_dim
        self.k_tokens = k_tokens

        enc_layer = nn.TransformerEncoderLayer(
            shared_dim, n_heads, dim_feedforward=shared_dim * 2,
            dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, n_encoder_layers)

        self.route_head = nn.Sequential(
            nn.Linear(shared_dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, num_routes))
        self.memory_gate = nn.Sequential(
            nn.Linear(shared_dim, hidden), nn.GELU(), nn.Linear(hidden, 1))

        self.ice_query = _QueryAttention(shared_dim, k_tokens, n_heads)
        self.synthesis = _QueryAttention(shared_dim, k_tokens, n_heads)

    # ── shared encoder + pooling ─────────────────────────────────────
    def encode_query(self, query_tokens: torch.Tensor) -> torch.Tensor:
        return self.encoder(query_tokens)  # (B, K, D)

    @staticmethod
    def _pool(x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=1)  # (B, D) — for routing/gate decisions only

    # ── competences ──────────────────────────────────────────────────
    def route(self, query_tokens: torch.Tensor) -> torch.Tensor:
        return self.route_head(self._pool(self.encode_query(query_tokens)))

    def should_recall(self, query_tokens: torch.Tensor) -> torch.Tensor:
        h = self._pool(self.encode_query(query_tokens))
        return torch.sigmoid(self.memory_gate(h)).squeeze(-1)  # (B,)

    def ice_query_tokens(self, query_tokens: torch.Tensor) -> torch.Tensor:
        return self.ice_query(self.encode_query(query_tokens))  # (B, K, D)

    def synthesize(self, query_tokens: torch.Tensor,
                   *specialist_tokens: torch.Tensor) -> torch.Tensor:
        """Assemble an instruction sequence from query + specialist/knowledge tokens.

        ``specialist_tokens`` are any number of ``(B, K, D)`` sequences (M1, M2,
        ICE). They are concatenated along the token axis and attended over by K
        instruction queries — ordered assembly, never averaging.
        """
        ctx = self.encode_query(query_tokens)
        memory = torch.cat([ctx, *specialist_tokens], dim=1)  # (B, ΣK, D)
        return self.synthesis(memory)  # (B, K, D) instruction sequence

    def forward(self, query_tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        ctx = self.encode_query(query_tokens)
        pooled = self._pool(ctx)
        return {
            "route_logits": self.route_head(pooled),
            "recall_prob": torch.sigmoid(self.memory_gate(pooled)).squeeze(-1),
            "ice_query": self.ice_query(ctx),
        }
