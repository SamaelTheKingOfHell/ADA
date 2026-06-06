"""ADA — TranslationAdapter: specialist hidden sequence ⇄ K shared tokens.

The two SMAI fixes, in one module:

* **Sequence-valued.** ``encode`` maps a specialist hidden-state sequence
  ``(B, T, H)`` to ``K`` shared tokens ``(B, K, D)`` via learned query tokens that
  cross-attend over the hidden states (Q-Former-style). No mean-pooling — order
  and structure survive.
* **Generation path.** ``decode`` maps shared tokens back to ``(B, K, H_in)``
  soft-prompt embeddings that condition the generator, so the orchestrator's output
  can actually drive autoregressive decoding.

Adapters are small and swappable; only they (and the PM) train — specialists stay
frozen.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class TranslationAdapter(nn.Module):
    def __init__(self, specialist_dim: int, shared_dim: int = 1024,
                 k_tokens: int = 16, n_heads: int = 8,
                 specialist_input_dim: int | None = None) -> None:
        super().__init__()
        self.specialist_dim = specialist_dim
        self.shared_dim = shared_dim
        self.k_tokens = k_tokens
        self.specialist_input_dim = specialist_input_dim or specialist_dim

        # ── encode: hidden sequence → K shared tokens ────────────────
        self.in_proj = nn.Linear(specialist_dim, shared_dim)
        self.queries = nn.Parameter(torch.randn(k_tokens, shared_dim) * 0.02)
        self.cross_attn = nn.MultiheadAttention(
            shared_dim, n_heads, batch_first=True)
        self.attn_norm = nn.LayerNorm(shared_dim)
        self.ffn = nn.Sequential(
            nn.Linear(shared_dim, shared_dim * 2),
            nn.GELU(),
            nn.Linear(shared_dim * 2, shared_dim),
        )
        self.ffn_norm = nn.LayerNorm(shared_dim)

        # ── decode: K shared tokens → K soft-prompt embeddings ───────
        self.out_proj = nn.Sequential(
            nn.Linear(shared_dim, shared_dim * 2),
            nn.GELU(),
            nn.Linear(shared_dim * 2, self.specialist_input_dim),
        )

    def encode(self, hidden: torch.Tensor,
               attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        """``(B, T, H)`` hidden states → ``(B, K, D)`` shared tokens."""
        if hidden.dim() != 3:
            raise ValueError(f"hidden must be (B, T, H); got {tuple(hidden.shape)}")
        b = hidden.size(0)
        kv = self.in_proj(hidden)                       # (B, T, D)
        q = self.queries.unsqueeze(0).expand(b, -1, -1)  # (B, K, D)

        key_padding_mask = None
        if attention_mask is not None:
            key_padding_mask = attention_mask == 0       # True = ignore

        attended, _ = self.cross_attn(q, kv, kv,
                                      key_padding_mask=key_padding_mask)
        # NOTE: do NOT residual-add the learned query `q` here. Adding it lets the
        # module emit norm(q) (a constant, input-independent vector) by driving
        # attended->0, which collapses InfoNCE to ln(N). Output must derive from the
        # input-attended values.
        x = self.attn_norm(attended)
        x = self.ffn_norm(x + self.ffn(x))
        return x                                          # (B, K, D)

    def decode(self, shared: torch.Tensor) -> torch.Tensor:
        """``(B, K, D)`` shared tokens → ``(B, K, H_in)`` soft-prompt embeddings."""
        if shared.dim() != 3:
            raise ValueError(f"shared must be (B, K, D); got {tuple(shared.shape)}")
        return self.out_proj(shared)

    def forward(self, hidden: torch.Tensor,
                attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.encode(hidden, attention_mask)
