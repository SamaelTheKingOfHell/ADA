"""ADA — cross-modal alignment objective for the shared space.

SMAI trained each adapter as an isolated autoencoder, so M1's and M2's spaces
never met. Here, paired shared-token sequences describing the *same concept* from
different modalities are pulled together with an InfoNCE contrastive loss — the
property that makes the shared space a real lingua franca and specialists swappable.

Combine with a light reconstruction term (decode → specialist space) during adapter
training; alignment is the term SMAI lacked.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def pool_tokens(x: torch.Tensor) -> torch.Tensor:
    """``(B, K, D)`` → ``(B, D)`` mean pool (for the contrastive comparison only)."""
    if x.dim() != 3:
        raise ValueError(f"expected (B, K, D); got {tuple(x.shape)}")
    return x.mean(dim=1)


def info_nce(a: torch.Tensor, b: torch.Tensor, temperature: float = 0.07
             ) -> torch.Tensor:
    """Symmetric InfoNCE between matched rows of ``a`` and ``b`` (both ``(B, D)``)."""
    a = F.normalize(a, dim=-1)
    b = F.normalize(b, dim=-1)
    logits = (a @ b.t()) / temperature           # (B, B)
    labels = torch.arange(a.size(0), device=a.device)
    return 0.5 * (F.cross_entropy(logits, labels)
                  + F.cross_entropy(logits.t(), labels))


def alignment_loss(shared_a: torch.Tensor, shared_b: torch.Tensor,
                   temperature: float = 0.07) -> torch.Tensor:
    """Contrastive alignment between paired shared-token sequences ``(B, K, D)``."""
    return info_nce(pool_tokens(shared_a), pool_tokens(shared_b), temperature)
