"""ADA — M2: logic specialist.

Distilled from Nemotron Nano 2 (ModelOpt: Minitron prune + KD) in Phase 1; logic is
largely language-agnostic so the reasoning teacher transfers cleanly. ``model_name``
points at the distilled checkpoint (set in ADAConfig.specialists.m2_model).
"""

from __future__ import annotations

import torch

from ada.specialists.base import Specialist


class M2LogicSpecialist(Specialist):
    def __init__(self, model_name: str, device: str = "cuda",
                 dtype: torch.dtype = torch.bfloat16, max_seq_len: int = 2048) -> None:
        if not model_name:
            raise ValueError(
                "M2 checkpoint not set — distill from Nemotron Nano 2 (Phase 1) and "
                "set ADAConfig.specialists.m2_model to the checkpoint path."
            )
        super().__init__(model_name, device, dtype, max_seq_len)
