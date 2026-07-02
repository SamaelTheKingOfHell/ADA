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
                 dtype: torch.dtype = torch.bfloat16, max_seq_len: int = 2048,
                 max_vram_gb: float | None = None,
                 vram_reserve_gb: float = 1.5,
                 min_ram_reserve_gb: float = 6.0,
                 inference_quant: str = "none") -> None:
        if not model_name:
            raise ValueError(
                "M2 checkpoint not set — set ADAConfig.specialists.m2_model "
                "to the logic specialist (e.g. Qwen/Qwen2.5-Math-1.5B-Instruct)."
            )
        super().__init__(
            model_name, device, dtype, max_seq_len, max_vram_gb,
            vram_reserve_gb, min_ram_reserve_gb, inference_quant,
        )

    @torch.no_grad()
    def solve(self, query: str, max_new_tokens: int = 320) -> str:
        """M2 computes its solution (chat-template generation) — the 'M2 solves' step
        the integration synthesis was trained on."""
        if getattr(self.tokenizer, "chat_template", None):
            text = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": query}],
                tokenize=False, add_generation_prompt=True)
        else:
            text = query
        tok = self.tokenizer(text, return_tensors="pt", truncation=True,
                             max_length=self.max_seq_len).to(self.device)
        out = self.model.generate(**tok, max_new_tokens=max_new_tokens, do_sample=False)
        return self.tokenizer.decode(out[0][tok["input_ids"].shape[1]:],
                                     skip_special_tokens=True)
