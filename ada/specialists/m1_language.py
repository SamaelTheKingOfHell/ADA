"""ADA — M1: language specialist (PT-BR).

Base = Qwen3-4B (resolved best open PT-BR at 4B; Apache-2.0). PT-BR fine-tune on the
SMAI corpus happens in Phase 1; this wrapper just loads the frozen model and adds a
PT-BR chat-prompt helper.
"""

from __future__ import annotations

import torch

from ada.specialists.base import Specialist

_DEFAULT_M1 = "Qwen/Qwen3-4B"


class M1LanguageSpecialist(Specialist):
    def __init__(self, model_name: str = _DEFAULT_M1, device: str = "cuda",
                 dtype: torch.dtype = torch.bfloat16, max_seq_len: int = 2048,
                 max_vram_gb: float | None = None,
                 vram_reserve_gb: float = 1.5,
                 min_ram_reserve_gb: float = 6.0,
                 inference_quant: str = "none") -> None:
        super().__init__(
            model_name, device, dtype, max_seq_len, max_vram_gb,
            vram_reserve_gb, min_ram_reserve_gb, inference_quant,
        )

    def build_prompt(self, instruction: str, context: str = "") -> str:
        """Render a PT-BR chat prompt (uses the chat template when available)."""
        user = (f"{context}\n\n{instruction}" if context else instruction).strip()
        if getattr(self.tokenizer, "chat_template", None):
            return self.tokenizer.apply_chat_template(
                [{"role": "user", "content": user}],
                tokenize=False, add_generation_prompt=True)
        return f"Pergunta: {user}\nResposta:"
