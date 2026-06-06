"""ADA — frozen specialist base wrapper (HF Transformers).

Phase 0–3 runs specialists as PyTorch/HF models (frozen). Phase 4 swaps these for
TensorRT-LLM NVFP4 engines behind the same interface — the rest of ADA is unchanged.
"""

from __future__ import annotations

import torch

try:  # transformers is a heavy dep; keep import errors actionable
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "ada.specialists requires `transformers` (see requirements.txt)."
    ) from exc


class Specialist:
    """A frozen causal-LM specialist."""

    def __init__(self, model_name: str, device: str = "cuda",
                 dtype: torch.dtype = torch.bfloat16, max_seq_len: int = 2048) -> None:
        self.model_name = model_name
        self.device = device
        self.max_seq_len = max_seq_len

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=dtype, output_hidden_states=True).to(device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)  # frozen — non-negotiable (ARCHITECTURE.md §1)

    @property
    def hidden_size(self) -> int:
        return int(self.model.config.hidden_size)

    @torch.no_grad()
    def encode(self, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Texts → ``(last_hidden (B, T, H), attention_mask (B, T))``."""
        tok = self.tokenizer(texts, return_tensors="pt", padding=True,
                             truncation=True, max_length=self.max_seq_len).to(self.device)
        out = self.model(input_ids=tok["input_ids"],
                         attention_mask=tok["attention_mask"],
                         output_hidden_states=True)
        return out.hidden_states[-1], tok["attention_mask"]

    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = 256, **kw) -> str:
        tok = self.tokenizer(prompt, return_tensors="pt", truncation=True,
                             max_length=self.max_seq_len).to(self.device)
        out = self.model.generate(**tok, max_new_tokens=max_new_tokens, **kw)
        return self.tokenizer.decode(out[0][tok["input_ids"].shape[1]:],
                                     skip_special_tokens=True)

    @torch.no_grad()
    def generate_with_prefix(self, prefix_embeds: torch.Tensor, prompt: str,
                             max_new_tokens: int = 256, **kw) -> str:
        """Generate conditioned on soft-prompt embeddings ``(1, P, H)`` prepended.

        This is how the PM's assembled instruction tokens (via the M1 adapter's
        ``decode``) steer M1's generation.
        """
        emb = self.model.get_input_embeddings()
        tok = self.tokenizer(prompt, return_tensors="pt", truncation=True,
                             max_length=self.max_seq_len).to(self.device)
        tok_emb = emb(tok["input_ids"])
        prefix = prefix_embeds.to(tok_emb.dtype).to(self.device)
        inputs_embeds = torch.cat([prefix, tok_emb], dim=1)
        attn = torch.cat([
            torch.ones(prefix.shape[:2], dtype=tok["attention_mask"].dtype,
                       device=self.device),
            tok["attention_mask"],
        ], dim=1)
        out = self.model.generate(inputs_embeds=inputs_embeds, attention_mask=attn,
                                  max_new_tokens=max_new_tokens, **kw)
        return self.tokenizer.decode(out[0], skip_special_tokens=True)
