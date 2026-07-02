"""ADA — frozen specialist base wrapper (HF Transformers).

Phase 0–3 runs specialists as PyTorch/HF models (frozen). Phase 4 swaps these for
TensorRT-LLM NVFP4 engines behind the same interface — the rest of ADA is unchanged.
"""

from __future__ import annotations

import torch

from ada.specialists.placement import GpuPlacementBudget

try:  # transformers is a heavy dep; keep import errors actionable
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "ada.specialists requires `transformers` (see requirements.txt)."
    ) from exc


class Specialist:
    """A frozen causal-LM specialist."""

    def __init__(self, model_name: str, device: str = "cuda",
                 dtype: torch.dtype = torch.bfloat16, max_seq_len: int = 2048,
                 max_vram_gb: float | None = None,
                 vram_reserve_gb: float = 1.5,
                 min_ram_reserve_gb: float = 6.0,
                 inference_quant: str = "none") -> None:
        self.model_name = model_name
        self.device = device
        self.max_seq_len = max_seq_len
        self.placement: dict[str, object] = {"mode": device}

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            fix_mistral_regex=True,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        load_kwargs: dict = {
            "dtype": dtype,
            "low_cpu_mem_usage": True,
        }
        if device == "cuda" and inference_quant == "int8":
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_enable_fp32_cpu_offload=True,
            )
        if device == "cuda" and max_vram_gb:
            budget = GpuPlacementBudget(
                max_vram_gb=max_vram_gb,
                runtime_reserve_gb=vram_reserve_gb,
                min_ram_reserve_gb=min_ram_reserve_gb,
            )
            snapshot = budget.snapshot()
            limits = snapshot.to_dict()
            load_kwargs["device_map"] = "auto"
            load_kwargs["max_memory"] = snapshot.max_memory()
            self.placement = {
                "mode": "gpu-first",
                "quantization": inference_quant,
                "before_load": limits,
            }
            print(
                f"[ADA] loading {model_name}: "
                f"{limits['gpu_budget_gb']:.2f} GB GPU budget, "
                f"{limits['cpu_budget_gb']:.2f} GB RAM budget"
            )

        self.model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
        if "device_map" not in load_kwargs:
            self.model = self.model.to(device)
        else:
            self.placement["device_map"] = {
                name: str(target)
                for name, target in getattr(self.model, "hf_device_map", {}).items()
            }
            self.device = str(self.model.get_input_embeddings().weight.device)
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

    def placement_report(self) -> dict[str, object]:
        """Return the quantization and device map used by this specialist.

        ```python
        devices = specialist.placement_report()["device_map"]
        ```
        """
        report = dict(self.placement)
        report["input_device"] = self.device
        return report
