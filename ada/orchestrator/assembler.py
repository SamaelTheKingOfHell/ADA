"""ADA — the executive token-assembler (ARCHITECTURE.md §6).

The PM's keystone faculty: assemble the output by *copying* exact tokens (numbers, code,
facts) straight from a specialist, while *drawing* fluent language from M1 — instead of
making M1 regenerate the answer from a fuzzy hint (which loses exact symbols: M2 92% →
ADA 75%). M1 is frozen; only the small copy-gate trains.

Two modes:
  - `assemble_deterministic` : M1 explains; the exact answer span is COPIED verbatim.
    Immediately usable — validates the copy principle.
  - `assemble_gated`         : per-token copy-gated decode over frozen M1 (the learned
    executive). A `CopyGate` decides, per position, copy-from-source vs generate-from-M1.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class CopyGate(nn.Module):
    """Per-token decision: emit a copied source token, or M1's own prediction."""

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden, hidden // 2), nn.GELU(),
            nn.Linear(hidden // 2, 1))

    def forward(self, h: torch.Tensor) -> torch.Tensor:  # h: (..., H) -> logit
        return self.net(h).squeeze(-1)


class TokenAssembler:
    def __init__(self, m1, gate: CopyGate | None = None) -> None:
        self.m1 = m1            # frozen language specialist (Specialist wrapper)
        self.gate = gate

    @torch.no_grad()
    def assemble_deterministic(self, prompt: str, copy_text: str,
                               max_new_tokens: int = 256) -> str:
        """M1 supplies the language; `copy_text` (e.g. M2's exact answer) is placed
        verbatim — copied, never re-derived."""
        body = self.m1.generate(prompt, max_new_tokens=max_new_tokens).strip()
        return f"{body}\nResposta: {copy_text}".strip()

    @torch.no_grad()
    def assemble_gated(self, prompt: str, copy_source_ids: list[int],
                       max_new_tokens: int = 256, copy_threshold: float = 0.5) -> str:
        """Per-token copy-gated decode over frozen M1. `copy_source_ids` are the copy
        source (e.g. M2's solution) tokenized in M1's vocab. The gate chooses, per step,
        to advance the copy pointer or take M1's argmax."""
        assert self.gate is not None, "gated mode needs a trained CopyGate"
        dev = self.m1.device
        tok = self.m1.tokenizer
        cur = tok(prompt, return_tensors="pt").to(dev)["input_ids"]
        past, out_ids, cptr = None, [], 0
        for _ in range(max_new_tokens):
            o = self.m1.model(input_ids=cur, past_key_values=past,
                              output_hidden_states=True, use_cache=True)
            past = o.past_key_values
            h = o.hidden_states[-1][:, -1]                      # (1, H)
            g = torch.sigmoid(self.gate(h.float())).item()
            if g >= copy_threshold and cptr < len(copy_source_ids):
                nxt = int(copy_source_ids[cptr]); cptr += 1     # COPY exact token
            else:
                nxt = int(o.logits[:, -1].argmax(-1))           # M1's language token
            if nxt == tok.eos_token_id:
                break
            out_ids.append(nxt)
            cur = torch.tensor([[nxt]], device=dev)
        return tok.decode(out_ids, skip_special_tokens=True)
