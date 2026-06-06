"""ADA — SFT tokenization plumbing (prompt-masked causal-LM pairs).

Shared by the M1 fine-tune and M2 distillation scripts. Imports torch, so it is
deliberately NOT re-exported from ``ada.data.__init__`` (keeps that package torch-free).
"""

from __future__ import annotations

import torch
from torch.utils.data import Dataset


def prompt_text(tokenizer, prompt: str) -> str:
    """Render the user turn (chat template when available)."""
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True)
    return f"Pergunta: {prompt}\nResposta:"


class SFTDataset(Dataset):
    """Tokenize {prompt, response} pairs; mask prompt tokens (label = -100)."""

    def __init__(self, pairs: list[dict], tokenizer, max_len: int = 1024) -> None:
        self.pairs = pairs
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, i: int) -> dict:
        pair = self.pairs[i]
        p_ids = self.tok(prompt_text(self.tok, pair["prompt"]),
                         add_special_tokens=False)["input_ids"]
        r_ids = self.tok(pair["response"] + self.tok.eos_token,
                         add_special_tokens=False)["input_ids"]
        ids = (p_ids + r_ids)[: self.max_len]
        labels = ([-100] * len(p_ids) + r_ids)[: self.max_len]
        return {"input_ids": ids, "labels": labels}


def make_collator(pad_id: int):
    def collate(batch: list[dict]) -> dict:
        max_len = max(len(b["input_ids"]) for b in batch)
        input_ids, labels, attn = [], [], []
        for b in batch:
            pad = max_len - len(b["input_ids"])
            input_ids.append(b["input_ids"] + [pad_id] * pad)
            labels.append(b["labels"] + [-100] * pad)
            attn.append([1] * len(b["input_ids"]) + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids),
            "labels": torch.tensor(labels),
            "attention_mask": torch.tensor(attn),
        }
    return collate
