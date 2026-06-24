"""ADA Phase 1 — M1 PT-BR fine-tune (Qwen3-4B SFT on the SMAI corpus).

LoRA keeps a 4B SFT inside the RTX 5070 Ti's 16 GB. The resulting adapter is merged
and later quantized to NVFP4 (scripts/quantize_export.py, Phase 4). Prompt tokens are
masked in the loss — we train only the response.

    python scripts/finetune_m1.py \
        --globs "D:/The Order's Operations/Projects/ai/SMAI/corpus/M1/**/*.jsonl" \
        --output models/m1-ptbr --epochs 1 --batch-size 4

Training deps (beyond requirements.txt): peft>=0.12.  (--max-steps for a smoke run.)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

try:  # Windows consoles default to cp1252; our output (incl. PT-BR) is UTF-8
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ada.data import SMAI_CORPUS, load_records, to_sft_pairs  # noqa: E402
from ada.data.sft import SFTDataset, make_collator  # noqa: E402

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj"]


def main() -> None:
    ap = argparse.ArgumentParser(description="ADA M1 PT-BR SFT (LoRA)")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--globs", nargs="+",
                    default=[str(SMAI_CORPUS / "M1" / "**" / "*.jsonl")])
    ap.add_argument("--output", default="models/m1-ptbr")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    from peft import LoraConfig, get_peft_model
    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                              Trainer, TrainingArguments)

    pairs = to_sft_pairs(load_records(args.globs, args.limit))
    if not pairs:
        raise SystemExit(f"No SFT pairs from {args.globs} — check corpus paths.")
    print(f"  SFT pairs: {len(pairs)}")

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # Load the FULL model onto the GPU for training. (device_map="auto" is an
    # inference helper that offloads to CPU — it tanks GPU utilization here.)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16).to(device)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM", target_modules=LORA_TARGETS))
    model.enable_input_require_grads()  # required for grad checkpointing + PEFT
    model.print_trainable_parameters()

    targs = TrainingArguments(
        output_dir=args.output, num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum, learning_rate=args.lr,
        bf16=True, logging_steps=20, save_strategy="epoch",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_steps=args.max_steps, report_to=[])
    Trainer(model=model, args=targs, train_dataset=SFTDataset(pairs, tok, args.max_len),
            data_collator=make_collator(tok.pad_token_id)).train()

    model.save_pretrained(args.output)
    tok.save_pretrained(args.output)
    print(f"  Saved LoRA adapter → {args.output}")


if __name__ == "__main__":
    main()
