"""ADA Phase 1 — M2 logic specialist via knowledge distillation.

Logit KD from a Nemotron Nano 2 teacher into a smaller student, on the SMAI logic
corpus (synthetic logic + NLI). Logic is largely language-agnostic, so the reasoning
teacher transfers cleanly.

    python scripts/distill_m2.py --teacher nvidia/NVIDIA-Nemotron-Nano-9B-v2 \
        --student <smaller-base> \
        --globs "D:/.../SMAI/corpus/M2/**/*.jsonl" --output models/m2-logic

Note: for a Minitron-style init, prune the teacher with NVIDIA ModelOpt
(`modelopt.torch.prune`) and pass the pruned checkpoint as --student. This script
does the distillation step; pruning is a separate ModelOpt call (Phase 4 toolchain).

KD loss = T^2 * KL(student/T || teacher/T) + alpha * CE(student, labels).
Teacher is frozen. Training deps: transformers, torch.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

try:  # Windows consoles default to cp1252; our output (incl. PT-BR) is UTF-8
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ada.data import SMAI_CORPUS, load_records, to_sft_pairs  # noqa: E402
from ada.data.sft import SFTDataset, make_collator  # noqa: E402


def kd_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor,
            labels: torch.Tensor, temperature: float, alpha: float) -> torch.Tensor:
    # Shift for causal LM next-token prediction.
    s = student_logits[:, :-1, :]
    t = teacher_logits[:, :-1, :]
    y = labels[:, 1:]
    mask = y != -100

    ce = F.cross_entropy(s.reshape(-1, s.size(-1)), y.reshape(-1),
                         ignore_index=-100)

    s_lp = F.log_softmax(s[mask] / temperature, dim=-1)
    t_p = F.softmax(t[mask] / temperature, dim=-1)
    kd = F.kl_div(s_lp, t_p, reduction="batchmean") * (temperature ** 2)
    return alpha * ce + (1 - alpha) * kd


def main() -> None:
    ap = argparse.ArgumentParser(description="ADA M2 distillation (logit KD)")
    ap.add_argument("--teacher", default="nvidia/NVIDIA-Nemotron-Nano-9B-v2")
    ap.add_argument("--student", required=True,
                    help="HF id / path of the (optionally ModelOpt-pruned) student")
    ap.add_argument("--globs", nargs="+",
                    default=[str(SMAI_CORPUS / "M2" / "**" / "*.jsonl")])
    ap.add_argument("--output", default="models/m2-logic")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--temperature", type=float, default=2.0)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    from torch.utils.data import DataLoader
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.student)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    pairs = to_sft_pairs(load_records(args.globs, args.limit))
    if not pairs:
        raise SystemExit(f"No logic pairs from {args.globs} — check corpus paths.")
    print(f"  Distillation pairs: {len(pairs)}")

    loader = DataLoader(
        SFTDataset(pairs, tok, args.max_len), batch_size=args.batch_size,
        shuffle=True, collate_fn=make_collator(tok.pad_token_id))

    teacher = AutoModelForCausalLM.from_pretrained(
        args.teacher, torch_dtype=torch.bfloat16).to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student = AutoModelForCausalLM.from_pretrained(
        args.student, torch_dtype=torch.bfloat16).to(device)

    opt = torch.optim.AdamW(student.parameters(), lr=args.lr)
    step = 0
    for epoch in range(args.epochs):
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.no_grad():
                t_logits = teacher(input_ids=batch["input_ids"],
                                   attention_mask=batch["attention_mask"]).logits
            s_logits = student(input_ids=batch["input_ids"],
                               attention_mask=batch["attention_mask"]).logits
            loss = kd_loss(s_logits, t_logits, batch["labels"],
                           args.temperature, args.alpha)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 20 == 0:
                print(f"  epoch {epoch} step {step}  loss={loss.item():.4f}")
            if 0 < args.max_steps <= step:
                break
        if 0 < args.max_steps <= step:
            break

    Path(args.output).mkdir(parents=True, exist_ok=True)
    student.save_pretrained(args.output)
    tok.save_pretrained(args.output)
    print(f"  Saved distilled M2 → {args.output}")


if __name__ == "__main__":
    main()
