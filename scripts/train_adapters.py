"""ADA Phase 2 — train the translation adapters (TM1, TM2).

Cross-modal alignment (the SMAI fix): the *same text* encoded through M1→TM1 and
through M2→TM2 must map to nearby shared-token sequences (InfoNCE). This is what
makes the shared space genuinely shared and specialists swappable. Specialists are
frozen; only TM1/TM2 train.

    python scripts/train_adapters.py --m1 models/m1-ptbr --m2 models/m2-logic \
        --globs "D:/The Order's Operations/Projects/ai/SMAI/corpus/**/*.jsonl" \
        --output models/adapters --epochs 1

Deps: torch, transformers.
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
from ada.adapters import TranslationAdapter, alignment_loss  # noqa: E402
from ada.config import ADAConfig  # noqa: E402
from ada.data import SMAI_CORPUS, load_records  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="ADA Phase 2 — adapter alignment")
    ap.add_argument("--m1", default="Qwen/Qwen3-4B")
    ap.add_argument("--m2", required=True, help="distilled M2 checkpoint")
    ap.add_argument("--globs", nargs="+",
                    default=[str(SMAI_CORPUS / "**" / "*.jsonl")])
    ap.add_argument("--output", default="models/adapters")
    ap.add_argument("--tm1-init", default=None,
                    help="load an existing tm1.pt (e.g. to align a NEW M2 into it)")
    ap.add_argument("--freeze-tm1", action="store_true",
                    help="freeze TM1, train only TM2 — the modularity test (swap M2, retrain its adapter)")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)  # 1e-3 contributed to collapse
    ap.add_argument("--limit", type=int, default=50000)
    ap.add_argument("--max-steps", type=int, default=-1)
    args = ap.parse_args()

    from ada.specialists import M1LanguageSpecialist, M2LogicSpecialist

    cfg = ADAConfig.default()
    d, k = cfg.shared.shared_dim, cfg.shared.k_tokens
    device = cfg.runtime.device

    texts = [str(r.get("input", "")).strip()
             for r in load_records(args.globs, args.limit)]
    texts = [t for t in texts if t]
    if not texts:
        raise SystemExit(f"No texts from {args.globs} — check corpus paths.")
    print(f"  Alignment texts: {len(texts)}")

    m1 = M1LanguageSpecialist(args.m1, device)
    m2 = M2LogicSpecialist(args.m2, device)
    tm1 = TranslationAdapter(m1.hidden_size, d, k,
                             specialist_input_dim=m1.hidden_size).to(device)
    tm2 = TranslationAdapter(m2.hidden_size, d, k).to(device)
    if args.tm1_init:
        tm1.load_state_dict(torch.load(args.tm1_init, map_location=device))
        print(f"  loaded TM1 init from {args.tm1_init}")

    params = list(tm2.parameters())
    if args.freeze_tm1:
        for p in tm1.parameters():
            p.requires_grad_(False)
        tm1.eval()
        print("  TM1 FROZEN — training only TM2 (modularity test)")
    else:
        params += list(tm1.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)

    step = 0
    for epoch in range(args.epochs):
        for i in range(0, len(texts), args.batch_size):
            batch = texts[i:i + args.batch_size]
            if len(batch) < 2:  # InfoNCE needs ≥2 for negatives
                continue
            with torch.no_grad():  # specialists frozen — detached features
                h1, mask1 = m1.encode(batch)
                h2, mask2 = m2.encode(batch)
            sh1 = tm1.encode(h1.float(), mask1)
            sh2 = tm2.encode(h2.float(), mask2)
            loss = alignment_loss(sh1, sh2)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            step += 1
            if step % 20 == 0:
                print(f"  epoch {epoch} step {step}  align_loss={loss.item():.4f}")
            if 0 < args.max_steps <= step:
                break
        if 0 < args.max_steps <= step:
            break

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(tm1.state_dict(), out / "tm1.pt")
    torch.save(tm2.state_dict(), out / "tm2.pt")
    print(f"  Saved adapters → {out}/tm1.pt, tm2.pt")


if __name__ == "__main__":
    main()
