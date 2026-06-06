"""ADA Phase 3 (KEYSTONE) — synthesis warm-start.

Train PM.synthesize + TM1.decode so the orchestrator's instruction tokens, decoded
to soft-prompt embeddings, steer the FROZEN M1 to produce the target answer:

    query -> M1.encode -> TM1.encode (frozen) -> q_tokens
          -> PM.synthesize (TRAIN) -> instruction tokens
          -> TM1.decode (TRAIN) -> soft prompts
          -> [soft prompts | M1 prompt | target answer] through frozen M1
          -> cross-entropy on the answer tokens, backprop to synthesis + decode

Frozen: M1, M2, TM1.encode path, PM encoder/router/gate. Trainable: PM.synthesis,
TM1.out_proj. Backward runs through frozen M1 (gradient checkpointing keeps it in 16GB).

    python scripts/train_pm_synthesis.py --m1 models/m1-merged \
        --tm1 models/adapters/tm1.pt --pm models/pm/pm.pt \
        --globs data/m1_sft.jsonl --epochs 1 --accum 8
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ada.adapters import TranslationAdapter  # noqa: E402
from ada.config import ADAConfig  # noqa: E402
from ada.data import load_records, to_sft_pairs  # noqa: E402
from ada.orchestrator import PM  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="ADA synthesis warm-start (keystone)")
    ap.add_argument("--m1", default="models/m1-merged")
    ap.add_argument("--tm1", default="models/adapters/tm1.pt")
    ap.add_argument("--pm", default="models/pm/pm.pt")
    ap.add_argument("--globs", nargs="+", default=["data/m1_sft.jsonl"])
    ap.add_argument("--pm-out", default="models/pm/pm.pt")
    ap.add_argument("--tm1-out", default="models/adapters/tm1.pt")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-ans", type=int, default=160)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=-1)
    args = ap.parse_args()

    from ada.specialists import M1LanguageSpecialist

    cfg = ADAConfig.default()
    d, k, device = cfg.shared.shared_dim, cfg.shared.k_tokens, cfg.runtime.device

    pairs = to_sft_pairs(load_records(args.globs, args.limit))
    if not pairs:
        raise SystemExit(f"No pairs from {args.globs}")
    print(f"  synthesis pairs: {len(pairs)}")

    m1 = M1LanguageSpecialist(args.m1, device)
    m1.model.config.use_cache = False
    m1.model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    emb = m1.model.get_input_embeddings()

    tm1 = TranslationAdapter(m1.hidden_size, d, k,
                             specialist_input_dim=m1.hidden_size).to(device)
    tm1.load_state_dict(torch.load(args.tm1, map_location=device))
    pm = PM(d, k, cfg.pm.hidden, cfg.pm.num_routes, cfg.pm.dropout).to(device)
    pm.load_state_dict(torch.load(args.pm, map_location=device))

    # Freeze everything except PM.synthesis and TM1.out_proj (decode).
    for p in tm1.parameters():
        p.requires_grad_(False)
    for p in tm1.out_proj.parameters():
        p.requires_grad_(True)
    for p in pm.parameters():
        p.requires_grad_(False)
    for p in pm.synthesis.parameters():
        p.requires_grad_(True)

    trainable = list(pm.synthesis.parameters()) + list(tm1.out_proj.parameters())
    n_tr = sum(p.numel() for p in trainable)
    print(f"  trainable params (synthesis + decode): {n_tr:,}")
    opt = torch.optim.AdamW(trainable, lr=args.lr)

    step = 0
    opt.zero_grad()
    for epoch in range(args.epochs):
        for i, ex in enumerate(pairs):
            query, answer = ex["prompt"], ex["response"]

            with torch.no_grad():  # frozen encode path
                h, mask = m1.encode([query])
                q_tokens = tm1.encode(h.float(), mask)        # (1, K, D)

            instr = pm.synthesize(q_tokens)                    # (1, K, D)  TRAIN
            soft = tm1.decode(instr).to(torch.bfloat16)        # (1, K, H)  TRAIN

            p_ids = m1.tokenizer(m1.build_prompt(query),
                                 add_special_tokens=False)["input_ids"]
            a_ids = m1.tokenizer(answer + m1.tokenizer.eos_token,
                                 add_special_tokens=False)["input_ids"][:args.max_ans]
            p_t = torch.tensor([p_ids], device=device)
            a_t = torch.tensor([a_ids], device=device)
            with torch.no_grad():
                pa_emb = emb(torch.cat([p_t, a_t], dim=1))     # (1, Lp+La, H)

            inputs_embeds = torch.cat([soft, pa_emb], dim=1)   # (1, K+Lp+La, H)
            labels = torch.tensor(
                [[-100] * (k + len(p_ids)) + a_ids], device=device)
            attn = torch.ones(inputs_embeds.shape[:2], device=device,
                              dtype=torch.long)

            loss = m1.model(inputs_embeds=inputs_embeds, attention_mask=attn,
                            labels=labels).loss / args.accum
            loss.backward()

            step += 1
            if step % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                opt.zero_grad()
            if step % (args.accum * 10) == 0:
                print(f"  epoch {epoch} step {step}  loss={loss.item() * args.accum:.4f}")
            if 0 < args.max_steps <= step:
                break
        if 0 < args.max_steps <= step:
            break

    torch.save(pm.state_dict(), args.pm_out)
    torch.save(tm1.state_dict(), args.tm1_out)
    print(f"  Saved synthesis-trained PM -> {args.pm_out}; TM1 -> {args.tm1_out}")


if __name__ == "__main__":
    main()
