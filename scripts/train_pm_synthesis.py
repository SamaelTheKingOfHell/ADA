"""ADA Phase 3 (KEYSTONE) — synthesis warm-start.

Train PM.synthesize + TM1.decode so the orchestrator's instruction tokens, decoded
to soft-prompt embeddings, steer the FROZEN M1 to produce the target answer:

    query -> M1.encode -> TM1.encode (frozen) -> q_tokens
          -> PM.synthesize (TRAIN) -> instruction tokens
          -> TM1.decode (TRAIN) -> soft prompts
          -> [soft prompts | M1 prompt | target answer] through frozen M1
          -> cross-entropy on the answer tokens, backprop to synthesis + decode

Frozen: M1, M2, TM1.encode path, PM encoder/router/gate. Trainable: PM.synthesis,
TM1.out_proj. Backward runs through frozen M1 (gradient checkpointing keeps it inside 12 GB).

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
    ap.add_argument("--m2", default="Qwen/Qwen2.5-Math-1.5B-Instruct")
    ap.add_argument("--tm2", default="models/adapters/tm2.pt")
    ap.add_argument("--m2-solutions", default=None,
                    help="jsonl {prompt, m2, response}: enables the M1+M2 integration path")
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

    integration = args.m2_solutions is not None
    if integration:
        import json
        data = []
        for line in Path(args.m2_solutions).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                data.append(json.loads(line))
            if args.limit and len(data) >= args.limit:
                break
    else:
        data = to_sft_pairs(load_records(args.globs, args.limit))
    if not data:
        raise SystemExit("No training data")
    print(f"  synthesis examples: {len(data)}  (integration={integration})")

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

    m2 = tm2 = None
    if integration:
        from ada.specialists import M2LogicSpecialist
        m2 = M2LogicSpecialist(args.m2, device)
        tm2 = TranslationAdapter(m2.hidden_size, d, k).to(device)
        tm2.load_state_dict(torch.load(args.tm2, map_location=device))
        tm2.eval()
        for p in tm2.parameters():
            p.requires_grad_(False)
        print("  INTEGRATION: M1 + M2 -> PM.synthesize")

    trainable = list(pm.synthesis.parameters()) + list(tm1.out_proj.parameters())
    n_tr = sum(p.numel() for p in trainable)
    print(f"  trainable params (synthesis + decode): {n_tr:,}")
    opt = torch.optim.AdamW(trainable, lr=args.lr)

    step = 0
    opt.zero_grad()
    for epoch in range(args.epochs):
        for i, ex in enumerate(data):
            query, answer = ex["prompt"], ex["response"]

            with torch.no_grad():  # frozen encode path
                h, mask = m1.encode([query])
                q_tokens = tm1.encode(h.float(), mask)        # (1, K, D)
                spec = ()
                if integration:
                    h2, m2m = m2.encode([ex["m2"]])
                    spec = (tm2.encode(h2.float(), m2m),)      # (1, K, D) M2's solution

            instr = pm.synthesize(q_tokens, *spec)             # (1, K, D)  TRAIN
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

    for out in (args.pm_out, args.tm1_out):
        Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(pm.state_dict(), args.pm_out)
    torch.save(tm1.state_dict(), args.tm1_out)
    print(f"  Saved synthesis-trained PM -> {args.pm_out}; TM1 -> {args.tm1_out}")


if __name__ == "__main__":
    main()
