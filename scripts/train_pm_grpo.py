"""ADA Phase 3 (GRPO) — train the PM memory controller with reinforcement.

Per MemFactory / Memory-R1: the controller decides *whether to recall* and *which
route* to take; reward comes from the **decoded answer** (token-F1) minus a penalty
for unnecessary recalls. We use GRPO-style group-relative advantages.

Formulation: the stochastic actions are discrete — route ~ Categorical(route_logits)
and recall ~ Bernoulli(recall_prob). Their log-probs flow to the PM, so the router +
memory gate get policy gradients. Synthesis/generation run frozen inside each rollout
(no grad) to compute reward; the synthesis head is a supervised warm-start (separate),
not optimized here.

    python scripts/train_pm_grpo.py --config ada.json --weights models/pm \
        --dataset "D:/.../SMAI/corpus/benchmark/canarim_benchmark_1k.jsonl"

HEAVY: G generations per query. Requires trained M1/M2/adapters + a routing-warm PM.
Run on the RTX 3060 (12 GB).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.distributions import Bernoulli, Categorical

try:  # Windows consoles default to cp1252; our output (incl. PT-BR) is UTF-8
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ada.config import ADAConfig, ROUTE_LABELS  # noqa: E402
from ada.data import load_canarim  # noqa: E402
from ada.eval.harness import token_f1  # noqa: E402


@torch.no_grad()
def rollout(pipe, query: str, q_tokens: torch.Tensor, route: str,
            do_recall: bool, max_new_tokens: int) -> str:
    """Decode an answer under forced (route, recall) decisions."""
    specialist_tokens = []
    if route in ("M2", "M1+M2"):
        h2, m2mask = pipe.m2.encode([query])
        specialist_tokens.append(pipe.tm2.encode(h2.float(), m2mask))
    ice_context = pipe.memory.as_context(query) if (route == "ICE" or do_recall) else ""
    instruction = pipe.pm.synthesize(q_tokens, *specialist_tokens)
    soft_prompts = pipe.tm1.decode(instruction)
    prompt = pipe.m1.build_prompt(query, ice_context)
    return pipe.m1.generate_with_prefix(soft_prompts, prompt, max_new_tokens)


def main() -> None:
    ap = argparse.ArgumentParser(description="ADA Phase 3 — PM GRPO memory controller")
    ap.add_argument("--config", help="ADAConfig JSON (must set specialists.m2_model)")
    ap.add_argument("--weights", required=True, help="dir with tm1/tm2/pm .pt")
    ap.add_argument("--dataset", required=True, help="jsonl with query/reference")
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--recall-penalty", type=float, default=0.1)
    ap.add_argument("--entropy-coef", type=float, default=0.01)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    from ada.pipeline import ADAPipeline

    cfg = ADAConfig.load(args.config) if args.config else ADAConfig.default()
    pipe = ADAPipeline.from_config(cfg, weights_dir=args.weights)
    rows = load_canarim(args.dataset, args.limit)
    if not rows:
        raise SystemExit(f"No eval rows in {args.dataset}")
    print(f"  GRPO dataset: {len(rows)} queries, group={args.group_size}")

    pm = pipe.pm
    opt = torch.optim.AdamW(pm.parameters(), lr=args.lr)
    ice_idx = ROUTE_LABELS.index("ICE")

    for epoch in range(args.epochs):
        running = 0.0
        for n, row in enumerate(rows, 1):
            query, ref = row["query"], row["reference"]
            q_tokens = pipe._query_tokens(query)  # (1, K, D)

            # PM distributions (with grad).
            route_logits = pm.route(q_tokens)            # (1, R)
            recall_prob = pm.should_recall(q_tokens)     # (1,)
            route_dist = Categorical(logits=route_logits.expand(args.group_size, -1))
            recall_dist = Bernoulli(recall_prob.expand(args.group_size))

            route_a = route_dist.sample()                # (G,)
            recall_a = recall_dist.sample()              # (G,)
            logp = route_dist.log_prob(route_a) + recall_dist.log_prob(recall_a)

            rewards = []
            for g in range(args.group_size):
                route = ROUTE_LABELS[int(route_a[g])]
                do_recall = bool(recall_a[g] > 0.5)
                ans = rollout(pipe, query, q_tokens, route, do_recall,
                              args.max_new_tokens)
                r = token_f1(ans, ref)
                if do_recall and int(route_a[g]) != ice_idx:
                    r -= args.recall_penalty  # discourage gratuitous recall
                rewards.append(r)
            rewards = torch.tensor(rewards, device=logp.device)

            adv = (rewards - rewards.mean()) / (rewards.std() + 1e-6)  # group-relative
            loss = -(adv.detach() * logp).mean() \
                - args.entropy_coef * (route_dist.entropy().mean()
                                       + recall_dist.entropy().mean())

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pm.parameters(), 1.0)
            opt.step()

            running += rewards.mean().item()
            if n % 20 == 0:
                print(f"  epoch {epoch} [{n}/{len(rows)}]  "
                      f"mean_reward={running / n:.3f}  loss={loss.item():.4f}")

    out = Path(args.weights) / "pm.pt"
    torch.save(pm.state_dict(), out)
    print(f"  Saved GRPO-tuned PM → {out}")


if __name__ == "__main__":
    main()
