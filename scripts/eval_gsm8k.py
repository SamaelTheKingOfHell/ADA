"""ADA — decisive GSM8K eval: M1-alone vs M2-alone vs full ADA (integration).

ADA path mirrors training: M2 solves the question -> encode M2's solution -> TM2 ->
m2_tokens; M1 encodes the question -> TM1 -> q_tokens; PM.synthesize(q_tokens,
m2_tokens) -> TM1.decode -> soft prompts -> M1 generates the final answer.

The verdict: does ADA's learned orchestration lift M1 (55%) toward M2 (87.5%)?

    python scripts/eval_gsm8k.py --weights models/pm-int --n 40
"""

from __future__ import annotations

import argparse
import re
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
from ada.data import load_records  # noqa: E402
from ada.orchestrator import PM  # noqa: E402


def gold(s: str):
    m = re.search(r"####\s*([-\d,]+)", s)
    return m.group(1).replace(",", "").strip() if m else None


def pred(s: str):
    n = re.findall(r"-?\d[\d,]*", s)
    return n[-1].replace(",", "") if n else None


def main() -> None:
    ap = argparse.ArgumentParser(description="ADA GSM8K eval")
    ap.add_argument("--m1", default="models/m1-merged")
    ap.add_argument("--m2", default="Qwen/Qwen2.5-Math-1.5B-Instruct")
    ap.add_argument("--weights", default="models/pm-int",
                    help="dir with integration-trained pm.pt + tm1.pt")
    ap.add_argument("--tm2", default="models/adapters/tm2.pt")
    ap.add_argument("--data", default="data/m2_logic_eval.jsonl")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    args = ap.parse_args()

    from ada.specialists import M1LanguageSpecialist, M2LogicSpecialist

    cfg = ADAConfig.default()
    d, k, dev = cfg.shared.shared_dim, cfg.shared.k_tokens, cfg.runtime.device
    rows = [r for r in load_records([args.data], args.n) if gold(r["output"])]
    print(f"  GSM8K eval problems: {len(rows)}")

    m1 = M1LanguageSpecialist(args.m1, dev)
    m2 = M2LogicSpecialist(args.m2, dev)
    tm1 = TranslationAdapter(m1.hidden_size, d, k,
                             specialist_input_dim=m1.hidden_size).to(dev)
    tm1.load_state_dict(torch.load(f"{args.weights}/tm1.pt", map_location=dev)); tm1.eval()
    tm2 = TranslationAdapter(m2.hidden_size, d, k).to(dev)
    tm2.load_state_dict(torch.load(args.tm2, map_location=dev)); tm2.eval()
    pm = PM(d, k, cfg.pm.hidden, cfg.pm.num_routes, cfg.pm.dropout).to(dev)
    pm.load_state_dict(torch.load(f"{args.weights}/pm.pt", map_location=dev)); pm.eval()

    def m2_solve(q: str) -> str:
        t = m2.tokenizer.apply_chat_template(
            [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
        ids = m2.tokenizer(t, return_tensors="pt").to(dev)
        with torch.no_grad():
            o = m2.model.generate(**ids, max_new_tokens=args.max_new_tokens, do_sample=False)
        return m2.tokenizer.decode(o[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)

    @torch.no_grad()
    def ada(q: str) -> str:
        sol = m2_solve(q)
        h2, a2 = m2.encode([sol]); m2_tok = tm2.encode(h2.float(), a2)
        h1, a1 = m1.encode([q]); q_tok = tm1.encode(h1.float(), a1)
        soft = tm1.decode(pm.synthesize(q_tok, m2_tok)).to(torch.bfloat16)
        return m1.generate_with_prefix(soft, m1.build_prompt(q), max_new_tokens=args.max_new_tokens)

    acc = {"M1-alone": 0, "M2-alone": 0, "ADA (M1+M2)": 0}
    for r in rows:
        g = gold(r["output"])
        if pred(m1.generate(m1.build_prompt(r["input"]), max_new_tokens=args.max_new_tokens)) == g:
            acc["M1-alone"] += 1
        if pred(m2_solve(r["input"])) == g:
            acc["M2-alone"] += 1
        if pred(ada(r["input"])) == g:
            acc["ADA (M1+M2)"] += 1

    n = len(rows)
    print("\n  === GSM8K accuracy ===")
    for name, c in acc.items():
        print(f"    {name:14s} {c}/{n} = {c / n:.1%}")
    lift = (acc["ADA (M1+M2)"] - acc["M1-alone"]) / n
    print(f"\n  ADA vs M1-alone lift = {lift:+.1%}  "
          f"({'ADA EARNS ITS COMPLEXITY' if lift > 0 else 'no lift'})")


if __name__ == "__main__":
    main()
