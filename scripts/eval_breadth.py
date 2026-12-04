"""ADA Objective 2 — breadth at a fixed budget.

Does ADA (small, modular, *routed* specialists) match a single monolith's breadth
across MATH + LANGUAGE — at lower active compute per query? Run one system per
invocation (they don't co-fit in 12 GB), then compare the printed numbers.

  python scripts/eval_breadth.py --mode ada --weights models/pm-int --n 40
  python scripts/eval_breadth.py --mode monolith --model Qwen/Qwen2.5-7B-Instruct --n 40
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
from ada.config import ADAConfig  # noqa: E402
from ada.data import load_records  # noqa: E402
from ada.eval.harness import token_f1  # noqa: E402


def gold(s):
    m = re.search(r"####\s*([-\d,]+)", s)
    return m.group(1).replace(",", "").strip() if m else None


def pred_num(s):
    n = re.findall(r"-?\d[\d,]*", s)
    return n[-1].replace(",", "") if n else None


def main() -> None:
    ap = argparse.ArgumentParser(description="ADA Objective 2 — breadth at fixed budget")
    ap.add_argument("--mode", choices=["ada", "ada-recipe", "monolith"], required=True)
    ap.add_argument("--model", default=None, help="monolith HF id")
    ap.add_argument("--config", default="ada.json")
    ap.add_argument("--weights", default="models/pm-int")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    args = ap.parse_args()

    math_rows = [r for r in load_records(["data/m2_logic_eval.jsonl"], args.n)
                 if gold(r["output"])]
    lang_rows = load_records(["data/canarim_eval.jsonl"], args.n)
    mnt = args.max_new_tokens

    routes = {"math": [], "lang": []}

    if args.mode == "ada":
        from ada.pipeline import ADAPipeline
        cfg = ADAConfig.load(args.config)
        pipe = ADAPipeline.from_config(cfg, weights_dir=args.weights)

        def gen(q, kind):
            out = pipe.run(q, max_new_tokens=mnt)
            routes[kind].append(out["route"])
            return out["answer"]
        label = "ADA (M1 4B + M2 1.5B, trained-router)"
    elif args.mode == "ada-recipe":
        from ada.skills import RecipeOrchestrator
        orch = RecipeOrchestrator.from_config(ADAConfig.load(args.config),
                                              weights_dir=args.weights)

        def gen(q, kind):
            o = orch.answer(q, max_new_tokens=mnt)
            routes[kind].append(o["skill"])
            return o["answer"]
        label = "ADA (recipe-following selector)"
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model)
        m = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16).to("cuda").eval()
        nb = sum(p.numel() for p in m.parameters()) / 1e9

        def gen(q, kind):
            t = tok.apply_chat_template([{"role": "user", "content": q}],
                                        tokenize=False, add_generation_prompt=True)
            ids = tok(t, return_tensors="pt").to("cuda")
            with torch.no_grad():
                o = m.generate(**ids, max_new_tokens=mnt, do_sample=False)
            return tok.decode(o[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        label = f"{args.model} ({nb:.1f}B, full params every query)"

    mc = sum(pred_num(gen(r["input"], "math")) == gold(r["output"]) for r in math_rows)
    lf = (sum(token_f1(gen(r["input"], "lang"), r.get("output", "")) for r in lang_rows)
          / max(len(lang_rows), 1))

    print(f"\n=== {label} ===")
    print(f"  MATH (GSM8K exact-match):     {mc}/{len(math_rows)} = {mc/len(math_rows):.1%}")
    print(f"  LANGUAGE (Canarim token-F1):  {lf:.3f}")
    if args.mode in ("ada", "ada-recipe"):
        from collections import Counter
        print(f"  routes math: {dict(Counter(routes['math']))}")
        print(f"  routes lang: {dict(Counter(routes['lang']))}")
        print("  active params/query: ~4B (lang→M1) / ~5.5B (math→M1+M2); not full-every-query")


if __name__ == "__main__":
    main()
