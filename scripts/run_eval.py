"""ADA Phase 5 — end-to-end evaluation: ADA vs baselines on decoded text.

The metric of record. Runs the full ADA pipeline and both baselines on a Canarim
subset and prints the comparison. ADA must beat M1-alone and the tool-agent to
justify its complexity (ARCHITECTURE.md §8).

    python scripts/run_eval.py --weights models/pm-final \
        --config ada.json \
        --dataset "D:/.../SMAI/corpus/benchmark/canarim_benchmark_1k.jsonl" --limit 200
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:  # Windows consoles default to cp1252; our output (incl. PT-BR) is UTF-8
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ada.config import ADAConfig  # noqa: E402
from ada.data import load_canarim  # noqa: E402
from ada.eval import M1AloneBaseline, ToolAgentBaseline, evaluate  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="ADA end-to-end eval vs baselines")
    ap.add_argument("--config")
    ap.add_argument("--weights", help="dir with trained tm1/tm2/pm .pt")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    from ada.pipeline import ADAPipeline

    cfg = ADAConfig.load(args.config) if args.config else ADAConfig.default()
    rows = load_canarim(args.dataset, args.limit)
    if not rows:
        raise SystemExit(f"No eval rows in {args.dataset}")
    print(f"  Eval rows: {len(rows)}")

    pipe = ADAPipeline.from_config(cfg, weights_dir=args.weights)
    contenders = {
        "ADA (full)": pipe,
        "M1-alone": M1AloneBaseline(pipe.m1),
        "tool-agent": ToolAgentBaseline(pipe.m1, pipe.m2, pipe.memory),
    }

    results = {}
    for name, predictor in contenders.items():
        print(f"\n  Evaluating: {name}")
        results[name] = evaluate(predictor, rows)
        print(f"    {results[name]}")

    print("\n  ── Comparison (token_f1) ──")
    for name, res in sorted(results.items(), key=lambda kv: -kv[1]["token_f1"]):
        print(f"    {name:14s}  EM={res['exact_match']:.3f}  F1={res['token_f1']:.3f}")
    ada_f1 = results["ADA (full)"]["token_f1"]
    best_base = max(results["M1-alone"]["token_f1"], results["tool-agent"]["token_f1"])
    verdict = "ADA WINS" if ada_f1 > best_base else "ADA does NOT yet beat baselines"
    print(f"\n  Verdict: {verdict} (ADA F1 {ada_f1:.3f} vs best baseline {best_base:.3f})")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
