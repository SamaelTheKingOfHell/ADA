"""ADA — fetch PT-BR instruction data from HuggingFace into ADA's jsonl format.

The SMAI corpus was never populated (only .gitkeep + a PENDENTE note), so ADA pulls
a PT-BR instruction dataset directly. Streaming + bounded, so it's cheap. Writes:
  data/m1_sft.jsonl       {input, output}  — M1 PT-BR SFT (scripts/finetune_m1.py)
  data/canarim_eval.jsonl {input, output}  — held-out eval (harness reads query/reference)

    python scripts/fetch_data.py --limit 4000 --val-size 500
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import islice
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

DEFAULT_ID = "dominguesm/Canarim-Instruct-PTBR-Dataset"


def to_pair(row: dict) -> dict | None:
    instr = row.get("instruction") or row.get("prompt") or row.get("question") or ""
    extra = row.get("input") or row.get("context") or ""
    out = (row.get("output") or row.get("completion") or row.get("response")
           or row.get("answer") or "")
    q = (str(instr) + ("\n" + str(extra) if extra else "")).strip()
    out = str(out).strip()
    return {"input": q, "output": out} if q and out else None


def main() -> None:
    ap = argparse.ArgumentParser(description="ADA — fetch PT-BR instruction data")
    ap.add_argument("--dataset", default=DEFAULT_ID)
    ap.add_argument("--limit", type=int, default=4000)
    ap.add_argument("--val-size", type=int, default=500)
    ap.add_argument("--out-dir", default="data")
    args = ap.parse_args()

    from datasets import load_dataset

    print(f"  streaming {args.dataset} ...")
    ds = load_dataset(args.dataset, split="train", streaming=True)
    total = args.limit + args.val_size
    pairs: list[dict] = []
    for row in islice(ds, total * 3):  # over-sample to survive filtering
        p = to_pair(row)
        if p:
            pairs.append(p)
        if len(pairs) >= total:
            break
    if not pairs:
        raise SystemExit("No usable pairs — check dataset id / field names.")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train, val = pairs[:args.limit], pairs[args.limit:args.limit + args.val_size]

    def dump(path: Path, rows: list[dict]) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    dump(out / "m1_sft.jsonl", train)
    dump(out / "canarim_eval.jsonl", val)
    print(f"  wrote {len(train)} → {out}/m1_sft.jsonl ; "
          f"{len(val)} → {out}/canarim_eval.jsonl")
    print(f"  example: {train[0]}")


if __name__ == "__main__":
    main()
