"""ADA — SMAI PT-BR corpus loader → SFT pairs for M1 fine-tuning.

The SMAI corpus stores one JSON object per line: ``{input, output, tipo, fonte}``.
We carry it over as the PT-BR fine-tune signal for M1 (Qwen3-4B). Pure stdlib.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

# Convenience default; pass explicit globs to override.
SMAI_CORPUS = Path(r"D:\The Order's Operations\Projects\ai\SMAI\corpus")


def iter_jsonl(paths: list[str | Path]) -> Iterator[dict]:
    for p in paths:
        path = Path(p)
        if not path.exists():
            continue
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        continue


def load_records(globs: list[str], limit: int | None = None) -> list[dict]:
    """Load corpus records from glob patterns (e.g. ``['corpus/M1/**/*.jsonl']``)."""
    from glob import glob as _glob

    files: list[str] = []
    for pattern in globs:
        files.extend(_glob(pattern, recursive=True))
    records: list[dict] = []
    for rec in iter_jsonl(files):
        records.append(rec)
        if limit is not None and len(records) >= limit:
            break
    return records


def to_sft_pairs(records: list[dict]) -> list[dict[str, str]]:
    """Map ``{input, output}`` records → ``{prompt, response}`` SFT pairs.

    Records missing either side are skipped (no silent padding with garbage).
    """
    pairs: list[dict[str, str]] = []
    for rec in records:
        prompt = str(rec.get("input", "")).strip()
        response = str(rec.get("output", "")).strip()
        if prompt and response:
            pairs.append({"prompt": prompt, "response": response})
    return pairs
