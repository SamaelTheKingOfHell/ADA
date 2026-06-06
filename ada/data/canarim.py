"""ADA — Canarim benchmark loader → eval rows for the harness.

Maps the SMAI Canarim files to the harness contract ``{query, reference}``.
Defensive about field names (``input``/``output`` per the SMAI schema, with
``instruction``/``answer`` fallbacks).
"""

from __future__ import annotations

import json
from pathlib import Path


def load_canarim(path: str | Path, limit: int | None = None) -> list[dict]:
    rows: list[dict] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        query = rec.get("input") or rec.get("instruction") or rec.get("query") or ""
        reference = rec.get("output") or rec.get("answer") or rec.get("reference") or ""
        if query and reference:
            rows.append({"query": str(query).strip(),
                         "reference": str(reference).strip()})
        if limit is not None and len(rows) >= limit:
            break
    return rows
