"""ADA — evaluation harness.

Runs any predictor with a ``predict(query) -> str`` method over a dataset of
``{"query": ..., "reference": ...}`` rows and reports exact-match + token-F1.
An optional ``judge(query, prediction, reference) -> float`` hook adds an
LLM-judge score for open-ended quality. Metrics are computed from real runs only.
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Callable, Protocol


class Predictor(Protocol):
    def predict(self, query: str) -> str: ...


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def exact_match(pred: str, ref: str) -> float:
    return float(_normalize(pred) == _normalize(ref))


def token_f1(pred: str, ref: str) -> float:
    p, r = _normalize(pred).split(), _normalize(ref).split()
    if not p or not r:
        return float(p == r)
    common: dict[str, int] = {}
    for t in p:
        if t in r:
            common[t] = common.get(t, 0) + 1
    n_same = sum(common.values())
    if n_same == 0:
        return 0.0
    precision, recall = n_same / len(p), n_same / len(r)
    return 2 * precision * recall / (precision + recall)


def load_dataset(path: str | Path) -> list[dict]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def evaluate(predictor: Predictor, dataset: list[dict] | str | Path,
             judge: Callable[[str, str, str], float] | None = None,
             verbose: bool = False) -> dict:
    rows = load_dataset(dataset) if isinstance(dataset, (str, Path)) else dataset
    em_sum = f1_sum = judge_sum = 0.0
    n = 0
    for row in rows:
        q, ref = row["query"], row.get("reference", row.get("answer", ""))
        pred = predictor.predict(q)
        em, f1 = exact_match(pred, ref), token_f1(pred, ref)
        em_sum += em
        f1_sum += f1
        if judge is not None:
            judge_sum += judge(q, pred, ref)
        n += 1
        if verbose:
            print(f"  [{n}] route? EM={em:.0f} F1={f1:.2f} | {q[:60]}")
    n = max(n, 1)
    result = {"n": n, "exact_match": em_sum / n, "token_f1": f1_sum / n}
    if judge is not None:
        result["judge"] = judge_sum / n
    return result
