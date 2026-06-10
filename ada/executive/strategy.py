"""ADA — reasoning strategies: ways of thinking, stored as DATA (MIND.md §F).

A strategy is an ordered plan of deliberation ops the executive runs:
    decompose · recall · solve · draft · critique · assemble

Strategies are selected per query (semantic when an embedder is given, lexical
fallback otherwise) and are teachable: add a JSON file — or register one at
runtime — and ADA has a new way of thinking, zero retraining (Objective 3).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

VALID_OPS = ("decompose", "recall", "solve", "draft", "critique", "assemble")

_WORD = re.compile(r"[A-Za-z0-9À-ÿ]+")


def _toks(s: str) -> set[str]:
    return {w.lower() for w in _WORD.findall(s)}


@dataclass
class Strategy:
    name: str
    description: str = ""
    examples: list[str] = field(default_factory=list)
    steps: list[dict] = field(default_factory=list)  # [{op, note}]

    def __post_init__(self) -> None:
        for s in self.steps:
            if s.get("op") not in VALID_OPS:
                raise ValueError(f"strategy {self.name}: bad op {s.get('op')!r}")
        if not self.steps or self.steps[-1]["op"] != "assemble":
            raise ValueError(f"strategy {self.name}: must end in 'assemble'")

    @classmethod
    def from_dict(cls, d: dict) -> "Strategy":
        return cls(name=d["name"], description=d.get("description", ""),
                   examples=d.get("examples", []), steps=d["steps"])


class StrategyRegistry:
    def __init__(self, strategies: list[Strategy], embed_fn=None,
                 default: str = "fato") -> None:
        self.strategies = strategies
        self.embed = embed_fn
        self.default = default
        self._embs = ([embed_fn(s.examples or [s.name]) for s in strategies]
                      if embed_fn else None)

    @classmethod
    def from_dir(cls, directory: str | Path, embed_fn=None, **kw) -> "StrategyRegistry":
        strategies = []
        for p in sorted(Path(directory).glob("*.json")):
            strategies.append(Strategy.from_dict(json.loads(p.read_text(encoding="utf-8"))))
        if not strategies:
            raise SystemExit(f"no strategies in {directory}")
        return cls(strategies, embed_fn, **kw)

    def add(self, strategy: Strategy) -> None:
        """Teach a new way of thinking at runtime — pure data."""
        self.strategies.append(strategy)
        if self._embs is not None:
            self._embs.append(self.embed(strategy.examples or [strategy.name]))

    def select(self, query: str) -> tuple[Strategy, float]:
        if self._embs is not None:
            import torch.nn.functional as F
            q = self.embed([query])
            sims = [float(F.cosine_similarity(q, e, dim=-1)) for e in self._embs]
        else:  # lexical fallback: best example overlap
            qt = _toks(query)
            sims = []
            for s in self.strategies:
                best = 0.0
                for ex in (s.examples or [s.name]):
                    et = _toks(ex)
                    if qt and et:
                        best = max(best, len(qt & et) / len(qt | et))
                sims.append(best)
        best_i = max(range(len(sims)), key=lambda i: sims[i])
        if sims[best_i] <= 0.0:
            for s in self.strategies:
                if s.name == self.default:
                    return s, 0.0
        return self.strategies[best_i], sims[best_i]
