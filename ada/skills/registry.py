"""ADA — skill registry & selector.

Replaces the PM's fixed 5-way route head with a DATA-DRIVEN, extensible selector:
each recipe is matched to a query by semantic similarity (M1 embeddings) against its
example queries. Adding a recipe makes a new skill selectable with ZERO retraining —
the whole point of Objective 3.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from ada.skills.recipe import Recipe


def make_m1_embedder(m1):
    """A query embedder using M1's mean-pooled hidden states (frozen)."""

    @torch.no_grad()
    def embed(texts: list[str]) -> torch.Tensor:
        h, mask = m1.encode(texts)
        m = mask.unsqueeze(-1).float()
        pooled = (h.float() * m).sum(1) / m.sum(1).clamp(min=1)   # (B, H)
        return F.normalize(pooled.mean(0), dim=-1).cpu()           # (H,) mean of the list

    return embed


class SkillRegistry:
    # margin calibrated 2026-06-10: decisive routes measured ≥ 0.044; misroutes
    # and junk sat below ~0.036. 0.02 only catches true near-ties.
    def __init__(self, recipes: list[Recipe], embed_fn, threshold: float = 0.0,
                 margin: float = 0.02, default: str = "conversa") -> None:
        self.recipes = recipes
        self.embed = embed_fn
        self.threshold = threshold   # absolute floor: best below this → default
        self.margin = margin         # flat spread: best − runner-up below this → default
        self.default = default
        self._embs = [embed_fn(r.examples or [r.trigger]) for r in recipes]

    @classmethod
    def from_dir(cls, directory: str | Path, embed_fn, **kw) -> "SkillRegistry":
        recipes = []
        for p in sorted(Path(directory).glob("*.json")):
            recipes.append(Recipe.from_dict(json.loads(p.read_text(encoding="utf-8"))))
        if not recipes:
            raise SystemExit(f"no recipes in {directory}")
        return cls(recipes, embed_fn, **kw)

    def add(self, recipe: Recipe) -> None:
        """Register a NEW skill at runtime — pure data, no retraining."""
        self.recipes.append(recipe)
        self._embs.append(self.embed(recipe.examples or [recipe.trigger]))

    def scores(self, query: str) -> list[tuple[str, float]]:
        """Every recipe's similarity to the query, best first."""
        q = self.embed([query])
        sims = [(r.name, float(F.cosine_similarity(q, e, dim=-1)))
                for r, e in zip(self.recipes, self._embs)]
        return sorted(sims, key=lambda x: -x[1])

    def select(self, query: str) -> tuple[Recipe, float]:
        ranked = self.scores(query)
        name, best = ranked[0]
        top = next(r for r in self.recipes if r.name == name)
        # a flat scoreboard means the embedder can't really tell — that's fine for
        # gentle recipes (recall/answer), but never force the solve+copy machinery
        # onto an ambiguous query (the "Hello ada" → math template failure)
        flat = len(ranked) > 1 and (best - ranked[1][1]) < self.margin
        risky = flat and "solve" in top.plan
        if (best < self.threshold or risky) and name != self.default:
            for r in self.recipes:
                if r.name == self.default:
                    return r, best
        return top, best
