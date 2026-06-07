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
    def __init__(self, recipes: list[Recipe], embed_fn, threshold: float = 0.0,
                 default: str = "language") -> None:
        self.recipes = recipes
        self.embed = embed_fn
        self.threshold = threshold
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

    def select(self, query: str) -> tuple[Recipe, float]:
        q = self.embed([query])
        sims = [float(F.cosine_similarity(q, e, dim=-1)) for e in self._embs]
        best = max(range(len(sims)), key=lambda i: sims[i])
        if sims[best] < self.threshold:
            for r in self.recipes:
                if r.name == self.default:
                    return r, sims[best]
        return self.recipes[best], sims[best]
