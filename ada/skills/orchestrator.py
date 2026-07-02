"""ADA — recipe-following orchestrator (Objective 3).

The top-level coordinator: select a skill recipe by semantic match, then execute it
over the frozen primitives. This is the *general, recipe-following* layer that lets new
skills be added as data — the frozen PM's synthesis is now a primitive recipes compose,
not the fixed-route decider.
"""

from __future__ import annotations

from ada.skills.executor import RecipeExecutor
from ada.skills.recipe import Recipe
from ada.skills.registry import SkillRegistry, make_m1_embedder

DEFAULT_RECIPES = "ada/skills/recipes"


class RecipeOrchestrator:
    def __init__(self, pipeline, recipes_dir: str = DEFAULT_RECIPES,
                 threshold: float = 0.0) -> None:
        self.p = pipeline
        self.registry = SkillRegistry.from_dir(
            recipes_dir, make_m1_embedder(pipeline.m1), threshold=threshold)
        self.executor = RecipeExecutor(pipeline)

    @classmethod
    def from_config(cls, config=None, weights_dir: str = "models/pm-int",
                    recipes_dir: str = DEFAULT_RECIPES,
                    progress_callback=None) -> "RecipeOrchestrator":
        from ada.config import ADAConfig
        from ada.pipeline import ADAPipeline
        cfg = config or ADAConfig.load("ada.json")
        pipe = ADAPipeline.from_config(
            cfg,
            weights_dir=weights_dir,
            progress_callback=progress_callback,
        )
        return cls(pipe, recipes_dir)

    def answer(self, query: str, max_new_tokens: int = 320) -> dict:
        recipe, score = self.registry.select(query)
        out = self.executor.run(query, recipe, max_new_tokens)
        out["skill_score"] = round(score, 3)
        return out

    def add_skill(self, recipe: Recipe) -> None:
        """Teach ADA a new skill — pure data, no retraining, frozen core."""
        self.registry.add(recipe)
