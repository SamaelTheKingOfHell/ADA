"""ADA — skills: capabilities as data (recipes), not weights (Objective 3).

A frozen core; new skills are recipes + knowledge the orchestrator reads and runs.
"""

from ada.skills.recipe import Recipe, VALID_OPS
from ada.skills.registry import SkillRegistry, make_m1_embedder
from ada.skills.executor import RecipeExecutor
from ada.skills.orchestrator import RecipeOrchestrator

__all__ = ["Recipe", "VALID_OPS", "SkillRegistry", "make_m1_embedder",
           "RecipeExecutor", "RecipeOrchestrator"]
