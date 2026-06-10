# Folder Index: ada/skills

Objective 3 — skills as **data**, not weights. A frozen core; new skills are recipes
(+ knowledge) the orchestrator selects and runs. No retraining, no new model.

| File | Description |
|---|---|
| `recipe.py` | `Recipe` schema: trigger + examples + a `plan` over ops (solve/recall/answer). |
| `registry.py` | `SkillRegistry`: semantic, extensible skill selection (replaces the fixed route head); `add()` registers a new skill at runtime; near-tie guard — a flat scoreboard never forces a solve-bearing recipe, it falls back to `conversa`. |
| `executor.py` | `RecipeExecutor`: runs a recipe's plan over the frozen primitives (M2.solve, ICE recall, PM synthesis → M1 generate). |
| `orchestrator.py` | `RecipeOrchestrator`: select → execute; `add_skill()` = teach a skill as data. |
| `recipes/` | Skill recipes as JSON (math_explained, factual, language, conversa). Add a file = add a skill. Every recipe carries at least one English example so language is not a routing feature. |
