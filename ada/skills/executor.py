"""ADA — recipe executor.

Runs a recipe's `plan` over the FROZEN primitives held by an ADAPipeline:
  - "solve"  → M2.solve(query)                  (logic specialist computes)
  - "recall" → MemoryFabric.as_context(...)     (external knowledge)
  - "answer" → PM.synthesize(...) → TM1.decode → M1.generate_with_prefix
The primitives never change; only the recipe (data) does.
"""

from __future__ import annotations

import torch


class RecipeExecutor:
    def __init__(self, pipeline) -> None:
        self.p = pipeline  # an ADAPipeline (m1, m2, tm1, tm2, pm, memory)

    @torch.no_grad()
    def run(self, query: str, recipe, max_new_tokens: int = 320) -> dict:
        knowledge, m2_solution = "", None

        if "recall" in recipe.plan:
            knowledge = self.p.memory.as_context(recipe.knowledge_hint or query)
        if "solve" in recipe.plan:
            m2_solution = self.p.m2.solve(query)

        # answer: PM synthesis over query (+ M2 solution if present) → M1 generates
        q_tokens = self.p._query_tokens(query)
        spec = ()
        if m2_solution is not None:
            h2, m2m = self.p.m2.encode([m2_solution])
            spec = (self.p.tm2.encode(h2.float(), m2m),)
        instr = self.p.pm.synthesize(q_tokens, *spec)
        soft = self.p.tm1.decode(instr).to(torch.bfloat16)

        ask = query + (("\n\n" + recipe.style) if recipe.style else "")
        prompt = self.p.m1.build_prompt(ask, knowledge)
        answer = self.p.m1.generate_with_prefix(soft, prompt, max_new_tokens)
        return {"answer": answer, "skill": recipe.name,
                "ops": recipe.plan, "used_knowledge": bool(knowledge),
                "used_m2": m2_solution is not None}
