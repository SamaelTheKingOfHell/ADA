"""ADA — recipe executor.

Runs a recipe's `plan` over the FROZEN primitives held by an ADAPipeline:
  - "solve"  → M2.solve(query)                  (logic specialist computes)
  - "recall" → MemoryFabric.as_context(...)     (external knowledge)
  - "answer" → PM.synthesize(...) → TM1.decode → M1.generate_with_prefix
The primitives never change; only the recipe (data) does.
"""

from __future__ import annotations

import re

import torch

from ada.orchestrator.assembler import TokenAssembler

# NOTE: the deterministic "opinion" path (copy an on-topic belief verbatim,
# hedged by confidence) was REMOVED by decree. It bypassed the architecture
# entirely — PM never synthesized, TM1 never decoded, M1 never generated — so
# every opinion answer carried zero evidence about whether the core had learned
# anything. Opinions now route through recall + synthesis like everything else.
# Until Phases 1–3 train TM1/TM2/PM these answers will be weak; that weakness is
# the honest training signal the copy path was concealing.


def _exact_span(sol: str) -> str:
    """The exact result to COPY from a specialist's solution (boxed value or last number)."""
    m = re.search(r"\\boxed\{([^}]*)\}", sol)
    if m:
        return m.group(1).strip()
    nums = re.findall(r"-?\d[\d,]*", sol)
    return nums[-1].replace(",", "") if nums else ""


class RecipeExecutor:
    def __init__(self, pipeline) -> None:
        self.p = pipeline  # an ADAPipeline (m1, m2, tm1, tm2, pm, memory)
        self.assembler = TokenAssembler(pipeline.m1)  # copy exact tokens, not regenerate

    @torch.no_grad()
    def run(self, query: str, recipe, max_new_tokens: int = 320,
            trace: dict | None = None) -> dict:
        knowledge, m2_solution, copied = "", None, None

        if "recall" in recipe.plan:
            knowledge = self.p.memory.as_context(recipe.knowledge_hint or query)
        if "solve" in recipe.plan:
            m2_solution = self.p.m2.solve(query, max_new_tokens=512)

        ask = query + (("\n\n" + recipe.style) if recipe.style else "")
        prompt = self.p.m1.build_prompt(ask, knowledge)

        if m2_solution is not None:
            # COPY the specialist's exact result (lossless); M1 supplies the language.
            copied = _exact_span(m2_solution)
            answer = self.assembler.assemble_deterministic(prompt, copied, max_new_tokens)
        else:
            answer = self.p.m1.generate(prompt, max_new_tokens=max_new_tokens)

        if trace is not None:  # let the dashboard watch the brain at work
            trace.update({"knowledge": knowledge, "m2_solution": m2_solution,
                          "copied_span": copied, "prompt": prompt})
        return {"answer": answer, "skill": recipe.name, "ops": recipe.plan,
                "used_knowledge": bool(knowledge), "used_m2": m2_solution is not None}
