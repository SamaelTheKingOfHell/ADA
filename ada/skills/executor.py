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

from ada.ice.belief_store import content_tokens
from ada.ice.episodes import Distiller
from ada.orchestrator.assembler import TokenAssembler

# "what do YOU think/like/believe…" — answerable ONLY from her own beliefs,
# never from common knowledge, and the 4B can't be trusted here in EITHER
# direction (measured: free-associated "da IBM" with no belief; echoed the
# wrong belief verbatim with one). So the whole path is mechanical, like the
# critic: COPY the on-topic belief hedged by its confidence, or honestly ask.
_OPINION = re.compile(
    r"\b(pra|para)\s+(voc[eê]|vc|ti)\b|voc[eê]\s+(acha|pensa|gosta|prefere|sente|acredita)"
    r"|sua opini[aã]o|(seu|sua)\s+favorit[oa]|\bfor you\b|do you (think|like|believe|prefer)",
    re.IGNORECASE)
_OPINION_WORDS = {"acha", "pensa", "gosta", "prefere", "sente", "acredita",
                  "opiniao", "opinião", "favorito", "favorita", "think", "like",
                  "believe", "prefer"}


def _opinion_reply(query: str, beliefs) -> tuple[str, bool] | None:
    """Deterministic opinion path (MIND.md §B). Returns (answer, curious) or None
    when the query isn't about HER opinion (M1 proceeds normally)."""
    if beliefs is None or not (Distiller.is_question(query) and _OPINION.search(query)):
        return None
    qtoks = content_tokens(query) - _OPINION_WORDS
    if not qtoks:
        return None
    for b in beliefs.search(query, top_k=6):
        if qtoks & content_tokens(b["text"]):
            t, c = b["text"], b["confidence"]
            if c >= 0.8:
                return t, False
            if c >= 0.45:                       # hedged — §B confidence → language
                return "Acho que " + t[0].lower() + t[1:], False
            return "Não tenho certeza, mas talvez " + t[0].lower() + t[1:], False
    topic = " ".join(w for w in re.findall(r"[\wÀ-ÿ]+", query.lower())
                     if w in qtoks)[:60] or "isso"
    return (f"Ainda não sei o que penso sobre {topic} — ninguém me ensinou. "
            f"O que é {topic} pra você? Me ensina?"), True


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

        # deterministic opinion path: copy her on-topic belief (hedged) or ask
        # to be taught — never let the 4B regenerate or free-associate her self
        if "solve" not in recipe.plan:
            hit = _opinion_reply(query, getattr(self.p.memory, "beliefs", None))
            if hit is not None:
                answer, curious = hit
                if trace is not None:
                    trace.update({"knowledge": knowledge, "m2_solution": None,
                                  "copied_span": None if curious else answer,
                                  "prompt": ""})
                return {"answer": answer, "skill": recipe.name, "ops": recipe.plan,
                        "used_knowledge": not curious, "used_m2": False,
                        "curious": curious}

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
