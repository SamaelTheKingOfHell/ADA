"""ADA — baselines ADA must beat to justify its complexity.

* ``M1AloneBaseline`` — M1 as a plain instruction follower (no PM, M2, or ICE).
* ``ToolAgentBaseline`` — a small LLM calling M2 + ICE as tools and reading their
  text outputs. The honest comparison: if the elegant architecture can't beat a
  plain tool-calling agent, it isn't paying for itself.
"""

from __future__ import annotations


class M1AloneBaseline:
    """Just M1 answering directly."""

    def __init__(self, m1, max_new_tokens: int = 256) -> None:
        self.m1 = m1
        self.max_new_tokens = max_new_tokens

    def predict(self, query: str) -> str:
        return self.m1.generate(self.m1.build_prompt(query),
                                max_new_tokens=self.max_new_tokens)


class ToolAgentBaseline:
    """Tool-augmented baseline: an agent LLM with M2 (logic) and ICE (memory) tools.

    Minimal but real: it consults the tools and folds their text outputs into the
    agent's context, then answers. This is the honest comparison — if ADA's learned
    orchestration can't beat a plain LLM that just reads tool outputs as text, the
    architecture isn't paying for itself. (A full ReAct loop is a later refinement;
    this always-consult variant is a fair, strong baseline.)
    """

    def __init__(self, agent_llm, m2=None, memory=None,
                 max_new_tokens: int = 256) -> None:
        self.agent_llm = agent_llm   # an M1-like specialist (build_prompt + generate)
        self.m2 = m2                 # optional logic specialist
        self.memory = memory         # optional MemoryFabric
        self.max_new_tokens = max_new_tokens

    def predict(self, query: str) -> str:
        observations: list[str] = []
        if self.memory is not None:
            ctx = self.memory.as_context(query)
            if ctx:
                observations.append(ctx)
        if self.m2 is not None:
            logic = self.m2.generate(query, max_new_tokens=128)
            if logic.strip():
                observations.append(f"[FERRAMENTA: lógica]\n{logic.strip()}")
        context = "\n".join(observations)
        prompt = self.agent_llm.build_prompt(query, context)
        return self.agent_llm.generate(prompt, max_new_tokens=self.max_new_tokens)
