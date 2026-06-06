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
    """Tool-calling agent baseline (M2 + ICE as tools).

    Scaffold only — wiring a real agent loop (function-calling prompt, tool
    dispatch, observation injection) is a Phase-3 task tracked in ROADMAP.md. Left
    explicit rather than faked.
    """

    def __init__(self, agent_llm, m2=None, memory=None) -> None:
        self.agent_llm = agent_llm
        self.m2 = m2
        self.memory = memory

    def predict(self, query: str) -> str:
        raise NotImplementedError(
            "ToolAgentBaseline is a Phase-3 scaffold; agent loop not yet wired."
        )
