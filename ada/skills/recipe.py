"""ADA — skill recipes: a skill as DATA, not weights.

A recipe tells the frozen orchestrator how to coordinate the primitives for a skill.
Adding a skill = dropping in a recipe (+ its knowledge in memory). No retraining, no
new model, no unfreezing the PM — exactly how the Empire adds capability via
instruction sheets read by a fixed Commander.

A recipe is an ordered `plan` over primitive ops the executor knows how to run:
  - "solve"  → M2 computes a solution (logic specialist)
  - "recall" → ICE retrieves knowledge (external memory)
  - "answer" → M1 generates the final response, fed by the prior ops via PM synthesis
The plan must end in "answer". New skills compose these ops as data; only a genuinely
new *op* would need code.
"""

from __future__ import annotations

from dataclasses import dataclass, field

VALID_OPS = {"solve", "recall", "answer"}


@dataclass
class Recipe:
    name: str
    trigger: str = ""                  # one-line: when this skill applies
    examples: list[str] = field(default_factory=list)  # for semantic selection
    plan: list[str] = field(default_factory=lambda: ["answer"])
    style: str = ""                    # instruction folded into the final generation
    knowledge_hint: str = ""           # what to recall (defaults to the query)

    def __post_init__(self) -> None:
        bad = [op for op in self.plan if op not in VALID_OPS]
        if bad:
            raise ValueError(f"recipe '{self.name}': unknown ops {bad}; valid: {sorted(VALID_OPS)}")
        if not self.plan or self.plan[-1] != "answer":
            raise ValueError(f"recipe '{self.name}': plan must end with 'answer'")

    @classmethod
    def from_dict(cls, d: dict) -> "Recipe":
        return cls(
            name=d["name"], trigger=d.get("trigger", ""),
            examples=d.get("examples", []), plan=d.get("plan", ["answer"]),
            style=d.get("style", ""), knowledge_hint=d.get("knowledge_hint", ""))
