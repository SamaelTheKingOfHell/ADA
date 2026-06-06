"""ADA — the shared representation and knowledge types.

Two ideas the SMAI prototype got wrong and ADA fixes here, expressed directly in
the type system:

1. The shared representation is a **sequence of K tokens** with preserved order
   (``SharedTokens.content`` is ``(K, D)``), never a single mean-pooled vector.
2. Knowledge from ICE is **text + structure** (``KnowledgeChunk``), injected into
   the generator's context — never an opaque embedding translated into a token.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # torch only needed for type hints — keep ada.ice torch-free
    import torch


class Source(str, Enum):
    M1 = "M1"
    M2 = "M2"
    ICE = "ICE"
    USER = "USER"
    AUTHORITY = "AUTHORITY"


class TokenType(str, Enum):
    LANGUAGE_OUTPUT = "language_output"
    LOGIC_CONCLUSION = "logic_conclusion"
    KNOWLEDGE_CHUNK = "knowledge_chunk"
    ROUTING_DECISION = "routing_decision"
    FINAL_INSTRUCTION = "final_instruction"
    AUTHORITY_DIRECTIVE = "authority_directive"


class Route(str, Enum):
    M1 = "M1"
    M2 = "M2"
    M1M2 = "M1+M2"
    ICE = "ICE"
    NONE = "NONE"


@dataclass
class SharedTokens:
    """A sequence of K shared tokens plus routing metadata.

    ``content`` has shape ``(K, D)`` — the sequence-valued representation that lets
    the orchestrator *assemble* an ordered result rather than average two vectors.
    The PM routes primarily on the metadata; it may read ``content`` for synthesis.
    """

    content: torch.Tensor  # (K, D)
    source: Source
    type: TokenType
    confidence: float = 1.0
    authority_level: int = 0

    def __post_init__(self) -> None:
        if self.content.dim() != 2:
            raise ValueError(
                f"content must be 2-D (K, D); got shape {tuple(self.content.shape)}"
            )
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0, 1]; got {self.confidence}")
        if not 0 <= self.authority_level <= 10:
            raise ValueError(
                f"authority_level must be in [0, 10]; got {self.authority_level}"
            )

    @property
    def k(self) -> int:
        return int(self.content.shape[0])

    @property
    def dim(self) -> int:
        return int(self.content.shape[1])


@dataclass
class KnowledgeChunk:
    """A unit of retrieved knowledge from the Imperial Memory Fabric.

    Injected into the generator as **text (and light structure)** — the RAG pattern.
    """

    text: str
    score: float = 0.0
    source: str = "graphiti"  # "graphiti" | "letta"
    entities: list[str] = field(default_factory=list)
    relationships: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def as_context(self) -> str:
        """Render as an injectable context block (text + optional structure)."""
        head = f"[{self.source.upper()}] {self.text}".strip()
        if self.relationships:
            head += "\n  facts: " + "; ".join(self.relationships)
        return head
