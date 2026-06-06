"""ADA — modular cognitive architecture.

Frozen language (M1) + logic (M2) specialists, coordinated by a lightweight
orchestrator (PM) over a shared, *sequence-valued* representation, with knowledge
served by the Imperial Memory Fabric (Letta + Graphiti).

See ARCHITECTURE.md for the design of record.
"""

from ada.config import ADAConfig
from ada.representation import (
    KnowledgeChunk,
    Route,
    SharedTokens,
    Source,
    TokenType,
)

__version__ = "0.1.0"

__all__ = [
    "ADAConfig",
    "SharedTokens",
    "KnowledgeChunk",
    "Source",
    "TokenType",
    "Route",
]
