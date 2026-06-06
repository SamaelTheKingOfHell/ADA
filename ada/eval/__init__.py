"""ADA — honest, end-to-end evaluation (decoded text only; real specialists).

The metric of record. No cosine proxies, no simulated specialists — SMAI's mistake.
ADA must beat the baselines here to justify its complexity.
"""

from ada.eval.harness import evaluate, exact_match, token_f1
from ada.eval.baselines import M1AloneBaseline, ToolAgentBaseline

__all__ = ["evaluate", "exact_match", "token_f1",
           "M1AloneBaseline", "ToolAgentBaseline"]
