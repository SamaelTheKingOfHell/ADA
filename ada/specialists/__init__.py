"""ADA — frozen specialist models (M1 language, M2 logic).

Specialists are loaded frozen and never train. They expose:
  * ``encode``               → hidden-state sequence (for the adapters)
  * ``generate``             → text (for baselines / M1 final generation)
  * ``generate_with_prefix`` → text conditioned on soft-prompt embeddings
                               (how the PM's assembled instruction drives M1)
"""

from ada.specialists.base import Specialist
from ada.specialists.m1_language import M1LanguageSpecialist
from ada.specialists.m2_logic import M2LogicSpecialist

__all__ = ["Specialist", "M1LanguageSpecialist", "M2LogicSpecialist"]
