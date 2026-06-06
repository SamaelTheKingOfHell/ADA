"""ADA — translation adapters (specialist ⇄ shared representation).

Each adapter maps a specialist's hidden-state *sequence* to K shared tokens and
back to soft-prompt embeddings. Trained with a cross-modal **alignment** objective
(not isolated autoencoding) so the shared space is genuinely shared.
"""

from ada.adapters.translation_adapter import TranslationAdapter
from ada.adapters.alignment import alignment_loss, info_nce, pool_tokens

__all__ = ["TranslationAdapter", "alignment_loss", "info_nce", "pool_tokens"]
