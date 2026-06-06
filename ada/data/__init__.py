"""ADA — data loaders.

Reuses the existing SMAI PT-BR corpus (365k examples) and Canarim benchmark — the
one asset worth carrying over from SMAI. Loaders are torch-free (plain JSONL).
"""

from ada.data.corpus import SMAI_CORPUS, load_records, to_sft_pairs
from ada.data.canarim import load_canarim

__all__ = ["SMAI_CORPUS", "load_records", "to_sft_pairs", "load_canarim"]
