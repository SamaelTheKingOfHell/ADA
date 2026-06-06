# Folder Index: ada/adapters

Translation adapters: specialist hidden sequence ⇄ K shared tokens. Sequence-valued
(not mean-pooled) and cross-modally aligned (not isolated autoencoders) — the two
SMAI fixes.

| File | Description |
|---|---|
| `translation_adapter.py` | `TranslationAdapter`: `encode` (→ K shared tokens) / `decode` (→ soft prompts). |
| `alignment.py` | Cross-modal InfoNCE alignment loss + pooling helpers. |
