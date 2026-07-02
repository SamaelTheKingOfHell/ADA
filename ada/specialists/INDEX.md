# Folder Index: ada/specialists

Frozen specialist models. Only adapters and the PM train — never these.

| File | Description |
|---|---|
| `base.py` | `Specialist`: frozen HF causal-LM; `encode`, `generate`, `generate_with_prefix`. |
| `placement.py` | Shared process-wide GPU budget calculation: VRAM first, bounded RAM spill, and allocator cap. |
| `m1_language.py` | `M1LanguageSpecialist` — PT-BR language (Qwen3-4B) + chat-prompt helper. |
| `m2_logic.py` | `M2LogicSpecialist` — logic (distilled from Nemotron Nano 2). |
