# Folder Index: scripts

Phase 1+ training/prep scripts. Long GPU jobs are launched manually on the RTX 5070 Ti.

| File | Description |
|---|---|
| `finetune_m1.py` | M1 PT-BR SFT — Qwen3-4B LoRA on the SMAI corpus (prompt-masked). |
| `distill_m2.py` | M2 logic — logit KD from a Nemotron Nano 2 teacher into a smaller student. |
