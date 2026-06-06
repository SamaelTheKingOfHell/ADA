# Folder Index: scripts

Phase 1+ training/prep scripts. Long GPU jobs are launched manually on the RTX 5070 Ti.
Run order: `finetune_m1` + `distill_m2` → `train_adapters` → `train_pm_routing` → `train_pm_grpo`.

| File | Phase | Description |
|---|---|---|
| `finetune_m1.py` | 1 | M1 PT-BR SFT — Qwen3-4B LoRA on the SMAI corpus (prompt-masked). |
| `distill_m2.py` | 1 | M2 logic — logit KD from a Nemotron Nano 2 teacher into a smaller student. |
| `train_adapters.py` | 2 | TM1/TM2 — same-text cross-modal InfoNCE alignment (frozen specialists). |
| `train_pm_routing.py` | 3 | PM routing head — supervised on the SMAI routing set; ≥85% gate. |
| `train_pm_grpo.py` | 3 | PM memory controller — GRPO; reward = decoded F1 − recall penalty. |
| `run_eval.py` | 5 | End-to-end eval: ADA vs M1-alone vs tool-agent on Canarim (decoded F1). |
