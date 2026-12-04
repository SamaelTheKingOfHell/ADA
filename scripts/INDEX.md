# Folder Index: scripts

Phase 1+ training/prep scripts. Long GPU jobs are launched manually on the RTX 3060 (12 GB).
Run order: `fetch_data` → `finetune_m1` + `distill_m2` → `train_adapters` → `train_pm_routing` → `train_pm_grpo` → `run_eval`.

| File | Phase | Description |
|---|---|---|
| `fetch_data.py` | 0 | Pull PT-BR instruction data (Canarim) → `data/m1_sft.jsonl` + `data/canarim_eval.jsonl`. |
| `finetune_m1.py` | 1 | M1 PT-BR SFT — Qwen3-4B LoRA on the fetched corpus (prompt-masked). |
| `distill_m2.py` | 1 | M2 logic — logit KD from a Nemotron Nano 2 teacher into a smaller student. |
| `train_adapters.py` | 2 | TM1/TM2 — same-text cross-modal InfoNCE alignment (frozen specialists). |
| `train_pm_routing.py` | 3 | PM routing head — supervised on the SMAI routing set; ≥85% gate. |
| `train_pm_grpo.py` | 3 | PM memory controller — GRPO; reward = decoded F1 − recall penalty. |
| `run_eval.py` | 5 | End-to-end eval: ADA vs M1-alone vs tool-agent on Canarim (decoded F1). |
| `push_hf.py` | Hub | Upload optional fine-tuned specialists, adapters, and PM checkpoints to a Hugging Face model repo. |
| `push_hf_space.py` | Hub | Create/update a Hugging Face Gradio + ZeroGPU Space and upload the demo package. |
| `test_space.py` | Hub | Validate Space frontmatter/requirements/ZeroGPU order (`--local-check`) and test Gradio endpoints locally or live (`--space`). |
| `start_runtime.ps1` | Runtime | Selects a CUDA-capable Python, wakes private ICE, and starts the local console with bounded VRAM settings. |
