# ADA — Runbook

> **CONFIDENTIAL — Imperial Trade Secret.**

Exact sequence to build ADA from the current scaffold. Training steps are **long GPU
jobs** run on the RTX 5070 Ti; each is launched manually. Paths assume the SMAI corpus
at `D:\The Order's Operations\Projects\ai\SMAI`.

## 0. Setup
```bash
pip install -r requirements.txt
pip install peft            # training extra (M1 LoRA SFT)
# Phase 4 only (often via WSL): nvidia-modelopt[torch], tensorrt-llm
```
Start the memory daemons (Letta :8283, Graphiti :8000 + Neo4j/FalkorDB), then:
```bash
python -m ada.cli health     # expect {"gateway": true|..., "graphiti": true, "letta": true}
pytest                        # config / representation / ICE parsing / adapter+PM shapes
```

## 1. Specialists (distilled)
```bash
# 1a. Data — the SMAI corpus was never populated; pull PT-BR instruction data:
python scripts/fetch_data.py --limit 20000 --val-size 1000      # → data/m1_sft.jsonl, data/canarim_eval.jsonl
# 1b. Train:
python scripts/finetune_m1.py --globs data/m1_sft.jsonl --output models/m1-ptbr  # Qwen3-4B PT-BR LoRA SFT
python scripts/distill_m2.py  --student <pruned-base> --output models/m2-logic
```
Set `specialists.m2_model = models/m2-logic` in your `ada.json`.

## 2. Adapters (cross-modal alignment)
```bash
python scripts/train_adapters.py --m1 models/m1-ptbr --m2 models/m2-logic \
    --output models/adapters
```

## 3. Orchestrator (PM)
```bash
# routing (≥85% gate)
python scripts/train_pm_routing.py --m1 models/m1-ptbr --tm1 models/adapters/tm1.pt \
    --train "<SMAI>/data/routing_train.jsonl" --val "<SMAI>/data/routing_val.jsonl" \
    --output models/pm
# (synthesis supervised warm-start, then:) memory controller via GRPO
python scripts/train_pm_grpo.py --config ada.json --weights models/pm \
    --dataset "<SMAI>/corpus/benchmark/canarim_benchmark_1k.jsonl"
```
Collect trained weights into one dir as `tm1.pt`, `tm2.pt`, `pm.pt`.

## 4. RTX runtime (NVFP4)
ModelOpt NVFP4 PTQ → TensorRT-LLM engine per specialist; thin C++/Rust host wiring
M1 ⇄ PM ⇄ M2 ⇄ ICE with fused PM+adapters. *(Phase 4 — script TBD.)*

## 5. Validation (the gate that matters)
```bash
python scripts/run_eval.py --config ada.json --weights models/pm-final \
    --dataset "<SMAI>/corpus/benchmark/canarim_benchmark_1k.jsonl" --limit 200
```
ADA must beat **M1-alone** and **tool-agent** on decoded token-F1. Then the modularity
test: swap M2, retrain only `tm2`, confirm the PM still passes untouched.
