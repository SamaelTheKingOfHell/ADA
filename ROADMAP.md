# Roadmap: ADA

Phases follow the build order in [ARCHITECTURE.md](ARCHITECTURE.md) §10. Each gate
is validated on **decoded output** before the next phase begins.

## Phase 0: Scaffolding & Contracts  ← current
- [x] Clean repo + architecture spec (v0.3)
- [x] Empire scaffolding (OBJECTIVE, ROADMAP, INDEX files)
- [x] Python package skeleton: config, representation, ICE client, adapter/PM
      modules, pipeline + eval harness (interfaces real; trained parts flagged)
- [x] Smoke test: adapter encode/decode, PM route/gate/synthesis, alignment, ICE parsing
- [ ] ICE client wired to the **live** Letta + Graphiti daemons (`ada health` green)

## Phase 1: Specialists (distilled)
- [x] Frozen specialist wrappers + hidden-state extraction (`ada/specialists`)
- [x] Data layer: SMAI corpus → SFT pairs; Canarim → eval rows (`ada/data`)
- [x] M1 fine-tune script — Qwen3-4B LoRA SFT (`scripts/finetune_m1.py`)
- [x] M2 distillation script — logit KD from Nemotron Nano 2 (`scripts/distill_m2.py`)
- [ ] Run M1 SFT → adapter; run M2 KD → checkpoint  (GPU jobs, launched locally)
- [ ] Quantize both to NVFP4 (ModelOpt → TensorRT-LLM, Phase 4 toolchain)

## Phase 2: Aligned, sequence-valued adapters
- [x] TM1, TM2 modules: hidden seq → K shared tokens (and back) (`ada/adapters`)
- [x] Cross-modal alignment objective + training script (`scripts/train_adapters.py`)
- [x] **Ran alignment — validated**: align_loss 2.77→0.01; same/diff cosine 0.75/0.16
      (+0.60 gap). Caught & fixed a representation-collapse bug (learned-query residual).

## Phase 3: Orchestrator (PM)
- [x] Routing dataset generator (`scripts/gen_routing.py`) — SMAI's was empty
- [x] Routing training script (`scripts/train_pm_routing.py`)
- [x] **Ran routing — gate PASSED** (val_route_acc 1.000 on aligned shared tokens)
- [x] Synthesis-as-assembly head (`ada/orchestrator/pm.py`)
- [x] Memory-controller GRPO trainer (`scripts/train_pm_grpo.py`)
- [ ] **Synthesis warm-start (KEYSTONE, not yet built)**: train PM.synthesize +
      TM1.decode so soft-prompts steer frozen M1 to the target answer (prefix-tuning
      style, backprop through frozen M1). GRPO only tunes the controller, so this
      supervised step is required first or end-to-end output stays random.
- [ ] Run GRPO memory controller; then end-to-end eval vs baselines

## Phase 4: RTX runtime
- [ ] Export specialists to TensorRT-LLM (NVFP4); GGUF fallback
- [ ] C++/Rust host wiring M1 ⇄ PM ⇄ M2 ⇄ ICE; fused PM+adapters

## Phase 5: Validation
- [x] End-to-end eval runner — ADA vs M1-alone vs tool-agent (`scripts/run_eval.py`)
- [x] Runbook tying the full sequence together (`RUNBOOK.md`)
- [ ] Run it: ADA must beat both baselines on Canarim (decoded F1) — needs trained weights
- [ ] **Modularity test**: swap M2, retrain only TM2, PM passes untouched
