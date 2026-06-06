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
- [ ] M1 = Qwen3-4B, PT-BR fine-tune on SMAI corpus → NVFP4
- [ ] M2 = distilled from Nemotron Nano 2 (ModelOpt prune + KD) → NVFP4
- [ ] Frozen specialist wrappers + hidden-state extraction

## Phase 2: Aligned, sequence-valued adapters
- [ ] TM1, TM2: specialist hidden seq → K shared tokens (and back)
- [ ] Cross-modal alignment objective (paired/contrastive, anchored)
- [ ] Reconstruction + alignment gates

## Phase 3: Orchestrator (PM)
- [ ] Routing head — gate on real routing accuracy
- [ ] Synthesis head — assemble (not average) → decoded-text gate vs baselines
- [ ] Memory controller — GRPO (MemFactory/Memory-R1), reward = decoded correctness

## Phase 4: RTX runtime
- [ ] Export specialists to TensorRT-LLM (NVFP4); GGUF fallback
- [ ] C++/Rust host wiring M1 ⇄ PM ⇄ M2 ⇄ ICE; fused PM+adapters

## Phase 5: Validation
- [ ] End-to-end Canarim eval beats M1-alone and tool-agent baselines
- [ ] **Modularity test**: swap M2, retrain only TM2, PM passes untouched
