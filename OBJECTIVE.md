# Objective: ADA

> **CONFIDENTIAL — Imperial Trade Secret.** Private asset. No public remotes.

## High-Level Purpose

ADA is a **modular cognitive architecture**: a small set of **frozen specialist
models** coordinated by a **lightweight orchestrator** over a **shared,
sequence-valued representation**, deployed efficiently on **RTX (Blackwell, NVFP4)**
and backed by the **Imperial Memory Fabric** (Letta + Graphiti) for knowledge.

It is the ground-up rebuild of the SMAI prototype — same core thesis (separate
language from logic; keep experts frozen and swappable), with the three connection
flaws fixed (see [ARCHITECTURE.md](ARCHITECTURE.md) §2).

## Core Objectives

1. **Real modularity.** Swap a specialist → retrain only its adapter → orchestrator
   untouched. This is the central, testable claim.
2. **Honest evaluation.** The only metric of record is **decoded PT-BR text**, with
   real specialists executing, measured against real baselines (M1-alone, a
   tool-calling agent). No cosine proxies, no simulated specialists.
3. **Efficiency.** Distilled ~4B specialists (Minitron/ModelOpt) served in **NVFP4**
   via TensorRT-LLM on a single RTX 5070 Ti (16 GB).

## Non-Negotiables

- **Frozen specialists.** Only adapters and the PM train; never the experts.
- **No fabricated results.** A stage is "done" only when its decoded-output gate
  passes. Unbuilt parts raise/flag honestly — they do not fake success.
- **Trade-secret discipline.** Memory-fabric design stays private.

## Target Metrics

- Beats both baselines on the Canarim subset (decoded text).
- Modularity test passes: specialist swap with adapter-only retrain.
- M1 + M2 + PM co-resident within 16 GB; interactive latency.
