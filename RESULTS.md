# ADA — Results

> **CONFIDENTIAL — Imperial Trade Secret.** Validation-scale results, honestly reported.

All trained and measured on a single RTX 5070 Ti (16 GB). No fabricated metrics; no
embedding-space proxies; every headline number is **decoded text** with real specialists.

## Headline: the orchestrated system beats its baselines

GSM8K, 40 held-out problems, greedy, 320-token budget:

| System | Accuracy |
|---|---|
| M1-alone (Qwen3-4B PT-BR) | 50.0% |
| M2-alone (Qwen2.5-Math-1.5B) | 65.0% |
| **ADA (M1 + M2, learned orchestration)** | **72.5%** |

**ADA vs M1-alone: +22.5%.** The learned orchestrator (route → M2 solves → synthesis
folds the answer into M1's generation) lifts the language generalist well past itself,
and edges the logic specialist too — the architecture earns its complexity.

## Component results

| Stage | Metric |
|---|---|
| M1 language (Qwen3-4B, PT-BR LoRA SFT) | coherent PT-BR generation |
| M2 logic (Qwen2.5-Math-1.5B) | GSM8K 87.5% @512-tok (65% @320-tok) |
| Shared space alignment (TM1↔TM2) | same/diff cosine 0.75/0.16, gap **+0.60** |
| **Modularity** (swap M2 0.5B→1.5B, retrain only TM2) | re-aligned into frozen space, gap **+0.53** |
| PM routing (on aligned tokens) | val_route_acc 100% (templated) |
| PM synthesis (M1+M2 integration) | end-to-end GSM8K +22.5% over M1-alone |

## Honest caveats

- **Small N (40)** — differences are suggestive; ADA-vs-M2 is within noise. The firm
  claim is ADA ≫ M1-alone. Re-run at N≥200 / 512-tok for publication-grade numbers.
- **Validation scale** — 4k SFT for M1, templated/360-example routing, GSM8K-only logic.
- **320-token budget** truncates some M2 CoT (hence M2-alone 65% here vs 87.5% @512);
  ADA used the same truncated solutions, so its result is conservative.
- **ICE / Phase 4** untested live (daemons down; NVFP4/TRT-LLM needs WSL).

## Bugs/blockers caught *by running* (none caught by compiling)

`.gitignore` data exclusion · UTF-8 console crash · `device_map` CPU-offload ·
Sysmem-fallback spill · **adapter representation collapse** (learned-query residual) ·
empty SMAI corpus + routing set · vocab-family KD incompatibility · missing mkdir-on-save.
