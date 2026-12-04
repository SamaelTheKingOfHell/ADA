# ADA

> **Intelligence as coordination, not scale.** Decouple language, formal logic, and knowledge into independent, swappable parts so a compact cognitive core can coordinate information instead of memorizing the world in its weights.

Modern large language models pay for capability by packing linguistic fluency, reasoning, facts, and task habits into one monolithic parameter matrix. **ADA** splits those faculties along Cattell's cognitive distinction between **Fluid Intelligence ($G_f$)** and **Crystallized Intelligence ($G_c$)**:

- **Fluid Intelligence ($G_f$, fixed & frozen — `5.63B` total):**
  - **$M_1$ (Language, `4.02B`):** Instruction comprehension, Portuguese/multilingual phrasing, and fluency (`Qwen3-4B` LoRA SFT).
  - **$M_2$ (Logic, `1.54B`):** Formal/arithmetic reasoning, language-agnostic and independently swappable (`Qwen2.5-Math-1.5B-Instruct`).
  - **$TM_1, TM_2, PM$ (`0.068B`):** Lightweight cross-modal translation adapters (`(K, D)` token sequences) and an executive orchestrator that coordinates specialists without re-deriving exact symbols.
- **Crystallized Intelligence ($G_c$, external & unbounded — ICE + Recipes):**
  - **Two-Layer Belief Store & Episode Log:** Calibrated facts (`core` taught vs. `experience` self-distilled, confidence clamped in `[0.02, 0.98]`, linked contradictions, abstention/curiosity when uncertain).
  - **Dual Knowledge Representation:** Relational graph facts alongside whole-unit verbatim procedures (because entity extraction strips exact formulas and code syntax).
  - **Skills & Reasoning Strategies as Data:** Declarative JSON plans (`solve`, `recall`, `answer`, `decompose`, `draft`, `critique`, `assemble`) selectable at runtime with zero retraining.

---

## Core Design Principles

1. **Cross-modal alignment over a shared sequence (`SharedTokens`):** Instead of compressing hidden states into a single pooled vector, adapters project specialist representations into an ordered sequence of $K=16$ shared tokens (`D=1024`) aligned via InfoNCE. Swapping $M_2$ (`0.5B → 1.5B`) requires retraining only $TM_2$, leaving $M_1$, $TM_1$, and $PM$ frozen (`+0.53` cosine separation gap).
2. **Copy-assembly instead of latent regeneration:** Asking $M_1$ to regenerate exact math answers through continuous soft-prompts loses accuracy (`92.0%` $M_2$-alone $\rightarrow$ `82.5%` / `75%`, and widening $K=16 \rightarrow 48$ dropped to `76.0%`). Having the executive copy exact symbolic outputs verbatim while $M_1$ provides language recovers lossless specialist accuracy (`90%` math, `0.369` language F1 on a 12 GB GPU).
3. **Mechanical grounding & honest abstention:** A deterministic symbol-grounding critic checks multi-digit numbers and identifiers in draft responses against recalled evidence and specialist solutions, forcing a stricter retry or honest `"não sei"` instead of fabrication.
4. **Crystallized memory under overload:** On a 3,163-paragraph HotpotQA distractor pool (`N=20`), external selective retrieval (`BM25 top-4` $\rightarrow M_1$) stays flat at `30% EM / 38% F1` with `0` OOMs, while stuffing a 4-bit 7B monolith decays from `60% EM` (gold-only) to `10% EM` (`17/20` OOMs at `+50` distractors) and `0%` (`20/20` OOMs at `+200`/`+600`). Manual teaching on novel tasks lifted ADA from `0% → 100%` on invented operators ($M_2$ over verbatim procedures) and `0% → 50%` on a fictional SDK ($M_1$).

---

## Documentation

* [**TECHNICAL_REPORT.md**](TECHNICAL_REPORT.md) — Complete technical report covering architecture, math/loss design, $G_f$ vs. $G_c$, copy-assembly, manual teaching, HotpotQA context-overload results, negative ablations, and open gaps.
* [**OBJECTIVE.md**](OBJECTIVE.md) — Primary research objectives (decoupling, capability-per-compute, zero-growth adaptation).
* [**ARCHITECTURE.md**](ARCHITECTURE.md) — Detailed system specification (`v0.4`).
* [**RESULTS.md**](RESULTS.md) — Recorded validation-scale measurements and negative experiments.
* [**MIND.md**](MIND.md) — Two-layer memory, calibrated belief, executive deliberation, and perception design.
* [**ROADMAP.md**](ROADMAP.md) & [**RUNBOOK.md**](RUNBOOK.md) — Phase status and training/evaluation commands.
* [**space/README.md**](space/README.md) & [**space/TESTING.md**](space/TESTING.md) — Hugging Face Gradio + ZeroGPU interactive Space demo and full deployment/testing setup.

---

## Repository Layout

```text
ada/
├── config.py          # central dataclasses & VRAM placement budgets
├── representation.py   # SharedTokens (K-token sequence) & KnowledgeChunk
├── specialists/        # frozen M1 (language), M2 (logic), GPU placement budget
├── adapters/           # sequence-valued cross-modal adapters & InfoNCE loss
├── orchestrator/       # PM orchestrator & executive TokenAssembler / CopyGate
├── ice/                # external Gc: BeliefStore, EpisodeLog, PassageStore, Reranker, graph clients
├── executive/          # steppable System-2 Deliberator, JSON strategies & grounding critic
├── skills/             # declarative skill recipes, semantic selector & executor
├── senses/             # local CPU ASR (faster-whisper) with confidence scaling
├── pipeline/           # end-to-end orchestration pipeline
├── eval/               # decoded-text evaluator & baselines
└── cli.py / serve.py   # CLI (health / run / eval) & HTTP inference server
dashboard/              # standalone web console (chat, live brain trace, teach, manual thinking)
scripts/                # SFT, KD, adapter alignment, routing, GRPO, and eval benchmarks
tests/                  # pytest suite
```

---

## Quick Start

```bash
pip install -r requirements.txt

# Check local memory store & endpoint health (no GPU required):
python -m ada.cli health

# Run core unit tests:
pytest

# Run memory & executive subsystem checks:
python scripts/test_mind_memory.py
python scripts/test_executive.py
```

Running full specialist inference or training benchmarks requires CUDA PyTorch, `transformers`, `accelerate`, and `bitsandbytes` (see [RUNBOOK.md](RUNBOOK.md) and [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md#6-current-implementation-state-gaps--known-regressions) for current environment prerequisites).

---

## License

ADA is released under the [**ADA Revenue-Share License v1.0**](LICENSE):
* **Non-commercial, personal, and research use:** Royalty-free (`0%`).
* **Commercial use (`<= $1,000 USD` cumulative gross revenue):** Royalty-free (`0%`).
* **Commercial use (`> $1,000 USD` cumulative gross revenue):** **1% gross revenue share** on revenue above `$1,000 USD`, payable quarterly (upstream models and dependencies remain under their own licenses).
