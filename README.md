# ADA

> **CONFIDENTIAL — Imperial Trade Secret.** Private asset. No public remotes.

> **Intelligence as coordination, not scale.** Cognition decoupled from knowledge and
> logic — small models that learn *how to use* information, with logic and knowledge
> externalized into modular, swappable parts. See [OBJECTIVE.md](OBJECTIVE.md).

Frozen language (**M1**) and logic (**M2**) specialists, coordinated by a
lightweight orchestrator (**PM**) over a **shared, sequence-valued** representation,
with knowledge served by the **Imperial Memory Fabric** (Letta + Graphiti).
Designed for **RTX 5070 Ti** (Blackwell, NVFP4) via a Python-train → compiled-runtime
hybrid. Full design: [ARCHITECTURE.md](ARCHITECTURE.md).

The three things SMAI got wrong, fixed here:
1. The shared space is **genuinely shared** (adapters aligned cross-modally).
2. Representations are **sequence-valued** (K tokens) so the PM **assembles**, not averages.
3. Everything is **judged on decoded text**, end to end, against real baselines.

## Status — Phase 0 (scaffolding & contracts)

Package skeleton is in place; interfaces are real. Adapters/PM are untrained, so the
pipeline runs structurally but is **not yet a working model** — by design (no faked
competence). See [ROADMAP.md](ROADMAP.md).

## Layout

```
ada/
├── config.py          # central config (decisions encoded)
├── representation.py   # SharedTokens (K-token seq) + KnowledgeChunk + enums
├── specialists/        # frozen M1 (Qwen3-4B) + M2 (Nemotron-distilled)
├── adapters/           # sequence-valued, cross-modally aligned adapters
├── orchestrator/       # PM: routing, memory control (GRPO), synthesis-as-assembly
├── ice/                # Imperial Memory Fabric client (Letta + Graphiti)
├── pipeline/           # end-to-end engine
├── eval/               # honest decoded-text eval + baselines
└── cli.py              # health / run / eval
tests/                  # config, representation, ICE parsing, adapter/PM shapes
```

## Quick start

```bash
pip install -r requirements.txt

# Check the Imperial Memory Fabric (needs the Letta/Graphiti daemons up; no models):
python -m ada.cli health

# Run tests:
pytest

# Start ADA's private ICE + CUDA console:
powershell -ExecutionPolicy Bypass -File scripts/start_runtime.ps1
```

`run`/`eval` require the models and trained adapter/PM weights (Phases 1–3).
