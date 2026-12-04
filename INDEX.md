# Folder Index: ADA

Root directory for **ADA** (`Projects/ai/ADA`), a modular cognitive architecture decoupling frozen language (`M1`) and logic (`M2`) specialists from externalized crystallized knowledge and skills (`ICE`), coordinated by an executive orchestrator (`PM`).

## Root Documents

| File | Description |
|---|---|
| `README.md` | High-level project overview, package layout, and quick-start commands. |
| `OBJECTIVE.md` | Core thesis (*intelligence as coordination, not scale*) and Objectives 1–3. |
| `ARCHITECTURE.md` | Authoritative system architecture specification (v0.4: sequence-valued shared space, executive copy-assembler, RTX target profile, isolated ICE). |
| `TECHNICAL_REPORT.md` | Self-contained technical report and design monograph covering fluid vs. crystallized intelligence, modular decoupling, copy-assembly, manual teaching, and context-overload benchmarks. |
| `MIND.md` | The Mind Plan v1: two-layer autobiographical memory, calibrated confidence, hybrid retrieval, deliberative executive, senses, and sleep consolidation. |
| `RESEARCH.md` | Academic and industry literature grounding (Compound AI Systems, Modular Deep Learning, Neurosymbolic SLMs, Bitter Lesson counter-thesis). |
| `RESULTS.md` | Measured validation-scale metrics, negative ablations (`K=48`), copy-assembler validation, study-then-test, and HotpotQA overload scaling. |
| `ROADMAP.md` | Phased build plan and completion checklist across Phases 0–5 and Phase M. |
| `RUNBOOK.md` | End-to-end training, alignment, and evaluation sequence. |
| `DEPLOY.md` | Memory compartmentalization contract and local/service endpoint specs. |
| `LICENSE` | ADA Revenue-Share License v1.0 (free non-commercial/research; 1% commercial gross revenue above `$1,000 USD`). |
| `CHANGELOG.md` | Dated repository change history, verification status, and model attribution. |
| `INDEX.md` | Root repository directory and file index. |

## Configuration & Packaging

| File | Description |
|---|---|
| `ada.json` | Active runtime configuration (`m1_model`, `m2_model`, isolated ICE settings). |
| `pyproject.toml` | Python package build metadata (`setuptools`) and `pytest` settings. |
| `requirements.txt` | Core Python dependencies (`torch`, `transformers`, `accelerate`, `bitsandbytes`, `httpx`, `nvidia-ml-py`, `pytest`). |
| `.gitignore` | Excludes local weights (`/models/`), datasets (`/data/`), logs, local `/memory/` stores, and `/secrets/`. |

## Subdirectories

| Directory | Description |
|---|---|
| `ada/` | Main Python package (`config`, `representation`, `specialists`, `adapters`, `orchestrator`, `ice`, `executive`, `skills`, `senses`, `pipeline`, `eval`, `cli`, `serve`, `zerogpu`). |
| `scripts/` | Training, distillation, alignment, routing, GRPO, benchmark evaluation, and runtime launch scripts. |
| `dashboard/` | Standalone local web console (`server.py`, `brain.py`, `index.html`) and remote reverse bridge (`bridge_laminus.py`). |
| `space/` | Hugging Face Space Gradio + ZeroGPU demo (`app.py`, `README.md`, `requirements.txt`, `TESTING.md`). |
| `tests/` | Automated `pytest` suite covering config, data loaders, ICE clients, shared representation, adapters, PM, and skill recipes. |
| `.mind/` | Repository symbolic index in belief-store format. |
| `data/` | Local JSONL training and evaluation datasets (gitignored). |
| `logs/` | Local runtime launcher and console logs (gitignored). |
| `memory/` | Local isolated ICE storage: beliefs JSON, embedding cache, episode JSONL, legacy passages, and embedded graph DB (gitignored). |
| `models/` | Local model weights, LoRA adapters, translation adapters, PM checkpoints, and local reranker (gitignored). |
| `secrets/` | Local credentials directory excluded from version control (gitignored). |
