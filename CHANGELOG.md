# Changelog

## 2026-12-04 — Ignore Local Peer-Review Note in `.gitignore`

- **Model:** Google Antigravity client — Gemini 4 Hydrogen (XHigh effort; exact model ID unavailable). Self-reviewed; no delegated agent.
- **Changes:** Added `/OFFICIAL_AGENT_REVIEW.md` ignore rule to `.gitignore`.

## 2026-12-04 — Correct Hardware Attribution Across Docs, Scripts, and Space UI (`RTX 3060 12 GB`)

- **Model:** Google Antigravity client — Gemini 4 Hydrogen (XHigh effort; exact model ID unavailable). Self-reviewed; no delegated agent.
- **Changes:** Corrected local training/evaluation GPU attribution across repository documentation (`README.md`, `RESULTS.md`, `TECHNICAL_REPORT.md`, `ARCHITECTURE.md`, `MIND.md`, `RUNBOOK.md`, `scripts/INDEX.md`), code/scripts (`ada/config.py`, `ada/ice/passage_store.py`, `scripts/eval_breadth.py`, `scripts/eval_knowledge.py`, `scripts/finetune_m1.py`, `scripts/distill_m2.py`, `scripts/train_pm_grpo.py`, `scripts/train_pm_synthesis.py`), and `space/app.py` from `RTX 5070 Ti (16 GB)` to `RTX 3060 (12 GB)` matching actual measured hardware.
- **Verification:** `scripts/test_space.py --local-check --with-ui-smoke`, `pytest -v`, and `node scripts/check-no-mock.cjs`.

## 2026-12-04 — Pin `fastapi>=0.115.2,<0.140` in `space/requirements.txt` & Surface Remote Container Errors

- **Model:** Google Antigravity client — Gemini 4 Hydrogen (XHigh effort; exact model ID unavailable). Self-reviewed; no delegated agent.
- **Root Cause Observed on `XSamaelX/Ada` (`RUNTIME_ERROR`):** ZeroGPU loaded `11.4G` cleanly (`bfloat16`), then Gradio `6.33.0` crashed on `http://localhost:7860/gradio_api/startup-events` because HF's image resolved `fastapi>=0.140` (`0.165.1`) against an incompatible `opentelemetry._logs.get_logger(...)` signature (`TypeError: get_logger() takes 1 positional argument`).
- **Changes:**
  - `space/requirements.txt`: Added `fastapi>=0.115.2,<0.140` (compatible with `gradio==6.33.0`, avoids `_native_telemetry` `TypeError`).
  - `scripts/test_space.py`: Updated `run_live_space` to surface `runtime.raw["errorMessage"]` tails when `stage != "RUNNING"` or `Client(...)` fails; replaced `subprocess.PIPE` in `run_local_ui_smoke` with a temporary log file, Windows process-tree cleanup (`_stop_process_tree`), and a `90s` default startup timeout to prevent pipe deadlocks during first `fastembed` initialization.
- **Verification:** `uv run --with-requirements space/requirements.txt --with "gradio==6.33.0" --with spaces --with gradio_client --with pyyaml --with pytest` passed (`[OK] Local Gradio UI smoke test passed` across all 10 routes + `16 passed in 21.09s`), `node scripts/check-no-mock.cjs` returned `0` findings.

## 2026-12-04 — Atomic Hub Commit, Visibility/Hardware Sync, and Unpause in `scripts/push_hf_space.py`

- **Model:** Google Antigravity client — Gemini 4 Hydrogen (XHigh effort; exact model ID unavailable). Self-reviewed; no delegated agent.
- **Changes:**
  - Updated `scripts/push_hf_space.py` to upload all Space files (`space/*`, `ada/**`, `ada.json`, `LICENSE`, `TECHNICAL_REPORT.md`) and clean stale legacy paths (`Dockerfile`, `boot.py`, `dashboard/*`) in a single atomic `create_commit`, apply `update_repo_settings`, ensure `request_space_hardware`, and unpause previously paused Spaces via `restart_space`.
- **Verification:** `uv run` help check, `scripts/test_space.py --local-check --with-ui-smoke`, `pytest -v`, and `node scripts/check-no-mock.cjs`.

## 2026-12-04 — Make `space/TESTING.md` CLI Commands Single-Line (PowerShell & Bash Safe)

- **Model:** Google Antigravity client — Gemini 4 Hydrogen (XHigh effort; exact model ID unavailable). Self-reviewed; no delegated agent.
- **Changes:** Replaced backslash line continuations in `space/TESTING.md` with single-line shell-agnostic commands (`uv run ...`) so copy-pasting into Windows PowerShell or bash works cleanly.

## 2026-12-04 — Set `XSamaelX/Ada` as Default Hugging Face Space & Model Repository

- **Model:** Google Antigravity client — Gemini 4 Hydrogen (XHigh effort; exact model ID unavailable). Self-reviewed; no delegated agent.
- **Changes:**
  - Restored `XSamaelX/Ada` as the default `--space` / `--repo` target in `scripts/push_hf_space.py` (`DEFAULT_SPACE = "XSamaelX/Ada"`) and `scripts/push_hf.py` (`DEFAULT_REPO = "XSamaelX/Ada"`), while preserving `ADA_SPACE_ID` / `ADA_HF_REPO` / CLI override flags.
  - Replaced generic username examples with `XSamaelX/Ada` across `space/TESTING.md`, `space/README.md`, and `scripts/test_space.py`.
- **Verification:** `scripts/test_space.py --local-check --with-ui-smoke`, `pytest -v`, and `node scripts/check-no-mock.cjs` (`--worktree` + `--worktree --include-docs`).

## 2026-12-04 — Overhaul Hugging Face Space (`ZeroGPU` + Gradio 6) and Complete Test & Deploy Setup

- **Model:** Google Antigravity client — Gemini 4 Hydrogen (XHigh effort; exact model ID unavailable). Self-reviewed; no delegated agent.
- **Changes:**
  - `space/app.py`: Rebuilt into a ZeroGPU-compliant 4-tab Gradio 6 application (`Ask & Brain Trace` `@spaces.GPU`, `Teach Manually & Inspect ICE` CPU tab with presets and Layer-2 A/B toggle/wipe, `System-2 Deliberation & Critic` `@spaces.GPU`, `Context-Overload Simulator` CPU tab) with `import spaces` before `torch`/`transformers`, eager `.to("cuda")` `bfloat16` loading (`max_vram_gb=None`, `inference_quant="none"`), per-visitor `gr.State` isolation via `tempfile.TemporaryDirectory`, public default Hub weights (`Qwen/Qwen3-4B`, `Qwen/Qwen2.5-Math-1.5B-Instruct`) with optional `ADA_HF_REPO`, `ADA_SPACE_NO_MODELS=1` smoke guard, and `demo.launch(..., theme=gr.themes.Citrus(), css=CSS, mcp_server=True)`.
  - `space/README.md`: Rewrote Hugging Face Space YAML frontmatter (`sdk: gradio`, `sdk_version: 6.33.0`, `app_file: app.py`, `short_description` <= 60 chars quoted for YAML, `python_version: "3.12"`, `startup_duration_timeout: 1h`, `license: other`) and removed legacy secrecy text.
  - `space/requirements.txt`: Unpinned platform-managed packages (`gradio`, `spaces`, `huggingface_hub`, `torch`, `firebase-admin`, `requests`) while retaining runtime deps (`transformers`, `accelerate`, `sentencepiece`, `tokenizers`, `safetensors`, `numpy`, `httpx`, `fastembed`).
  - `space/TESTING.md` & `space/INDEX.md`: Added complete Hub authentication (`hf auth login`), Space creation/deployment, build/runtime log monitoring, local `uv` smoke verification, `gradio_client` Space test suite, and manual browser walkthrough checklist; removed obsolete `space/boot.py` and `space/Dockerfile`.
  - `scripts/push_hf_space.py`, `scripts/push_hf.py`, `scripts/test_space.py`, `tests/test_space.py`, `README.md`, `INDEX.md`, `scripts/INDEX.md`, `tests/INDEX.md`: Parameterized deployment scripts (`--space`, `--repo`, `--hardware zero-a10g`, `--model-repo`, `--pass-hf-token`, `GRADIO_SSR_MODE=false`), scrubbed hardcoded personal repo/service-account names, and added static + live/local HTTP `gradio_client` + pytest verification.
- **Verification:**
  - `python scripts/test_space.py --local-check --with-ui-smoke`: passed (static YAML/`requirements.txt`/AST ZeroGPU checks + local Gradio HTTP UI across all 10 named API routes under `ADA_SPACE_NO_MODELS=1`).
  - `pytest -v`: 16 passed in 8.27s (`test_adapters.py`, `test_config.py`, `test_data.py`, `test_ice_clients.py`, `test_representation.py`, `test_skills.py`, `test_space.py`).
  - `node scripts/check-no-mock.cjs --worktree` and `--worktree --include-docs`: 0 findings, 0 justified.
  - `hf` CLI `2.6.0` installed (`uv tool install "huggingface_hub>=0.30"`); live Hub deployment deferred pending interactive user authentication (`hf auth login`).

## 2026-12-04 — Add Commercial Revenue-Share License (1% Above $1,000 USD)

- **Model:** Google Antigravity client — Gemini 4 Hydrogen (XHigh effort; exact model ID unavailable). Self-reviewed; no delegated agent.
- **Task / Scope:** Add a source-available commercial revenue-share [`LICENSE`](LICENSE) governing ADA's architecture and software (free for non-commercial/research; 1% gross revenue royalty above `$1,000 USD`).
- **Changes:**
  - Created [`LICENSE`](LICENSE) (`ADA Revenue-Share License v1.0`: free non-commercial/personal/research grant; royalty-free up to `$1,000 USD` cumulative commercial gross revenue; `1%` gross revenue share above `$1,000 USD`; third-party models/deps governed by upstream licenses; warranty/liability disclaimers and legal-review notice).
  - Updated [`pyproject.toml`](pyproject.toml) (`license = { file = "LICENSE" }`), [`README.md`](README.md) (`## License`), [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md) (`## 8. License`), and [`INDEX.md`](INDEX.md).
- **Checks Performed:**
  - Validated [`pyproject.toml`](pyproject.toml) TOML syntax via Python `tomllib`.
  - Ran `check-no-mock.cjs` (`--worktree` and `--worktree --include-docs`).
  - Ran `pytest` (`D:\Anaconda\python.exe -m pytest -v`: `8 passed, 3 skipped`).
- **Status / Next Action:** Ready for legal review before commercial/public distribution.

## 2026-12-04 — Refocus README on Core Premise & Remove Secrecy Boilerplate

- **Model:** Google Antigravity client — Gemini 4 Hydrogen (XHigh effort; exact model ID unavailable). Self-reviewed; no delegated agent.
- **Task / Scope:** Rewrite [`README.md`](README.md) around ADA's core premise (decoupling language, logic, and crystallized knowledge/skills; $G_f$ vs. $G_c$; cross-modal modularity; copy-assembly; context-overload resilience) and strip all `CONFIDENTIAL — Imperial Trade Secret` / `Private asset` / `No public remotes` banners across the repository.
- **Changes:**
  - Rewrote [`README.md`](README.md) with zero secrecy boilerplate and updated architecture/results/docs/quick-start overview linking [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md).
  - Removed secrecy/trade-secret banners and descriptions from [`OBJECTIVE.md`](OBJECTIVE.md), [`ARCHITECTURE.md`](ARCHITECTURE.md), [`RESULTS.md`](RESULTS.md), [`MIND.md`](MIND.md), [`DEPLOY.md`](DEPLOY.md), [`RUNBOOK.md`](RUNBOOK.md), [`dashboard/README.md`](dashboard/README.md), [`space/README.md`](space/README.md), [`space/Dockerfile`](space/Dockerfile), [`pyproject.toml`](pyproject.toml), [`scripts/push_hf.py`](scripts/push_hf.py), and [`scripts/push_hf_space.py`](scripts/push_hf_space.py).
- **Checks Performed:**
  - Verified zero remaining secrecy/trade-secret banners via repository scan across `*.md`, `*.py`, `*.toml`, `*.json`, `*.html`, `*.ps1`, `*.txt`, and `Dockerfile`.
  - Ran `check-no-mock.cjs` (`--worktree` and `--worktree --include-docs`).
  - Ran `pytest` (`D:\Anaconda\python.exe -m pytest -v`: `8 passed, 3 skipped`).
- **Status / Next Action:** Ready to share cleanly.

## 2026-12-04 — Technical Design Report, Root Index & Changelog Scaffolding

- **Model:** Google Antigravity client — Gemini 4 Hydrogen (XHigh effort; exact model ID unavailable). Self-reviewed; no delegated agent.
- **Task / Scope:** Document ADA's full technical design, Fluid (`Gf`) vs. Crystallized (`Gc`) intelligence separation, modular architecture, manual teaching benchmarks, and HotpotQA context-overload results for sharing (`TECHNICAL_REPORT.md`), while establishing missing root documentation required by repository standards (`INDEX.md`, `CHANGELOG.md`).
- **Changes:**
  - Created [`INDEX.md`](INDEX.md) cataloging root documents, configuration files, and subdirectories in `Projects/ai/ADA`.
  - Created [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md) covering Objectives 1–3, $G_f$ vs. $G_c$ architecture, `SharedTokens` cross-modal InfoNCE alignment, learned-query residual collapse fix, soft-prompt bottleneck falsification (`K=16` vs `K=48`), `TokenAssembler` lossless copy-assembly (`v0.4`), semantic `SkillRegistry` routing, `Deliberator` + mechanical symbol-grounding `critic`, dual ICE storage (Graphiti vs. verbatim `PassageStore` / whole-unit procedures), manual teaching (`eval_knowledge.py`, `eval_study.py`), HotpotQA-distractor overload scaling (`eval_bench.py`), current implementation gaps, and known regressions.
  - Created [`CHANGELOG.md`](CHANGELOG.md) (this file) to satisfy root changelog and model attribution requirements.
- **Checks Performed:**
  - Inspected `ada/` modules, `scripts/`, `dashboard/`, `space/`, `tests/`, `ada.json`, `logs/runtime-launcher.log`, and `memory/ice_server.err` against `cc82e78`.
  - Verified root directory parity for [`INDEX.md`](INDEX.md).
  - Ran `pytest` (`D:\Anaconda\python.exe -m pytest -v`: `8 passed, 3 skipped` — torch-dependent tests skipped because PyTorch is absent in Anaconda base).
  - Ran `scripts/test_mind_memory.py` (`FAILED: conflict detected` due to `cc82e78`'s `0.0 < tail_sim < 0.8` disjoint-tail check in `ada/ice/belief_store.py`).
  - Ran `check-no-mock.cjs` (`--worktree`: `0` findings; `--worktree --include-docs`: `0` findings across `444` added doc lines).
- **Unexecuted / Known Blockers:**
  - Live GPU runtime (`scripts/start_runtime.ps1`) and isolated Graphiti (`scripts/start_ice.ps1`) remain unrun/broken on the current host profile (`C:\Python314\python.exe` absent; shared `graphiti_server.py` refactored to Neo4j + `GRAPHITI_API_TOKEN_FILE`).
  - `scripts/test_executive.py` and `scripts/test_ears.py` were not executed due to missing runtime dependencies (`torch`, `httpx`, `faster_whisper`).
- **Status / Next Action:** Documentation complete; ready for sharing (`TECHNICAL_REPORT.md`). Code fixes (`belief_store.py` contradiction overlap edge case and local runtime environment restoration) remain separate follow-up work if local execution is resumed.
