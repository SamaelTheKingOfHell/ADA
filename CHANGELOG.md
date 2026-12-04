# Changelog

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
