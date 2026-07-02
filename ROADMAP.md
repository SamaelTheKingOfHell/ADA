# Roadmap: ADA

Phases follow the build order in [ARCHITECTURE.md](ARCHITECTURE.md) §10. Each gate
is validated on **decoded output** before the next phase begins.

## Phase 0: Scaffolding & Contracts  ← current
- [x] Clean repo + architecture spec (v0.3)
- [x] Empire scaffolding (OBJECTIVE, ROADMAP, INDEX files)
- [x] Python package skeleton: config, representation, ICE client, adapter/PM
      modules, pipeline + eval harness (interfaces real; trained parts flagged)
- [x] Smoke test: adapter encode/decode, PM route/gate/synthesis, alignment, ICE parsing
- [x] ICE client wired to a **live, ADA-isolated** Graphiti daemon (`:8004`, in-repo
      Kuzu store via `scripts/start_ice.ps1`); seed→recall verified end-to-end.
      Letta (`:8285`) optional — the recall path doesn't need it.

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
- [x] **Synthesis warm-start built + ran** (`scripts/train_pm_synthesis.py`):
      prefix-tuning backprop through frozen M1. END-TO-END PIPELINE NOW GENERATES
      COHERENT PT-BR (query→encode→TM1→PM.synthesize→TM1.decode→soft-prompts→M1).
- [ ] **Synthesis on the M1+M2 integration path**: current warm-start trained only
      the M1-only path, where soft-prompts are redundant with M1's own prompt
      (CE −0.014 vs baseline = marginal). Real value needs training synthesis to
      fold in M2/ICE tokens on composite tasks (where M1 alone can't answer).
- [ ] Run GRPO memory controller; then end-to-end eval vs baselines

## Phase 4: RTX runtime
- [x] Local Palace wake runtime: CUDA-only launcher, private ICE dependency startup,
      asynchronous load phases, INT8 specialists on GPU, and device-wide 14 GB ceiling
      with bounded RAM offload fallback.
- [ ] Export specialists to TensorRT-LLM (NVFP4); GGUF fallback
- [ ] C++/Rust host wiring M1 ⇄ PM ⇄ M2 ⇄ ICE; fused PM+adapters

## Phase 5: Validation
- [x] End-to-end eval runner — ADA vs M1-alone vs tool-agent (`scripts/run_eval.py`)
- [x] Runbook tying the full sequence together (`RUNBOOK.md`)
- [ ] Run it: ADA must beat both baselines on Canarim (decoded F1) — needs trained weights
- [x] **Modularity test PASSED**: swapped M2 (0.5B → Qwen2.5-Math-1.5B, hidden
      896→1536), retrained ONLY TM2 (TM1/M1/PM frozen) → aligned into the existing
      space (gap +0.53). New M2 GSM8K 87.5% vs M1-alone 55% → real complementarity.
- [x] **Integration synthesis + GSM8K eval** (N=200 @512-tok): ADA 82.5% beats
      M1-alone 45.0% (**+37.5%**) but loses to M2-alone 92.0% (−9.5%) — the K=16
      synthesis bottleneck is lossy (~10pts) on a pure-specialist task. See RESULTS.md.
- [ ] **Composite-task eval** (language+logic, neither specialist alone suffices) —
      where ADA's blending should beat BOTH specialists. The real value test.
- [x] Tried larger bottleneck (K=16→48): **NEGATIVE** — ADA 76% < 82.5% (capacity
      isn't the limiter; M1 regenerating the answer is). See RESULTS.md.
- [ ] **GRPO** (reward correct final answer) — the lever that directly preserves the
      answer through synthesis. Next experiment.
- [x] **Objective 3 — recipe-following coordinator built + demonstrated**: skills as
      data (semantic selector + executor over frozen primitives), runtime skill-add with
      NO retraining; coding emerged from frozen reasoning+language. Selector tuning is the
      open wrinkle. See RESULTS.md.
- [x] **Selector wrinkle FIXED (console field bug)**: "Hello ada" routed to
      math_explained (flat 0.60/0.59/0.56 board, no smalltalk option) → M2 chatted, copy
      doctrine copied nonsense, template forced "resposta final: 5". Fix: `conversa`
      recipe (M1-only) + EN examples in every recipe (language ≠ routing feature) +
      near-tie guard (flat board never forces a solve recipe). Calibrated on a 16-query
      battery via the new `/api/route` probe: 16/16 sensible, live-verified.
- [x] Found: the **trained route head is brittle** (overfit PT-BR templates, misroutes
      OOD/English) — the semantic recipe selector supersedes it.
- [x] Re-measured **Objective 2** via the selector: **routing FIXED** (20/20 English
      math → math_explained) but **NO cost-win** — ADA ties a *smaller* 3B monolith on
      math (75 vs 80) while costing more; M2 92% → ADA 75% (lossy merge). Obj 2 is
      **blocked by the synthesis bottleneck**, not routing.
- [x] **Merge fixed by the copy-assembler (not GRPO):** the PM now COPIES exact tokens
      from the specialist (ARCHITECTURE v0.4 §6) instead of regenerating. Lossless
      (copy == M2 exactly). Wired in → **Objective 2 UNBLOCKED**: ADA math 75→90%, now
      beats the 3B monolith on math + language (N=20). See RESULTS.md.
- [ ] Confirm at larger N + vs a 7B monolith; build the **learned copy-gate** (weave
      exact tokens mid-sentence, not just append).
- [x] **Knowledge axis (ICE live, crystallized intelligence):** 10 private post-cutoff
      facts seeded into ADA's ISOLATED Graphiti (`:8004`) → ADA recall→M1 **8/10** vs
      7B monolith **0/10** (confabulates). No monolith size helps. See RESULTS.md.
- [x] **Study-then-test (the paradigm test):** taught ADA two NOVEL subjects via ICE,
      same frozen core before/after → coding **0→50%** (Aether SDK), math **0→100%**
      (invented operators, M2 reasoning over the rule); monolith **0** (can't study).
      Found ICE needs two stores: facts→graph, procedures→**verbatim passages**
      (`ada/ice/passage_store.py`) — Graphiti drops formulas. See RESULTS.md.
- [ ] Grounding fix: extend the **copy-doctrine to recalled facts** (copy retrieved
      symbols) — closes coding's 3 prior-fallback misses. (Abstain-on-empty-recall is DONE
      via the belief-store context instruction.)

## Phase M: The Mind (MIND.md) — memory → executive → senses → sleep
- [x] **M1 — Memory (Phase 1 IMPLEMENTED, 25/25 tests)**: belief store (confidence ∈
      (0,1) by construction, source priors, dedup-corroboration, contradiction links,
      whole-unit procedures, write-verify, hybrid lexical+multilingual retrieval);
      autobiographical Layer 2 (episodes + on-the-fly distillation + correction
      feedback); wipe/sandbox for baby-vs-experiential A/B; console: Experience tab,
      belief badges, observe trace. `scripts/test_mind_memory.py`.
- [x] **M2 — Executive (IMPLEMENTED, 24/24 tests)**: deliberative System-2 loop
      (`ada/executive/`): decompose→recall→solve→draft→critique→assemble; reasoning
      strategies as teachable JSON data (fato/calculo/investigar + runtime add); the
      mechanical **symbol-grounding critic** (ungrounded exact symbols → stricter
      re-draft → forced honest abstain — the deterministic confabulation fix); **manual
      thinking mode** in the console (step-through, correct recall/draft mid-thought,
      corrections become episodes). `scripts/test_executive.py`.
- [x] **M3a — Ears (IMPLEMENTED)**: `ada/senses/ears.py` — local faster-whisper (CPU
      int8, offline/compartmentalized; replaces the browser's cloud speech engine);
      console mic now records → `/api/hear` → transcript + confidence; **ASR confidence
      scales the spoken lesson's belief prior** (§B bridge). Closed-loop test:
      `scripts/test_ears.py` (TTS speaks → she hears → belief stored, scaled).
- [x] **Curiosity (MIND.md §B)**: she asks when she doesn't know — deterministic
      opinion path (copy on-topic belief hedged by confidence, or honestly ask to be
      taught; the 4B failed BOTH directions when free), answer-capture at boosted prior
      0.75, retrieval precision fix (stopwords + 0.30 embedding floor) so empty recall
      can actually happen. Live loop verified: ask → "ainda não sei… me ensina?" →
      taught → "ACHO QUE deus pra mim é…" (hedged at 0.75).
- [x] **Remote console (/meme)**: LAMINUS Secret Gateway as a reverse port — the PC
      dials OUT (no inbound port, closed network). `dashboard/bridge_laminus.py`
      (Admin SDK listener) ⇄ RTDB ⇄ https://laminus-secret-gateway-260606.web.app/meme
      (Google-authed, Commander-only, fail-closed rules). Root gate untouched.
      E2E verified through the cloud; unauth read/write rejected.
- [ ] **M3b — Eyes**: M3 (small frozen VLM → text+structure), same episodic write path.
- [ ] **M4 — Sleep**: consolidation/forgetting cycle, L2→L1 promotion, graph curator
      (write-verify on the slow path), GRPO step-tuning.
