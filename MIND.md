# ADA — The Mind Plan (v1)

> **CONFIDENTIAL — Imperial Trade Secret.**
> Design document — approved direction. **Status: Phase 1 (Memory, §A–§D) IMPLEMENTED**
> (`ada/ice/`: belief_store, episodes, embedder; 25/25 tests) · **Phase 2 (Executive, §F)
> IMPLEMENTED** (`ada/executive/`: deliberator, symbol-grounding critic, strategies-as-data,
> manual thinking mode; 24/24 tests) · **Phase 3a (Ears, §E) IMPLEMENTED** (`ada/senses/ears.py`:
> local ASR, confidence→belief-prior bridge). Eyes (§E M3) and sleep (Phase 4) remain design.
> Scope: autobiographical memory, calibrated belief, memory hygiene, hybrid retrieval,
> senses (vision/hearing), and moving *reasoning* into the executive (PM).
> Source decisions: Commander session 2026-06-10.

---

## A. The Two-Layer Mind — autobiographical memory

ADA becomes **two minds in one body**, sharing the same frozen Gf core:

```
            ┌──────────────────────────────────────────────┐
            │  LAYER 2 — EXPERIENCE  (autobiographical)     │   self-written,
            │  auto-captures everything she comes in        │   on the fly,
            │  contact with: conversations, her own         │   lower default
            │  answers, corrections, what she sees/hears    │   confidence
            ├──────────────────────────────────────────────┤
            │  LAYER 1 — CORE  ("baby ADA", what exists     │   taught-only,
            │  today): explicitly taught facts/procedures   │   curated, stable
            ├──────────────────────────────────────────────┤
            │  FROZEN Gf CORE: M1 · M2 · PM · adapters      │   never grows
            └──────────────────────────────────────────────┘
```

- **Layer 1 — the Core (exists today).** Teach-only. Explicit lessons via the console's
  Teach mode (or seed scripts). High default confidence. This *is* baby ADA and stays
  intact as the stable identity.
- **Layer 2 — the Experience layer (new).** **Self-actualizing:** every interaction is
  recorded as an *episode* without anyone pressing "teach" — what was asked, what she
  recalled, what she answered, what feedback came back, what her senses (later: M3/M4)
  perceived. From episodes she distills candidate knowledge *herself*, marked as
  self-learned with modest confidence.
- **Episode record (autonoetic — memories about herself):**
  `{when, who, said, my_recall, my_answer, my_confidence, feedback, distilled}`
- **Separation semantics:** recall merges both layers, weighted by confidence; provenance
  tag says which layer a memory came from. Layer 2 is **wipeable and sandboxable** —
  so we can A/B test *baby ADA* (L1 only) against *experiential ADA* (L1+L2) on the same
  scripted session and measure what living adds. (This is the testing requirement.)
- **Consolidation ("sleep", see §C):** a periodic pass distills stable, repeatedly-useful
  Layer-2 knowledge into promotion candidates for Layer 1.

## B. Calibrated belief — confidence without absolute certainty

Every memory (both layers) carries a **belief state**, not just text:

```
{ text, confidence ∈ [0.02 .. 0.98], source: taught|experienced|inferred,
  first_seen, last_used, support: [...], contradicts: [...] }
```

- **Never 0, never 1 — by construction.** Confidence is clamped inside (0,1):
  epistemic humility is structural, not a prompt instruction.
- **Update rules (simple, Bayesian-flavored, all data-side — the core stays frozen):**
  - independent corroboration → up (more than repetition by the same source)
  - contradiction → both sides down + a **conflict link** (neither is deleted)
  - taught-by-Commander prior > self-experienced prior > self-inferred prior
  - decay for volatile/unused beliefs (see §C forgetting)
- **Conflicts coexist, linked.** Recall surfaces the stronger belief *hedged*, and can
  mention the rival: "Provavelmente Aurora — embora eu já tenha ouvido Nova."
- **Confidence → language.** A verbalization map turns belief into human epistemic
  speech: high → "é", medium → "acho que / provavelmente", low → "não tenho certeza…",
  conflicted/empty → **she asks** ("pode me ensinar?"). The ask-when-uncertain loop is
  the child behavior: low confidence triggers curiosity, and the answer she receives
  becomes a high-value Layer-2 episode.
- **Calibration is measurable:** track whether her 0.8-confidence answers are right
  ~80% of the time (ECE-style); this becomes a standing metric in RESULTS.

## C. Memory hygiene — fixing the "notebook" flaws

The current store is faithful but uncritical. Four mechanisms, all off the hot path:

1. **Write-verify.** After every write, immediately probe-recall it; if it doesn't come
   back, re-chunk/rephrase and retry. (We *measured* the graph dropping facts 3×; never
   trust a write blindly again.)
2. **Whole-unit procedures.** Stop sentence-splitting step sequences: a formula, recipe,
   or multi-step procedure is stored as **one unit with ordered steps**. Splitting is
   for independent facts only.
3. **Dedup-on-write.** A near-duplicate doesn't append — it **merges and raises
   confidence** of the existing belief (repetition becomes evidence, not clutter).
4. **Consolidation + forgetting ("sleep").** A scheduled curator pass: distills episodes
   → semantic beliefs; promotes stable Layer-2 knowledge to Layer-1 candidates; decays
   unused, uncorroborated beliefs. Decayed memories are **archived, not erased** — an
   autobiography keeps its past ("eu costumava acreditar…").

On the **authority safeguard** (Commander: "just a safeguard, thinking of removing it"):
agreed to drop authority as *access control*. But keep **provenance as data** — *who/when*
is an input to the confidence update rules (§B); removing the gate is fine, removing the
record would break belief updating.

## D. Retrieval — hybrid (lexical IS good, sometimes)

Answer to "could lexical be good in any cases?" — **yes, and we should keep it**:

| lexical (token-overlap/BM25) wins | embeddings win |
|---|---|
| exact symbols: API names, formulas, numbers, ports | paraphrase ("quem manda?" → "comandante") |
| proper nouns, codes, short keyword queries | cross-language (PT-BR question ↔ EN memory — a measured failure) |
| deterministic, debuggable, zero-model, instant | conceptual/fuzzy queries |
| feeds the **copy doctrine** (exact spans to copy) | long, descriptive questions |

**Plan: hybrid retrieval** — run both channels and fuse (reciprocal-rank fusion),
weighted by belief confidence. The embedder already exists in the stack (the 384-dim
local model Graphiti uses); no new dependency. Lexical stays as the *precision* channel,
embeddings as the *recall* channel.

## E. Senses — vision and ears as modules (M3, M4)

Both follow the law of the architecture: **a frozen pretrained specialist + a thin
adapter, emitting text+structure** into the pipeline — never raw embeddings fused into
the core (the SMAI mistake, not repeated).

- **M4 — Ears (first; cheap and immediate).** Local ASR (e.g. faster-whisper, strong
  PT-BR, runs on the RTX) → transcript + speaker/prosody tags. Replaces the browser's
  speech engine so hearing is *hers*, offline and private. Crucially: ASR confidence
  maps **directly** into §B belief confidence — a mumbled lesson is stored as a less
  certain belief. Everything heard flows into Layer 2 (autobiography: "o que eu ouvi").
- **M3 — Eyes.** A small frozen VLM (candidate: Qwen2.5-VL-3B-class) → scene/object/
  OCR descriptions as text+structure. Same episodic write path ("o que eu vi").
- **VRAM reality (16 GB):** M1+M2 ≈ 11 GB resident. M3/M4 are **load-on-demand**
  (quantized, swapped in per route) — the PM's routing already decides *which*
  specialists a query needs; senses join that decision. Offloading stays reserved for
  baselines/bench, not for ADA's hot path.

## F. Reasoning — into the prefrontal cortex (the PM as executive)

Decision: **reasoning is not a module — it lives in the executive.** M2 is and remains a
*calculator* (precise, narrow). What's missing is not more logic; it's **deliberation**.

The PM grows from router/assembler into a **deliberative executive** running a
System-2 loop over the frozen primitives:

```
1. DECOMPOSE   break the query into sub-goals                 (plan)
2. GATHER      per sub-goal: recall (ICE) · compute (M2) ·    (evidence)
               perceive (M3/M4)
3. TEST        draft an answer, then CRITIQUE it against the  (self-check)
               gathered evidence; revise or gather more;
               if confidence is low → ASK (curiosity, §B)
4. ASSEMBLE    copy exact symbols (copy doctrine), M1         (speak)
               verbalizes, hedged by belief confidence
```

- **Human-style reasoning is taught, not trained.** Deliberation *strategies*
  (means–ends analysis, elimination, analogy, decompose-and-verify, ask-when-stuck) are
  stored as **reasoning recipes in ICE** — data, exactly like skills (Objective 3). The
  frozen executive *executes* whatever strategies she has been taught. Teaching her to
  think becomes literal: a Teach-mode lesson can be a *way of thinking*.
- **Manual thinking mode (console).** The dashboard gains a step-through mode: the loop
  **pauses at each step** — you see the plan, the recall, the draft, the critique — and
  you can correct any step before she continues. Every correction is an autonoetic
  Layer-2 episode ("fui corrigida no passo 2"), and consolidation (§C) turns repeated
  corrections into reasoning habits. **This is how she learns to think like us — by
  being walked through it.**
- M2 stays the exact-computation primitive the executive calls; a sandboxed code-runner
  may join later as a second "calculator."
- Training posture unchanged: the executive logic is recipes + small heads; GRPO later
  tunes step-selection. The core stays frozen; she gets wiser by Gc, not bigger by Gf.

## G. Test protocol — "for testing her"

- **A/B identity test:** same scripted session against *baby ADA* (L1) vs *experiential
  ADA* (L1+L2): does L2 retain conversation knowledge? does she use it later unprompted?
- **Calibration:** ECE-style — does stated confidence match accuracy? (target: monotone,
  no 1.0s ever)
- **Conflict drill:** teach contradictions deliberately; verify both survive, linked,
  hedged, and that corroboration resolves the winner over time.
- **Curiosity:** rate of *asking* when confidence is low (should rise, not hallucinate).
- **Hygiene:** write-verify pass rate; dedup rate; procedure-unit retrieval (no more
  fragment recalls).

## Build order (when implementation is approved)

| phase | what | why first |
|---|---|---|
| **1 — Memory** | episodic capture (L2) · belief fields + update rules · write-verify · whole-unit procedures · dedup · hybrid retrieval | everything else writes into it; no new models needed |
| **2 — Executive** | deliberation loop in PM · reasoning recipes · manual thinking mode in console | uses Phase-1 confidence + episodes |
| **3 — Senses** | M4 ears (ASR→belief confidence) then M3 eyes | producers into the autobiography |
| **4 — Sleep** | consolidation/forgetting cycle · L2→L1 promotion · GRPO step-tuning | needs accumulated experience to be meaningful |

---
*Plan v1 — nothing above is implemented. ARCHITECTURE.md remains the spec of what IS;
this file is the spec of what's NEXT. Supersedes the "manual thinking" note in
dashboard/README.md.*
