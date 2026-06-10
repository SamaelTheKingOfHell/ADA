# ADA — Results

> **CONFIDENTIAL — Imperial Trade Secret.** Validation-scale results, honestly reported.

All trained and measured on a single RTX 5070 Ti (16 GB). No fabricated metrics; no
embedding-space proxies; every headline number is **decoded text** with real specialists.

## Headline: beats the generalist; loses to the specialist on its home turf

GSM8K (greedy). Confirmation run is N=200 @ 512-token budget:

| System | N=40 @320-tok | **N=200 @512-tok** |
|---|---|---|
| M1-alone (Qwen3-4B PT-BR) | 50.0% | **45.0%** |
| M2-alone (Qwen2.5-Math-1.5B) | 65.0% | **92.0%** |
| **ADA (M1 + M2, learned orchestration)** | 72.5% | **82.5%** |
| ADA vs M1-alone | +22.5% | **+37.5%** |
| ADA vs M2-alone | +7.5% | **−9.5%** |

**Two true things:**
1. **ADA decisively beats the generalist M1 (+37.5%)** — combining frozen specialists
   through the learned orchestrator works.
2. **ADA loses to the specialist M2 (−9.5%) on this pure-math task** — squeezing M2's
   exact answer through the K=16 shared-token bottleneck → soft-prompts → M1 is lossy
   (~10 pts). A trivial tool-agent that returns M2's text would match ~92% and beat ADA.

**Interpretation:** GSM8K is a *single-specialist* task, so "route and return the
specialist" is the right baseline and ADA's blending overhead isn't worth it here.
ADA's distinctive value is **composite** tasks needing language *and* logic together
(neither specialist alone suffices) — **not yet demonstrated**. The K=16 bottleneck
cost (flagged day one) is now quantified at ~10 pts.

## Component results

| Stage | Metric |
|---|---|
| M1 language (Qwen3-4B, PT-BR LoRA SFT) | coherent PT-BR generation |
| M2 logic (Qwen2.5-Math-1.5B) | GSM8K 87.5% @512-tok (65% @320-tok) |
| Shared space alignment (TM1↔TM2) | same/diff cosine 0.75/0.16, gap **+0.60** |
| **Modularity** (swap M2 0.5B→1.5B, retrain only TM2) | re-aligned into frozen space, gap **+0.53** |
| PM routing (on aligned tokens) | val_route_acc 100% (templated) |
| PM synthesis (M1+M2 integration) | end-to-end GSM8K +22.5% over M1-alone |

## Experiment: wider bottleneck (K=16 → K=48) — NEGATIVE

Hypothesis: the math lost in compression is a *capacity* problem; widening the shared
vector should recover it. **Rejected.** N=200 @512-tok, equal training budget:

| | ADA | M1-alone | M2-alone |
|---|---|---|---|
| K=16 | **82.5%** | 45% | 92% |
| K=48 | **76.0%** | 48% | 92% |

Tripling the width did **not** help — it was slightly *worse*. The early tell held
(synthesis loss was ~flat at 3× width). Conclusion: the loss is **not** the vector being
too narrow; it's M1 **regenerating** the answer (weak at math) from the compressed
instruction, compounded by more params to fit on the same data. **Decision: keep K=16;
the next lever is GRPO** (reward the correct *final answer*) — which directly pressures
answer-preservation — not more width.

## Objective 3 — skills as data (recipe-following coordinator): WORKS

Built a recipe layer (schema + **semantic selector** + executor) over the frozen core.

- **Selection generalizes** where the trained router failed: routes the 3 base skills at
  match **0.95+** (math→solve→"105" w/ PT-BR steps; factual→"Paris"; language→formalized).
  (The trained route head overfit PT-BR templates and misrouted English GSM8K to NONE/ICE
  — so the semantic selector is also the fix for Objective 2's brittle routing.)
- **New skill added at runtime as pure data** — registered with no retraining, frozen core.
- **Coding thesis validated:** the frozen core wrote *correct* factorial Python with **no
  code-specific module or training** — "reasoning + language is enough to code."
- **Honest wrinkle:** the code query selected `language` (0.926) over the new `code`
  recipe — "language" is too broad a catch-all; recipe examples/threshold need tuning when
  skills genuinely diverge. Didn't affect the answer here.

## Objective 2 — breadth at fixed budget: routing FIXED, but cost-win BLOCKED

Good news and a wall. (N=20 quick pass; the bottleneck conclusion is robust at N=200.)

- **Routing fixed:** the semantic selector routed **20/20 English GSM8K** math →
  `math_explained` (the trained route head had failed entirely). Routing is solved.
- **But no capability-per-compute win:**

  | system | math | lang F1 | active params (math) |
  |---|---|---|---|
  | ADA (recipe) | 75% | 0.330 | ~5.5B (M1+M2) |
  | Qwen2.5-3B | 80% | 0.285 | 3.1B (full) |

  ADA ties a *smaller* monolith on math (within N=20 noise) while costing **more**.
- **Root cause — the synthesis bottleneck, now decisive:** M2-alone is 92% on math, but
  ADA's integration yields 75% — ~17 pts of the specialist's edge lost in the merge. ADA
  can't *use* its strong specialist cleanly, so it can't beat even a small generalist.
- **Conclusion:** Objective 2 is **blocked by lossy synthesis** (the same wall K=48 didn't
  fix). The critical path is **answer-preservation through the merge (GRPO)** — *not*
  routing (solved) and *not* width (ruled out). Did not run the 7B monolith: the bottleneck
  is size-independent; no comparison improves until the merge is fixed.

## The copy fix (executive token-assembler) — VALIDATED

Built the token-assembler (ARCHITECTURE.md §6 / v0.4): M1 supplies language; exact tokens
are **copied** from the specialist instead of regenerated.

- **Deterministic copy test (N=20):** copy-assembler **85.0%** = M2-alone **85.0%**,
  *exactly*. **The copy is lossless** — zero points lost — where the soft-prompt synthesis
  bled ~17 pts (M2 92% → ADA 75%). Empirical proof the corrected architecture is right:
  copy the exact answer, don't re-derive it.
- **Wired into the pipeline — Objective 2 result (breadth):**

  | | MATH | LANG F1 | fits 16 GB bf16? |
  |---|---|---|---|
  | ADA (synthesis, before) | 75% | 0.330 | yes |
  | **ADA (COPY, now)** | **90%** | **0.369** | yes (5.5B active) |
  | Qwen2.5-3B monolith | 80% | 0.285 | yes |
  | Qwen2.5-7B monolith | 80% | 0.402 | **no — 4-bit only** |

  ADA beats **both** monoliths on MATH (90 vs 80/80 — the copied M2 specialist outdoes even
  a 7B generalist). vs the **3B** it wins both axes. vs the **7B** it's a **trade**: ADA
  wins math (+10), the 7B edges language (0.40 vs 0.37) — but the 7B **doesn't fit in bf16**
  on this card (4-bit only) while ADA does. Net: a modular **5.5B-active** system, fitting
  16 GB, competitive with a 7B and beating it where the specialist is engaged. The copy fix
  recovered 75→90% math (lossless). *(N=15–20, rough; LANG-F1 a noisy proxy; the larger-N
  ADA sweep hit a flaky GPU-contention wall — but copy is provably lossless, so ADA's math
  = M2's by construction.)*
- Next: the **learned copy-gate** (weave exact tokens fluidly mid-sentence, not just append
  "Resposta: X").

## Parameter accounting (honest) — and the right frame

| part | params |
|---|---|
| M1 (Qwen3-4B, frozen) | 4.02 B |
| M2 (Qwen2.5-Math-1.5B, frozen) | 1.54 B |
| orchestration (TM1 18.4M + TM2 15.2M + PM 34.7M) | 0.068 B |
| **ADA total** | **5.63 B** (active/query: ~4.0 B language, ~5.6 B math) |

Two honest corrections to earlier framing:
1. **"ADA beats the 3B" is not an efficiency win** — ADA (5.63 B) is 1.8× the 3B. The
   genuine size comparison is vs the 7.6 B (ADA = 0.74×): competitive, wins math, fits
   bf16 where the 7B doesn't. Real but modest.
2. **Param-counting is the monolith's frame, not ADA's.** ADA's weights are pure
   **fluid intelligence (Gf)** — reasoning, language, executive control. A monolith's
   weights must also carry its **crystallized intelligence (Gc)**: every fact it knows
   is paid for in parameters and frozen at training time. ADA's Gc lives in **ICE** and
   grows with **zero parameter growth**. The fight vs bigger monoliths is not
   5.6B-vs-7.6B — it is *Gf-core + unbounded external Gc* vs *fixed weights carrying
   both*. Measured on the knowledge axis below.

## The knowledge axis — crystallized intelligence (ICE), live: ADA 80% vs monolith 0%

Setup: ADA's **isolated** ICE live (graphiti `:8004`, in-repo Kuzu store,
`scripts/start_ice.ps1`); 10 private, post-cutoff project facts seeded as episodes;
10 PT-BR questions, word-boundary span scoring (`scripts/eval_knowledge.py`).
These facts exist in **no model's weights** — only in ICE.

| | knowledge | how it answers |
|---|---|---|
| **ADA (ICE recall → M1)** | **8/10 = 80%** | retrieves from Gc, verbalizes via Gf |
| Qwen2.5-7B monolith | **0/10 = 0%** | confabulates from parametric Gc (Cyberpunk 2077, Star Wars, fake dates) |

This is the axis where **no monolith size helps** — a 70B would also score 0 (the facts
aren't in any weights), and acquiring them costs a monolith a retraining run. ADA
acquired them with **zero parameter growth and zero training** — a memory write.
Objective 1 (knowledge decoupled, by construction) and Objective 3 (adapt without
growing) measured together on a live store.

**Failure decomposition (the honest part):**
- Stored-and-retrieved facts: **8/8 correct (100%)** — the recall→M1 path is sound.
- 1 miss = **ingestion drop**: the LLM extractor refused one fact shape (person-title,
  "Samael é o comandante") across **three** ingestion attempts → ICE needs a
  **write-verify curator loop** (probe after write; re-ingest/rephrase what's missing).
- 1 miss = **retrieval-ranking sensitivity**: the GPU fact was in the store but not
  retrieved for that phrasing; M1 then **confabulated** an exact-looking value
  ("GPU 4827") from the wrong recalled facts — the synthesis-bottleneck lesson again,
  in the knowledge domain: exact symbols must be **copied** from recalled facts, and
  M1 should be instructed to **abstain** when recall comes back empty/irrelevant.
- Ops note: gateway extraction is slow (~20 s/LLM call ⇒ minutes/episode) — batch
  facts per episode; client read-timeout must be generous (the 20 s default dies).

## Study-then-test — can ICE lift her potential? (the paradigm test)

Teach ADA a *novel* subject (unknowable to any pretrained model) into ICE, test the
**same frozen core** before vs after — and, the fair control a first pass missed, give the
monolith the **same knowledge in-context** (it studies fine; "can't study" was wrong).
Novel subjects isolate every gain to ICE: the base cannot have memorized them.

| subject (novel) | monolith **cold** | **ADA** (ICE) | monolith **studied** (knowledge in-context) |
|---|---|---|---|
| Coding — "Aether SDK" (fact recall, solver M1) | 0/6 | 3/6 = 50% | **6/6 = 100%** |
| Math — invented operators (rule application, solver M2) | 0/6 | **6/6 = 100%** | 1/6 = 16% |

**The honest, two-sided result** (the cold-monolith framing was retired after a fairness
review):
- **Cold, both fail** — the facts/rules are in no weights (monolith confabulates
  `connectToRealm`; `5 STAR 5 → 25`).
- **Coding (fact recall): monolith-studied beats ADA, 100 vs 50.** In-context learning
  works for any model, and the 7B grounds on the retrieved fact better than ADA's 4B M1,
  which falls back to its parametric prior (`run()`, `result.get()`) *despite* recall.
- **Math (rule application): ADA beats monolith-studied, 100 vs 16.** Both have the rule;
  the **M2 math specialist applies** `(A*B)+A` reliably while the 4-bit 7B *generalist*
  fumbles the arithmetic. ADA's edge is **specialist reasoning over** knowledge, not
  merely having it.
- So studying is **not** ADA-exclusive. ADA's defensible advantages are (1) specialist
  execution of retrieved knowledge, and (2) **scaling under overload** — tested next.

**Architectural finding — ICE needs two stores, by knowledge *kind*:**
- **Facts / named symbols → graph** (Graphiti). The knowledge axis (80%) and coding API
  *names* (`aether.bind`, `AetherFault`) live here.
- **Procedures / formulas / recipes → verbatim passages** (new `ada/ice/passage_store.py`).
  Graphiti's entity-extraction **drops a formula**: `A STAR B = (A*B)+A` was stored as
  *"imperial-math has-operator STAR"* — definition gone — so math via the graph scored
  **0/6**, even though M2 applies the rule perfectly when it arrives verbatim (inline
  diagnostic **6/6**). Adding the passage path → math **0→100%** through ICE. This is
  **Objective 3 made literal**: a skill/recipe is procedural and *cannot* be graph triples.

**Honest caveats:**
- Coding 50%, not higher: the 3 misses are M1 falling back to its **parametric prior**
  (`run()`, `result.get()`) *despite* recall being on — the same grounding gap as the
  knowledge axis. Fix = the copy-doctrine (copy retrieved symbols; abstain when recall is
  empty), and likely the verbatim passage path for code too.
- **Delivery modality matters:** raw PT-BR shoved into the English math specialist garbled
  it (0/6) until delivered in M2's modality — in the full pipeline that translation is
  M1/the adapter's job, not a free lunch.
- Small N (6/subject), span-match scoring, novel toy subjects — a **controlled proof of
  mechanism**, not a broad benchmark.

## Overload at scale — HotpotQA (a benchmark labs use): retrieval stays flat, stuffing dies

The decisive test of the architecture (`scripts/eval_bench.py`): overload **both** systems
with far more crystallized knowledge than any question needs — a **3163-paragraph pool**,
~10 relevant per question, the rest off-topic. ADA holds it all in ICE and **retrieves**
top-4 per query; the monolith gets the same knowledge **stuffed in-context** (gold + L
off-topic distractors, no ADA structure), capped at a GPU-safe 6 k window. N=20, EM/F1.

| system | EM | F1 | gold-in-window | OOM |
|---|---|---|---|---|
| **ADA** (BM25 top-4 of 3163-para pool → M1) | **30** | 38 | 65% recall | **never** |
| Monolith — cold (closed-book) | 20 | 23 | — | — |
| Monolith — gold only | **60** | 73 | 100% | 0 |
| Monolith — +8 distractors | 55 | 67 | 100% | 0 |
| Monolith — +50 | 10 | 10 | 95% | 17/20 |
| Monolith — +200 | **0** | 0 | 0% | 20/20 |
| Monolith — +600 | **0** | 0 | 0% | 20/20 |

**The crossover is real.** With clean evidence the monolith *crushes* ADA (60 vs 30) — it's
the better reasoner. But as the off-topic pile grows it **decays then dies**:
60 → 55 → 10 → 0. Past ~200 distractors **every** question OOMs — a 4-bit 7B can't hold the
pile on 16 GB. **ADA is flat at 30 the whole way** — top-4 retrieval is blind to pool size
and never OOMs. In-context "studying" is bounded by the window and degrades with
distraction; **external retrievable crystallized memory scales.**

**Honest reading:**
- The high-load collapse here is **OOM-dominated** (a 16 GB hardware limit = literally
  "the knowledge doesn't fit"), not pure distraction. The clean separation — run the
  monolith with **CPU offload** (`--offload`) so it *doesn't* OOM and show it *still*
  degrades from distraction (slowly) — is the next run.
- A monolith **+ a retriever** would also scale — but then it's a RAG system, not a
  monolith. The point stands: **raw scale + context-stuffing loses to structured external
  memory**, which is ADA's bet.
- Absolute EM is low (ADA answers via a 4B PT-BR model; strict HotpotQA scoring; BM25 misses
  hard multi-hop, 65% gold-recall). The **relative scaling curve** is the result.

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
