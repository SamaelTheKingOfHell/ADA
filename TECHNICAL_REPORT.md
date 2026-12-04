# ADA: Modular Cognitive Architecture Decoupling Fluid Reasoning, Language, and Crystallized Memory

**Technical Design Report & Empirical Summary**
*Repository Version: `cc82e78` (July 2026 codebase; report compiled 2026-12-04)*

---

## Abstract

Contemporary large language models purchase broad competence through monolithic scale: world knowledge, formal arithmetic/logic, linguistic fluency, and task habits are all baked into a single set of frozen parameters. That coupling forces every token through billions of irrelevant weights, freezes knowledge at the pretraining cutoff, invites hallucination when parametric recall fails, and hits severe memory and attention limits when knowledge is stuffed into the prompt window.

**ADA** explores the opposite architectural thesis: **intelligence as coordination, not scale**. Inspired by Raymond Cattell's distinction between **fluid intelligence ($G_f$)** and **crystallized intelligence ($G_c$)**, ADA separates cognition into frozen, swappable small specialists—a language specialist ($M_1$, `4.02B` parameters) and a logic specialist ($M_2$, `1.54B` parameters)—coordinated by a lightweight executive orchestrator ($PM$, `34.7M` parameters) and cross-modal translation adapters ($TM_1$, `18.4M`; $TM_2$, `15.2M`) over a shared, sequence-valued token space, while externalizing all accumulated facts, procedures, skills, and autobiographical episodes into an unbounded memory and recipe substrate (**ICE**).

Across validation-scale experiments on a single 12 GB consumer GPU (RTX 3060), ADA establishes four key technical findings:
1. **Cross-modal modularity works:** Freezing $M_1$, $TM_1$, and $PM$ while swapping $M_2$ from `0.5B` to `Qwen2.5-Math-1.5B` required retraining only $TM_2$, re-aligning into the existing shared space with a `+0.53` cosine separation gap.
2. **Continuous soft-prompt bottlenecks lose exact symbols; copy-assembly preserves them:** Passing $M_2$'s math solution through a `K=16` shared-token soft-prompt bottleneck to $M_1$ dropped GSM8K accuracy from `92.0%` ($M_2$-alone) to `82.5%` (N=200) and `75%` under recipe routing. Widening the bottleneck $3\times$ (`K=16 → 48`) degraded accuracy to `76.0%`, disproving the capacity hypothesis and showing that $M_1$ *regenerating* exact symbols was the failure mode. Introducing an executive **copy-assembler** (`TokenAssembler`) recovered `90%` GSM8K accuracy (lossless transfer from $M_2$) alongside `0.369` language F1 (`N=15–20`).
3. **Manual teaching lifts a frozen core—and reveals a structural split inside crystallized memory:** Teaching novel, unmemorizable rules and APIs into ICE raised ADA from `0% → 100%` on invented mathematical operators ($M_2$ over verbatim procedures) and `0% → 50%` on a fictional Python SDK ($M_1$), while demonstrating that entity-relationship graphs strip mathematical formulas and must be paired with verbatim whole-unit procedure storage.
4. **Externalized crystallized memory resists context overload where prompt stuffing collapses:** On a 3,163-paragraph HotpotQA-distractor pool (`N=20`), ADA retrieving `top-4` paragraphs via sparse BM25 held flat at `30% EM / 38% F1` with `0/20` out-of-memory (OOM) failures, whereas stuffing a 4-bit 7B monolith's 6,000-token window decayed from `60% EM` (gold-only) and `55% EM` (`+8` distractors) to `10% EM` (`17/20` OOMs at `+50` distractors) and `0% EM` (`20/20` OOMs at `+200` and `+600` distractors).

This report presents the full design philosophy, mathematical and architectural mechanisms, experimental results (including negative findings), current implementation boundaries, and open work.

---

## 1. Motivation & Core Goals

### 1.1 The Monolithic Bottleneck

Standard large language models conflate four distinct cognitive responsibilities inside one monolithic weight tensor:
1. **Linguistic fluency and instruction following** (syntax, register, translation, discourse phrasing).
2. **Formal and symbolic reasoning** (multi-step arithmetic, algebraic manipulation, deductive validity).
3. **World and domain knowledge** (post-cutoff facts, private conventions, APIs, exact identifiers).
4. **Procedural habits and skills** (which steps to execute and in what order).

Coupling these into one weight matrix creates structural failure modes:
* **Uniform compute tax:** Generating conversational filler activates the same weights required for multi-step math.
* **Static knowledge and costly updates:** Acquiring new facts requires retraining or fine-tuning (risking catastrophic forgetting) or stuffing large contexts into attention KV caches.
* **Unconstrained hallucination:** When parametric knowledge is absent or stale, a generalist generates fluent, confident fabrications (exact-looking numbers, ports, or method names).
* **Hard hardware ceilings:** Models capable of holding broad knowledge, logic, and multilingual fluency exceed consumer VRAM budgets in native precision (`bf16`), and long-context stuffing triggers quadratic KV-cache blowups and attention dilution.

### 1.2 Three Primary Objectives

ADA was designed around three explicit objectives (see `OBJECTIVE.md`):

1. **Objective 1 — Decouple Cognition from Knowledge and Logic:**
   Separate language ($M_1$), formal logic ($M_2$), and knowledge/experience ($ICE$) into independent modules with clean interfaces. Any specialist or memory store should be upgradable, auditable, and swappable without retraining the remaining system.
2. **Objective 2 — Match Breadth per Compute Budget:**
   Rather than beating frontier monoliths on raw scale, target *capability per compute and VRAM*: compose compact specialists on a single 12 GB GPU (`5.63B` total parameters, `~4.0B–5.6B` active per query) while holding unbounded knowledge outside weights.
3. **Objective 3 — Adapt Without Parameter Growth:**
   Once the cognitive core ($M_1$, $M_2$, adapters, orchestrator) is frozen, new capabilities are added purely as **data**—declarative **Skill Recipes** (`ada/skills/`), **Reasoning Strategies** (`ada/executive/`), and **ICE memory writes**—with zero weight updates and zero forgetting.

### 1.3 Precedent Lessons & Literature Grounding

ADA was built as a clean-slate rebuild after diagnosing three design flaws in an earlier prototype (`SMAI`):
* **Unaligned latent spaces:** Training each specialist's adapter as an isolated autoencoder left $M_1$ and $M_2$ in incompatible coordinate frames. ADA enforces **cross-modal contrastive alignment** into a genuinely shared space.
* **Mean-pooled bottleneck collapse:** Compressing a sequence of hidden states into a single 512-d pooled vector destroyed token order and prevented structured assembly. ADA uses a **sequence of $K$ shared tokens** (`(B, K, D)`).
* **Proxy evaluation:** Judging competence by latent cosine similarity hid generation failures. Every ADA gate is judged exclusively on **decoded output text** from real specialists against real baselines (`M1AloneBaseline`, `ToolAgentBaseline`, and standalone monoliths).

Conceptually, ADA sits within **Compound AI Systems** (Zaharia et al., BAIR 2024), **Modular Deep Learning** (Pfeiffer et al., 2023), and **Small-Language-Model Agentic / Neurosymbolic Orchestration** (Belcak et al., 2025). At the same time, ADA's design docs explicitly acknowledge **Sutton's Bitter Lesson** as the strongest counter-thesis: ADA's own small specialists ($M_1$ `4B`, $M_2$ `1.5B`) leverage upstream pretraining scale, and single-domain text tool-calling remains a formidable baseline whenever latent synthesis adds friction.

---

## 2. Theoretical Framework: Fluid ($G_f$) vs. Crystallized ($G_c$) Intelligence

In Cattell–Horn cognitive theory, **Fluid Intelligence ($G_f$)** is the general, domain-independent ability to reason, parse structure, recognize patterns, and manipulate novel information in working memory; **Crystallized Intelligence ($G_c$)** is the accumulated store of facts, vocabulary, formulas, schemas, procedures, and life experience acquired over time. In humans, $G_f$ stabilizes early while $G_c$ expands continuously for decades.

Conventional monoliths fuse $G_f$ and $G_c$ into the same parameter budget. Every new fact competes for weight capacity and remains frozen after training. ADA enforces a strict architectural split between the two:

```text
+-----------------------------------------------------------------------------+
|  CRYSTALLIZED INTELLIGENCE (Gc) — ICE & Declarative Data (UNBOUNDED)        |
|                                                                             |
|  - Layer 2 (Experience): autobiographical EpisodeLog + self-distilled       |
|    beliefs + step corrections (wipeable / archivable for A/B testing)       |
|  - Layer 1 (Core): explicitly taught facts & whole-unit procedures          |
|  - Dual Storage: Graphiti (entity-relations) + Verbatim Store (formulas)    |
|  - Skills & Reasoning Strategies: declarative JSON plans (zero retraining)  |
+-----------------------------------------------------------------------------+
                                      ^  Text + structure + calibrated confidence
                                      v  (never opaque latent embeddings)
+-----------------------------------------------------------------------------+
|  FLUID INTELLIGENCE (Gf) — Frozen Cognitive Core (FIXED: ~5.63B params)     |
|                                                                             |
|  - M1 (Language, 4.02B): Qwen3-4B PT-BR LoRA SFT merged                     |
|  - M2 (Logic,    1.54B): Qwen2.5-Math-1.5B-Instruct (swappable)             |
|  - Adapters + PM (0.068B): TM1 (18.4M) + TM2 (15.2M) + PM (34.7M)           |
|  - Perceptual Front-End (on demand): M4 Ears (local faster-whisper int8)    |
+-----------------------------------------------------------------------------+
```

### 2.1 Fluid Intelligence ($G_f$): What Stays Frozen

| Component | Role | Default Model / Architecture | Parameters | Modality / Constraint |
|---|---|---|---|---|
| **$M_1$ — Language** | NL parsing, PT-BR phrasing, discourse fluency | `Qwen/Qwen3-4B` (LoRA SFT merged on PT-BR) | `4.02 B` | Continuous/linguistic; frozen during orchestration |
| **$M_2$ — Logic** | Arithmetic, symbolic derivation, formal steps | `Qwen/Qwen2.5-Math-1.5B-Instruct` | `1.54 B` | Language-agnostic logic; `requires_grad = False` |
| **$TM_1$ — Lang Adapter** | $M_1$ hidden seq $\leftrightarrow$ $K$ shared tokens | Q-Former cross-attn encoder + MLP decoder | `18.4 M` | Trained once for alignment + decode |
| **$TM_2$ — Logic Adapter** | $M_2$ hidden seq $\rightarrow$ $K$ shared tokens | Q-Former cross-attn encoder | `15.2 M` | Retrained alone when swapping $M_2$ |
| **$PM$ — Executive** | Routing, memory gate, sequence assembly | 2-layer Transformer encoder + query heads | `34.7 M` | Never computes math or text directly |
| **$M_4$ — Ears** | Offline speech-to-text + logprob confidence | `faster-whisper` (`small`, CPU `int8`) | `~460 MB` (`int8` CPU) | Emits text + calibrated prior; zero VRAM |

Total neural footprint of the core is **`5.63 B` parameters** (`4.02 B` active for pure language/memory queries; `~5.56 B` active when $M_2$ logic is engaged).

### 2.2 Crystallized Intelligence ($G_c$): Two-Layer Epistemic Memory & Data-Driven Skills

All $G_c$ lives outside model weights in `ada/ice/`, `ada/skills/recipes/`, and `ada/executive/strategies/`. Four design principles govern it:

#### 1. Two-Layer Autobiographical Mind (`BeliefStore` + `EpisodeLog`)
Implemented in `ada/ice/belief_store.py`, `ada/ice/episodes.py`, and `ada/ice/memory_fabric.py`:
* **Layer 1 (`core`):** Explicitly taught facts and procedures (`source="taught"`, prior `0.85`). Represents baseline identity ("baby ADA").
* **Layer 2 (`experience`):** Automatically distilled during live conversations without explicit teaching (`source="experienced"`, prior `0.60`, or `0.75` when answering a curiosity question ADA herself asked). Layer 2 can be archived cleanly (`wipe_experience()`) without deleting the append-only episode log, enabling controlled A/B comparison between `L1`-only and `L1 + L2` behavior.
* **Autonoetic Episodes (`ada_episodes.jsonl`):** Every interaction records `{ts, who, said, my_answer, my_recall, my_confidence, skill, feedback, distilled}`. Crucially, ADA's own answers are recorded as episodes *only* and never distilled into beliefs, preventing self-reinforcing echo loops.

#### 2. Structural Epistemic Humility (`confidence ∈ [0.02, 0.98]`)
Confidence is clamped strictly inside $(0, 1)$ by construction (`CMIN = 0.02`, `CMAX = 0.98`), so absolute certainty or zero certainty is structurally impossible:
* **Deduplication & Corroboration on Write:** Near-duplicates (lexical Jaccard $\ge 0.85$, or Jaccard $\ge 0.50$ with multilingual embedding cosine $\ge 0.95$) merge into the existing belief rather than appending clutter. Corroboration updates confidence toward `CMAX`:
  $$c_{\text{new}} = \text{clamp}\big(c + (0.98 - c) \cdot \eta\big), \quad \eta = \begin{cases} 0.30 & \text{if independent source/layer} \\ 0.15 & \text{otherwise} \end{cases}$$
* **Non-Destructive Contradiction Linking:** Copula statements (`X é/is Y`) sharing a subject head (`Jaccard ≥ 0.6`) with conflicting predicates link bidirectionally via `contradicts` edges, weakening both by $0.80\times$ while preserving both rivals in memory so recall can report uncertainty transparently. *(See Section 6.3 for an observed edge-case regression introduced in commit `cc82e78`.)*
* **Confidence-to-Language & Curiosity Loop:** Beliefs inject into context with discrete epistemic hedges (`alta` $\ge 0.80$, `média` $\ge 0.55$, `baixa` $< 0.55$). When hybrid recall returns empty, ICE injects an explicit abstention/curiosity directive prompting ADA to admit ignorance and ask to be taught; a non-question user reply immediately following that question triggers boosted-prior capture (`0.75`).
* **Perceptual Confidence Coupling ($M_4$ Ears):** Spoken lessons transcribed via local `faster-whisper` (`ada/senses/ears.py`) convert mean segment log-probability into confidence $c_{\text{asr}} = \text{clamp}(\exp(\bar{\ell}))$ and scale the resulting belief prior via $\text{clamp}(\text{prior} \cdot (0.55 + 0.45 \cdot c_{\text{asr}}))$, so mumbled audio produces weaker beliefs than typed lessons.

#### 3. Dual Storage Inside $G_c$: Entity Graph vs. Verbatim Procedures
A pivotal architectural discovery emerged during the study-then-test experiments (`RESULTS.md`, `ada/ice/passage_store.py`, `ada/ice/belief_store.py`):
* **Entity-relationship extraction (`Graphiti`)** excels at atomic factual triples (e.g., port numbers, entity roles, system names), but **destroys exact syntax and mathematical formulas**. For example, the formula `A STAR B = (A * B) + A` was extracted by an LLM graph parser into the structural triple *"imperial-math has-operator STAR"*—discarding the actual definition.
* **Solution:** Procedural units—anything containing arithmetic/code operators (`=`, `+`, `-`, `*`, `/`, `->`, `=>`, `def`, step markers)—are stored as **whole-unit verbatim passages** (`kind="procedure"`, never sentence-split) in `BeliefStore` / `PassageStore`, alongside write-verification (immediately probing recall after write).

#### 4. Hybrid Precision + Recall Retrieval (`BeliefStore.search` + Reranking)
To combine exact symbol fidelity (needed for copying) with cross-lingual paraphrase recall (PT-BR queries matching English knowledge or vice versa), retrieval runs two parallel channels:
* **Lexical Channel:** Stopword-filtered token Jaccard overlap (precision channel for exact identifiers, numbers, formulas, and proper nouns).
* **Dense Semantic Channel:** 384-d multilingual embeddings (`paraphrase-multilingual-MiniLM-L12-v2` via local CPU ONNX `fastembed`, cached on disk). Empirical calibration in `cc82e78` measured unrelated PT-BR sentences scoring `0.19–0.45` and true matches `0.30–0.76`; accordingly, content-bearing queries enforce a semantic floor of `0.55` (delegating exact anchors to the lexical channel) while pure function-word queries keep `0.30`.
* **Fusion & Reranking:** Channels combine via confidence-weighted Reciprocal Rank Fusion:
  $$\text{score}(b) = (0.5 + c_b) \cdot \sum_{r \in \{\text{lex}, \text{emb}\}} \frac{1}{60 + \text{rank}_r(b)}$$
  In deliberative mode (`Deliberator`), recall over-fetches (`12` candidates per subquery vs `4`) and passes them through a local cross-encoder reranker (`models/reranker-vl-1b`, `nvidia/llama-nemotron-rerank-vl-1b-v2`, running on CPU by default to protect VRAM).

---

## 3. System Architecture & Evolution (`v0.1` → `v0.4`)

### 3.1 The Shared Sequence-Valued Interface (`SharedTokens`)

Unlike systems that project embeddings into a single vector, ADA defines the inter-module representation in `ada/representation.py` as `SharedTokens`:
* `content`: tensor of shape `(B, K, D)` with defaults `K = 16`, `D = 1024`.
* `source`: enum `{M1, M2, ICE, USER, AUTHORITY}`.
* `type`: enum `{LANGUAGE_OUTPUT, LOGIC_CONCLUSION, KNOWLEDGE_CHUNK, ROUTING_DECISION, FINAL_INSTRUCTION, AUTHORITY_DIRECTIVE}`.
* `confidence` $\in [0, 1]$ and `authority_level` $\in [0, 10]$.

Importantly, `KnowledgeChunk` from ICE is intentionally **not** projected through a latent adapter into `SharedTokens`—it is injected as structured text into context, avoiding the semantic compression loss observed in latent RAG prototypes.

### 3.2 Cross-Modal Translation Adapters (`TM1`, `TM2`) & Alignment Collapse Fix

`TranslationAdapter` (`ada/adapters/translation_adapter.py`) uses a Q-Former-style cross-attention architecture:
1. **Encode `(B, T, H) → (B, K, D)`:** Linearly projects specialist hidden states $H$ into shared width $D=1024$ as keys/values; $K=16$ learned query vectors attend over the sequence (respecting `attention_mask`), followed by LayerNorm and a `D → 2D → D` GELU FFN.
2. **Decode `(B, K, D) → (B, K, H_in)` (used by $TM_1$):** A `D → 2D → H_in` GELU MLP maps shared instruction tokens back into $M_1$'s input embedding space as soft-prompt prefixes.

**Cross-Modal Alignment Objective (`ada/adapters/alignment.py`):**
Given identical text batches encoded through frozen $M_1$ and $M_2$, the adapters minimize symmetric InfoNCE ($\tau = 0.07$) over mean-pooled shared sequences $\bar{z} = \frac{1}{K}\sum_{k=1}^K z_k$:
$$\mathcal{L}_{\text{align}} = \frac{1}{2}\Big[\text{CE}\big(\tfrac{\hat{A}\hat{B}^\top}{\tau}, I\big) + \text{CE}\big(\tfrac{\hat{B}\hat{A}^\top}{\tau}, I\big)\Big], \quad \hat{A} = \text{norm}(\bar{z}_{M1}),\; \hat{B} = \text{norm}(\bar{z}_{M2})$$

**Critical Engineering Bug Caught During Alignment (`367c358`):**
The initial encoder computed `LayerNorm(q + attended)`. Because `q` is an input-independent learned parameter, gradient descent drove `attended → 0`, turning `encode()` into a constant vector `LayerNorm(q)` regardless of input text and collapsing InfoNCE to $\ln(N)$. Removing the `q` residual (`x = self.attn_norm(attended)`) forced all token output to flow strictly through attended input values, enabling convergence from `2.77 → 0.01`.

### 3.3 The Orchestrator (`PM`) & The Copy-Assembler Paradigm Shift (`v0.3` → `v0.4`)

In `ada/orchestrator/pm.py`, the Puppet Master (`PM`, `34.7M` params) consists of:
* A 2-layer Transformer encoder (`D=1024`, `n_heads=8`, `FFN=2048`) encoding query shared tokens `q_tokens`.
* `route_head`: 5-way classifier over `("M1", "M2", "M1+M2", "ICE", "NONE")`.
* `memory_gate`: binary sigmoid predictor estimating recall probability.
* `ice_query` & `synthesis`: two `_QueryAttention` blocks where $K$ learned queries cross-attend over concatenated sequences `cat([ctx, *specialist_tokens], dim=1)`.

#### Why Latent Soft-Prompt Conditioning Failed—and How `v0.4` Fixed It

In Phase 3 (`scripts/train_pm_synthesis.py`), ADA initially operated as a **soft-prompt conditioner**:

```text
Query → M1.encode → TM1.encode ──┐
                                 ├─► PM.synthesize(K tokens) → TM1.decode → [soft prompts | M1 prompt] → M1 regenerates answer
Solution → M2.encode → TM2.encode┘
```

Training backpropagated language-modeling cross-entropy through frozen $M_1$ using gradient checkpointing (`PM.synthesis` + `TM1.out_proj` trainable). While end-to-end integration lifted GSM8K from `45.0%` ($M_1$ alone) to `82.5%` (`N=200 @512-tok`), it still lost **`9.5` percentage points** relative to $M_2$ alone (`92.0%`), and under recipe routing dropped to `75%`.

Testing the hypothesis that $K=16$ was too narrow (`K=16 → K=48`) **reduced** accuracy from `82.5% → 76.0%`. The problem was not vector width, but the interface itself: asking a math-weak $M_1$ to *re-derive* exact numeric tokens from compressed continuous soft-prompts inevitably smears precision.

**The v0.4 Correction (`ada/orchestrator/assembler.py`):**
`ARCHITECTURE.md` (v0.4) redefined the PM from conditioner to **executive token-assembler**:
* `M1` supplies fluent language explanation;
* Exact symbols produced by `M2` (extracted via `\boxed{...}` or final numeric span in `_exact_span`) are **copied verbatim** rather than regenerated (`TokenAssembler.assemble_deterministic`), achieving **exact parity with $M_2$** (`85.0% == 85.0%` controlled check; `90%` integrated breadth check).
* `TokenAssembler.assemble_gated` and `CopyGate` (`Linear(H → H/2) → GELU → Linear(H/2 → 1)`) implement the per-token copy-vs-generate architecture for seamlessly interleaving copied source tokens mid-sentence (defined in code, training pending).

### 3.4 Routing Evolution: Supervised Head vs. Semantic Recipes (`Objective 3`)

Two routing mechanisms exist in the codebase, reflecting an important empirical pivot:
1. **Supervised `PM.route_head` (`scripts/train_pm_routing.py`):** Trained on `routing_train.jsonl` generated by `scripts/gen_routing.py`. Although it reached **`1.000` validation accuracy** on in-distribution templated Portuguese queries, evaluation revealed severe **out-of-distribution brittleness**—misrouting English GSM8K math questions to `NONE` or `ICE`.
2. **Semantic Recipe Selector (`ada/skills/registry.py`, `SkillRegistry`):** Replaced the fixed 5-way classifier in the active console and `ada-recipe` flow. Each skill is a JSON file (`ada/skills/recipes/*.json`) containing `name`, `trigger`, bilingual `examples`, an ordered `plan` ending in `"answer"` over primitive ops `{"solve", "recall", "answer"}`, and a response `style`.
   * Selection embeds the query with frozen $M_1$'s mean-pooled last hidden state (`make_m1_embedder`) and ranks recipes by cosine similarity against each recipe's examples.
   * **Near-Tie Safety Guard (`margin=0.02`, `db94d65`):** Early console testing revealed that `"Hello ada"` produced a flat scoreboard (`0.60 / 0.59 / 0.56`) and accidentally triggered `math_explained`, invoking $M_2$ and forcing a nonsensical numeric copy. Adding a `conversa` recipe (recall + answer, no solve), bilingual EN/PT examples in every recipe, and a spread guard (`(best - runner_up) < 0.02` when `"solve"` is in the top plan falls back to `conversa`) resolved `16/16` calibrated probe queries and `20/20` English GSM8K routing.
   * **Zero-Retraining Extensibility:** Calling `orch.add_skill(Recipe(...))` registers a new capability immediately at runtime with frozen weights.

### 3.5 Deliberative System-2 Executive & Mechanical Grounding Critic (`ada/executive/`)

To address confabulation under weak recall and enable inspectable reasoning (`MIND.md §F`), `ada/executive/` implements a steppable System-2 pipeline (`Deliberator`):

```text
1. decompose  -> M1 splits complex query into up to 3 sub-questions
2. recall     -> Hybrid belief search over query + subqueries (+ optional LocalReranker)
3. solve      -> M2 computes over recalled rules prepended (Gf over Gc)
4. draft      -> M1 writes a grounded answer draft from evidence
5. critique   -> Mechanical symbol-grounding check -> stricter retry -> forced abstain
6. assemble   -> Copy exact M2 span (if solved) or emit grounded draft + confidence
```

**Why a Mechanical Critic (`ada/executive/critic.py`)?**
During the knowledge-axis benchmark (`RESULTS.md`), when retrieval missed a target fact, $M_1$ hallucinated exact-looking artifacts (`"GPU 4827"`, `"result.get()"`). Rather than delegating verification to another LLM judge (which can itself hallucinate), `critic.review(draft, sources)` deterministically extracts exact symbols from the draft—numbers $\ge 2$ digits, dotted identifiers (`aether.bind`), `snake_case`, and `CamelCase`—and asserts every one exists in `query ∪ evidence ∪ m2_solution`. Any ungrounded symbol triggers one stricter re-draft (`STRICTER` instruction); persistent failure forces deterministic abstention (`"Não sei ao certo..."`).

In the console (`dashboard/brain.py`, `dashboard/server.py`), **Manual Thinking Mode** exposes `/api/think/start`, `/api/think/step`, and `/api/think/edit`, allowing a human operator to pause and edit recalled evidence or intermediate drafts; human corrections automatically write autonoetic feedback episodes.

### 3.6 Bounded Hardware Placement & Deployment Targets

Local hardware used for training and evaluation is a single **NVIDIA RTX 3060 (12 GB)**. To keep $M_1$, $M_2$, adapters, and desktop workloads safely co-resident (`7c7deed`):
* `ada/specialists/placement.py` (`GpuPlacementBudget`) inspects live system-wide VRAM via `pynvml` (`device_memory_info`), caps process VRAM under a default `14.0 GiB` device-wide ceiling with `1.5 GiB` runtime reserve and `6.0 GiB` minimum system RAM reserve, and loads specialists in `bitsandbytes` `INT8` (`llm_int8_enable_fp32_cpu_offload=True`) with `device_map="auto"` bounded CPU spillover if external desktop processes consume headroom.
* `ada/zerogpu.py` and `space/app.py` provide an optional cloud wrapper that keeps weights on CPU between calls and leases a ZeroGPU container per `/api/chat`, `/api/think/*`, or `/api/hear` call.
* **Phase 4 (Design Target, Unbuilt):** Export distilled specialists to NVIDIA **ModelOpt NVFP4** + **TensorRT-LLM** engines orchestrated by a thin C++/Rust host with CUDA-fused PM + adapters.

---

## 4. Empirical Evaluation & Benchmarks

All empirical measurements below were run on a **single RTX 3060 (12 GB)** using greedy decoding (deterministic argmax, non-sampling) on real model checkpoints and real stores (`RESULTS.md`). Negative experiments, small-N caveats, and fairness corrections are preserved verbatim alongside positive results.

### 4.1 Component & Modularity Verification

| Test / Stage | Setup | Measured Result |
|---|---|---|
| **Cross-modal alignment** (`scripts/train_adapters.py`) | $TM_1 \leftrightarrow TM_2$ InfoNCE ($\tau=0.07$), frozen specialists | `align_loss` `2.77 → 0.01`; same-text vs. different-text cosine `0.75` vs. `0.16` (**`+0.60` gap**) |
| **Modularity swap test** (`f867409`) | Swapped $M_2$ from `0.5B` (`hidden=896`) to `Qwen2.5-Math-1.5B` (`hidden=1536`); froze $M_1$, $TM_1$, $PM$; retrained **only $TM_2$** | Aligned into frozen shared space (**`+0.53` gap**); $M_2$ GSM8K `87.5%` vs $M_1$ `55%` |
| **Supervised PM routing** (`scripts/train_pm_routing.py`) | Templated PT-BR dataset (`routing_train.jsonl` / `routing_val.jsonl`) | `val_route_acc = 1.000` in-distribution (later found brittle on OOD English queries) |
| **Semantic recipe selector** (`SkillRegistry` + near-tie guard) | 16-query bilingual probe via `/api/route` + 20 English GSM8K queries | `16/16` calibrated probes routed sensibly; `20/20` English math → `math_explained` |
| **Runtime skill addition** (`scripts/demo_recipes.py`) | Added `code` recipe at runtime with frozen weights | Frozen core generated valid factorial Python without retraining (semantic score `language` `0.926` still overlapped `code`, showing recipe example sensitivity) |

### 4.2 Logic + Language Integration, Bottleneck Ablation & Breadth (`eval_gsm8k.py`, `eval_breadth.py`)

**GSM8K Integration (soft-prompt synthesis path, before copy-assembler):**

| System | N=40 (`@320-tok`) | N=200 (`@512-tok`) | Bottleneck Width `K=48` (N=200) |
|---|---|---|---|
| **$M_1$-alone** (`Qwen3-4B` PT-BR) | `50.0%` | `45.0%` | `48.0%` |
| **$M_2$-alone** (`Qwen2.5-Math-1.5B`) | `65.0%` | **`92.0%`** | `92.0%` |
| **ADA ($M_1 + M_2$, soft-prompt synthesis)** | `72.5%` | `82.5%` (`+37.5%` vs $M_1$, `-9.5%` vs $M_2$) | **`76.0%`** (**Negative:** $-6.5\%$ vs $K=16$) |

**Objective 2 Breadth Comparison (`eval_breadth.py`, N=15–20 quick pass, greedy):**

| System | Active Params | Fits 12 GB `bf16`? | GSM8K Math | Canarim PT-BR F1 |
|---|---|---|---|---|
| **ADA (`ada-recipe`, soft-prompt synthesis)** | `~4.0–5.5B` | Yes | `75%` | `0.330` |
| **ADA (`ada-recipe` + Copy-Assembler `v0.4`)** | `~4.0–5.6B` | Yes | **`90%`** *(lossless: `85.0% == 85.0%` parity check vs $M_2$)* | **`0.369`** |
| **`Qwen2.5-3B` Monolith** | `3.1B` | Yes | `80%` | `0.285` |
| **`Qwen2.5-7B` Monolith** | `7.6B` | **No** (requires 4-bit) | `80%` | `0.402` |

*Honest parameter-accounting notes recorded in `RESULTS.md`:*
1. ADA (`5.63B` total) is $1.8\times$ the size of a `3B` monolith and $0.74\times$ the size of a `7.6B` monolith; against the 7B it wins math (`+10` pts via $M_2$ copy) while fitting inside 12 GB VRAM in `bf16` (where `7B` `bf16` cannot fit) and trailing slightly on open-ended language token-F1 (`0.369` vs `0.402`).
2. `eval_composite.py` (testing joint accuracy: *exact math AND fluent PT-BR explanation* where $M_1$ fails math and $M_2$ answers in English) exists in `scripts/` but does not yet have a recorded run in `RESULTS.md`.

### 4.3 Crystallized Intelligence vs. Parametric Weights (`eval_knowledge.py`)

To test whether externalized $G_c$ eliminates retraining on unseen facts, 10 private post-cutoff project facts (orchestrator name, isolated port, database engine, GPU target, adapter parameter count, project lineage, etc.) were seeded into ADA's isolated ICE and evaluated via word-boundary regex span matching:

| System | Score | Behavior |
|---|---|---|
| **ADA (`ICE recall → M1`)** | **`8 / 10 (80%)`** | `8/8 (100%)` for facts present & retrieved; `0` parameter updates |
| **`Qwen2.5-7B` Monolith** | **`0 / 10 (0%)`** | Confabulated unrelated answers from parametric weights |

*Failure decomposition:* The 2 misses in ADA directly drove architectural hardening in `MIND.md`:
1. **1 ingestion drop:** Graphiti's LLM entity extractor silently dropped a person-title relation across three separate attempts → led to **write-verify** (`BeliefStore.add` immediately probe-recalls every written unit).
2. **1 retrieval-ranking miss:** A stored GPU specification ranked behind distractors for one phrasing, causing $M_1$ to invent an exact-looking number (`"GPU 4827"`) → led to the **retrieve-then-rerank** cross-encoder (`LocalReranker`) and the **mechanical grounding critic** (`critic.py`).

### 4.4 Manual Teaching — The Study-Then-Test Benchmark (`eval_study.py`)

To isolate learning purely to $G_c$ without pretraining leakage, ADA's **same frozen core** was tested before vs. after being manually taught two completely novel subjects into ICE, alongside a **cold** and a **studied** (material handed in-context as a fair RAG/ICL control) `Qwen2.5-7B` monolith:

1. **Coding — Fictional "Aether SDK"** (`aether.bind`, `Session.invoke`, `Result.unwrap`, `AetherFault`, `session.ward`; solver = $M_1$):
   * ADA before study: `0/6 (0%)`
   * **ADA after study (Graphiti):** **`3/6 (50%)`**
   * Monolith (`Qwen2.5-7B`) cold: `0/6 (0%)`
   * **Monolith (`Qwen2.5-7B`) studied (in-context):** **`6/6 (100%)`**
   * *Diagnosis:* Even with ICE recall active, $M_1$ (4B) fell back to parametric coding priors (`run()`, `result.get()`) on 3/6 questions, whereas the 7B monolith grounded reliably on in-context docs. **Conclusion:** Studying itself is not ADA-exclusive; smaller language models still require strict copy-grounding for exact API symbols.

2. **Math — Invented "Imperial Operators"** (`A STAR B = (A*B)+A`, `A RING B = (A+B)-2`; solver = $M_2$):
   * ADA before study: `0/6 (0%)`
   * ADA via Graphiti (graph extraction): `0/6 (0%)` *(formula stripped during entity extraction)*
   * **ADA via `PassageStore` (verbatim rule retrieval → $M_2$):** **`6/6 (100%)`**
   * Monolith (`Qwen2.5-7B`, 4-bit) cold: `0/6 (0%)`
   * **Monolith (`Qwen2.5-7B`, 4-bit) studied (in-context):** **`1/6 (16%)`**
   * *Diagnosis:* Even when handed the exact operator definitions in-context, the 4-bit 7B generalist repeatedly fumbled arithmetic rule application (`1/6`), whereas ADA coupled verbatim procedural $G_c$ retrieval with a dedicated $G_f$ logic specialist ($M_2$) to achieve `6/6 (100%)`.
   * *Modality delivery finding:* Feeding raw Portuguese prose directly into English-dominant $M_2$ initially produced `0/6` until rules were delivered in $M_2$'s symbolic/English modality—confirming that $M_1$/adapter translation sits on the critical path for cross-lingual procedural execution.

### 4.5 Context Overload Benchmark — HotpotQA-Distractor (`eval_bench.py`)

To test how manual/external crystallized storage scales when total knowledge vastly exceeds any single query's context budget, `scripts/eval_bench.py` constructs a **3,163-paragraph pool** from the public `hotpot_qa` (`distractor`, validation split, `N=20` scored multi-hop questions plus off-topic reservoir paragraphs). For each question, only `~2` paragraphs are gold supporting evidence; the remainder are off-topic distractors.

* **ADA path:** Holds the entire `3,163`-paragraph pool externally in ICE; a lightweight sparse `BM25` retriever selects `top-4` paragraphs per query (`65%` gold paragraph recall) and feeds them to $M_1$ (`m1-merged`).
* **Monolith path:** `Qwen2.5-7B-Instruct` (4-bit NF4) receives the question's gold paragraphs shuffled with $L \in \{0, 8, 50, 200, 600\}$ off-topic distractors, filled greedily up to a `6,000`-token window (`maxctx=6000`). A cold baseline ($L=-1$) is also included.

| System & Distractor Load | Exact Match / Span Hit | Token F1 | Gold in Window / Recall | CUDA OOMs (of 20) |
|---|---|---|---|---|
| **ADA (`BM25 top-4` of `3,163` pool → $M_1$)** | **`30%`** | **`38%`** | `65%` gold recall | **`0 / 20` (never)** |
| `Qwen2.5-7B` Monolith — cold (`L=-1`) | `20%` | `23%` | — | `0 / 20` |
| `Qwen2.5-7B` Monolith — gold only (`L=0`) | **`60%`** | **`73%`** | `100%` | `0 / 20` |
| `Qwen2.5-7B` Monolith — `+8` distractors | `55%` | `67%` | `100%` | `0 / 20` |
| `Qwen2.5-7B` Monolith — `+50` distractors | `10%` | `10%` | `95%` | **`17 / 20`** |
| `Qwen2.5-7B` Monolith — `+200` distractors | **`0%`** | **`0%`** | `0%` (overflow) | **`20 / 20`** |
| `Qwen2.5-7B` Monolith — `+600` distractors | **`0%`** | **`0%`** | `0%` (overflow) | **`20 / 20`** |

**Scientific Reading & Honest Caveats:**
1. **Clean-evidence superiority vs. overload crossover:** When evidence is pre-filtered (`L=0` or `+8`), the 7B monolith decisively beats ADA's 4B $M_1$ (`60%` vs `30%`). As total context load grows, the monolith decays (`60 → 55 → 10 → 0`) and crashes with OOMs past `+50` distractors, while ADA's selective external retrieval stays **invariant to pool size** (`30% EM / 38% F1`, `0` OOMs).
2. **OOM dominance vs. pure attention distraction:** On a 12 GB GPU, the `+50`/`+200`/`+600` collapse is dominated by VRAM exhaustion (`17/20`, `20/20` OOMs) and 6k window overflow. (`eval_bench.py` includes an `--offload` flag to push overflow onto host RAM/CPU and measure pure distraction decay separately; that ablation remains unrun.)
3. **RAG equivalence:** A monolith paired with an external retriever would likewise remain flat—confirming that **structured externalized crystallized memory + selective retrieval** beats raw context-stuffing at fixed hardware budgets, while `BM25`'s `65%` recall on multi-hop HotpotQA chains remains the primary accuracy ceiling for ADA's simple retriever.

### 4.6 Mind Subsystem Test Harnesses (`Phase M`)

* **Phase 1 Memory (`scripts/test_mind_memory.py`):** Verified `25/25` checks at implementation (`10662a8`) across source priors (`0.85` / `0.60`), dedup-corroboration, bidirectional conflict linking, whole-unit procedures, write-verify, hybrid paraphrase/cross-language recall, clamping inside `[0.02, 0.98]`, episode distillation, correction feedback, and curiosity loops. *(See Section 6.3 for the subsequent `cc82e78` regression.)*
* **Phase 2 Executive (`scripts/test_executive.py`):** Verified `24/24` checks (with deterministic `StubM1`/`StubM2` over real `MemoryFabric`) covering strategy selection (`fato`, `calculo`, `investigar`), grounding critic detection of fabricated numbers (`1337`) and identifiers (`result.get()`), stricter-retry recovery, forced abstention, copy-doctrine preservation, and mid-deliberation step edits.
* **Phase 3a Ears (`scripts/test_ears.py`):** Verified closed-loop speech synthesis (`System.Speech`) → local `faster-whisper` transcription → ASR-scaled belief prior ($\le 0.85$) + write-verify.

---

## 5. Architecture & Repository Map

```text
ada/
├── config.py               # ADAConfig dataclasses, VRAM/RAM ceilings, INT8/NVFP4 defaults
├── representation.py       # SharedTokens (B, K, D) + KnowledgeChunk + Route/Source enums
├── specialists/            # Frozen M1 (PT-BR), M2 (Logic), GpuPlacementBudget (14 GB cap)
├── adapters/               # TranslationAdapter (Q-Former encode + MLP decode) & InfoNCE loss
├── orchestrator/           # PM (encoder, route_head, memory_gate, synthesis) & TokenAssembler / CopyGate
├── ice/                    # BeliefStore (2-layer + hybrid search), EpisodeLog, PassageStore, Reranker, clients
├── executive/              # Deliberator (6-step loop), StrategyRegistry (JSON), mechanical critic
├── skills/                 # Recipe schema, semantic SkillRegistry (near-tie guard), RecipeExecutor
├── senses/                 # M4 Ears (offline faster-whisper CPU int8 ASR)
├── pipeline/               # ADAPipeline end-to-end runner + ZeroGPU context lease
├── eval/                   # Decoded-text harness (EM / F1) + M1AloneBaseline / ToolAgentBaseline
├── cli.py / serve.py       # CLI (health/run/eval) & local HTTP inference server
dashboard/                  # Standalone web console (chat, brain trace, teach, manual thinking) + remote bridge
space/                      # Gradio + FastAPI ZeroGPU cloud entrypoint
scripts/                    # SFT, KD, alignment, routing, GRPO, and benchmark scripts
tests/                      # Unit tests (config, data, ICE clients, representation, adapters, skills)
```

---

## 6. Current Implementation State, Gaps & Known Regressions

To present this research accurately, it is critical to separate **validated software/experiments** from **unfinished roadmap items** and **known bitrot**:

### 6.1 Unfinished Roadmap Items
* **Learned Copy-Gate Training (`assembler.py`):** `CopyGate` and `assemble_gated` are implemented structurally, but the per-token gate has not been trained or wired into `RecipeExecutor` (which currently appends copied spans deterministically via `assemble_deterministic`).
* **GRPO Memory & Routing Policy (`scripts/train_pm_grpo.py`):** The group-relative reinforcement trainer exists (reward = decoded `token_f1` minus `0.1` recall penalty) but has not been executed to tune `PM`'s routing, memory gate, or synthesis policy end-to-end.
* **Composite Task Validation (`scripts/eval_composite.py`):** The decisive head-to-head test requiring *both* correct math ($M_2$) and fluent Portuguese reasoning ($M_1$) in a single output is coded but unexecuted in `RESULTS.md`.
* **Phase 1/4 Compilation:** `distill_m2.py` (logit KD from Nemotron Nano 2) was bypassed in favor of `Qwen2.5-Math-1.5B-Instruct`; ModelOpt `NVFP4` quantization, `TensorRT-LLM` engine export, and the C++/Rust compiled host remain unimplemented.
* **Phase M3b & M4 (`MIND.md`):** Vision specialist (**Eyes**, frozen VLM) and offline consolidation/forgetting (**Sleep**: L2→L1 promotion, memory archival decay, async Graphiti curator loop, and GRPO step-tuning) remain design-only.
* **Coding Symbol Copy-Grounding:** Closing the `3/6` parametric-prior misses on Aether SDK requires extending exact-symbol copy constraints from arithmetic answers to retrieved API identifiers.

### 6.2 Operational Environment Drift (Checked 2026-12-04)
* **Local Graphiti Launcher Incompatibility (`scripts/start_ice.ps1`):** `start_ice.ps1` invokes the host workspace's `Delegator/ai-memory-venv/graphiti_server.py` passing `GRAPHITI_KUZU_DB` (embedded Kuzu), which fails on startup because that shared server was refactored to require `neo4j` and `GRAPHITI_API_TOKEN_FILE` (`RuntimeError` logged `2026-08-21`). Offline `BeliefStore` / `PassageStore` continue operating independently.
* **Missing Local CUDA Python Runtime:** The local Python `3.14` environment referenced during July 2026 runs is absent on the current host profile, leaving GPU inference/training scripts unable to execute until recreated from `requirements.txt`.

### 6.3 Known Code Regression (`cc82e78`)
* **Disjoint Contradiction Detection Bug (`ada/ice/belief_store.py` lines 213–215):** Commit `cc82e78` changed copula contradiction matching from `tail_sim < 0.3` to `0.0 < tail_sim < 0.8` to avoid falsely linking compatible attributes (e.g., `"fica em São Paulo"` vs. `"é a cidade dos ratos"`). However, requiring strictly positive Jaccard overlap (`> 0.0`) causes minimal single-token contradictions with zero shared tail tokens—such as `"A capital do Império é Aurora."` vs. `"A capital do Império é Nova."`—to go undetected (`tail_sim = 0.0`). As verified on `2026-12-04`, running `scripts/test_mind_memory.py` currently fails on check 5 (`FAILED: conflict detected`), whereas `pytest` passes `8/8` non-torch unit tests (`3` torch-dependent tests skipped without PyTorch).

---

## 7. Summary Conclusion

ADA demonstrates a viable blueprint for **modular, non-monolithic AI** on constrained hardware: keeping a small, frozen **fluid core ($G_f$)** of specialized language and logic models while shifting world facts, formulas, autobiographical experience, and task skills into an external, calibrated, inspectable **crystallized substrate ($G_c$)**. Its most transferable engineering insights are concrete and falsifiable:
1. **Contrastive sequence alignment** enables true plug-and-play specialist replacement without retraining the orchestrator or peer specialists.
2. **Latent soft-prompt bottlenecks lose exact symbols**; executive coordination must **copy** exact symbolic outputs rather than asking a language model to regenerate them.
3. **Externalized $G_c$ must distinguish graph facts from verbatim procedures**, and pairing selective retrieval with specialized reasoning scales cleanly under severe distractor overload where prompt stuffing fails.

---

## 8. License

Distributed under the [**ADA Revenue-Share License v1.0**](LICENSE): royalty-free for personal, academic, and non-commercial research use; commercial deployments and derivatives are permitted royalty-free up to `$1,000 USD` in cumulative gross revenue, and subject to a **1% gross revenue share** above `$1,000 USD`. Third-party upstream models and libraries remain under their respective licenses.
