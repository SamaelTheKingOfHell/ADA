# ADA — Architecture

> **CONFIDENTIAL — Imperial Trade Secret.** This repository and its memory-fabric
> design are private imperial assets. No public remotes, no external publishing.
>
> Source of truth for ADA's design. If an implementation decision contradicts this
> document, the implementation is wrong. Update this file *before* changing the
> architecture, not after.

ADA is an **advanced modular brain — not a router with models behind it.** A small set of
**frozen specialist models** (language, logic, knowledge) are brought together by an
**executive orchestrator (the PM)** — a *token-assembler* that releases the final answer by
**copying exact symbols** straight from the specialists and **weaving in language** from M1,
using their power **as one**. They share **one representation format** (the PM-token space).
Deployed on **RTX via a compiled runtime**; knowledge lives in the external **Imperial
Memory Fabric**. Ground-up rebuild of the SMAI prototype.

---

## 1. The Kept Core (unchanged from the original idea)

Separate the kinds of cognition into specialist modules, keep them **frozen and
swappable**, and let a separate orchestrator combine them.

| Component | Role | Representation |
|---|---|---|
| **M1 — Language** | NL understanding & generation (PT-BR). Nuance, phrasing. | Dense / continuous |
| **M2 — Logic** | Formal/symbolic reasoning, math, validity. Precision. | Discrete / symbolic |
| **ICE — Crystallized intelligence** | All *accumulated* knowledge/experience/skills — grows with zero parameter growth (§7). | Retrieved text + graph facts |
| **PM — Orchestrator** | Routes, sequences, assembles. Also the **memory controller**. | Shared tokens (§5) |
| **Adapters (TM1, TM2…)** | Map each specialist ↔ shared representation. Small, swappable. | — |

Adding a capability = add a specialist + its adapter; the orchestrator is
untouched. That modularity is the central, testable claim. The brain analogy is
kept as **intuition only**, never as proof.

---

## 2. What Was Broken in SMAI (and is fixed here)

1. **The shared space must actually be shared.** SMAI trained each adapter as an
   isolated autoencoder, so M1's and M2's spaces never met. ADA trains adapters
   with a **cross-modal alignment objective** (paired/contrastive, anchored to one
   reference space).
2. **Representations are sequence-valued, not one pooled vector.** SMAI mean-pooled
   to a single 512-d vector, destroying order, so "synthesis" could only average.
   ADA uses a **short sequence of K shared tokens** (Q-Former / soft-prompt style).
3. **Judged on decoded text, end to end.** SMAI scored cosine in embedding space
   with simulated specialists. ADA's only metric of record is **decoded output**,
   real specialists executing, against real baselines (§8).

---

## 3. Runtime & Model Strategy (Nemotron + RTX + C++ hybrid)

**Decision: hybrid.** Python to train/experiment → compiled engines for the
runtime. No hand-rolled inference engine; no training in C++.

- **Specialists via Nemotron techniques, not from-scratch pretraining (SMAI's
  mistake).**
  - **Minitron (structured prune + knowledge distillation)** from a strong base to
    produce small, capable, RTX-sized M1/M2 — far cheaper and stronger than
    from-scratch.
  - Consider **Nemotron-H / Nemotron-Nano** (hybrid Mamba-Transformer) for
    specialists: smaller KV-cache, faster inference, several co-resident on one GPU.
  - Nemotron is already in the Empire stack (EGM defaults to a Nemotron model via
    `palace-api-llms`) — reuse it as teacher/provider.
- **RTX runtime.** Export each specialist to **TensorRT-LLM** (or GGUF/llama.cpp),
  quantized — **FP8** on RTX 40/50-series, else **INT4-AWQ** — to fit VRAM and run
  M1, M2, and the PM concurrently. ChatRTX is NVIDIA's reference for this local
  pattern.
- **C++/Rust host.** A thin compiled host wires M1 ⇄ PM ⇄ M2 ⇄ ICE. The **PM and
  adapters are tiny and sit in the hot path** between specialist calls — the one
  place a custom compiled (CUDA-fused) module genuinely earns latency. Custom code
  where it's small and hot; borrowed engines where it's big and solved.
- Swappability survives: swap a compiled engine + its adapter; PM untouched.

### RTX 5070 Ti deployment profile (confirmed target)

- **HW:** Blackwell GB203, **16 GB GDDR7**, 896 GB/s, 5th-gen Tensor Cores with
  native **FP4**.
- **Quantization = NVFP4** (default deploy format) — native 4-bit halves VRAM vs
  FP8 and ~doubles tensor throughput. FP8 fallback per-specialist only if the eval
  regresses.
- **One toolchain for distill + quantize + compile:** NVIDIA **ModelOpt**
  (Minitron-style structured prune + logit KD → NVFP4 PTQ) → **TensorRT-LLM**
  engine. This is the "distill for faster results" pipeline.
- **Teacher:** **Nemotron Nano 2** (9B hybrid Mamba-Transformer, Minitron-distilled
  from 12B) — strong reasoning teacher for **M2**.
- **Specialist sizing (both co-resident in 16 GB):** distill to the **~4B class**,
  NVFP4 (~2–2.5 GB weights each) → M1+M2 ≈ ~5 GB weights, leaving ~9 GB for KV
  cache, adapters, activations, desktop. Bump **M1 to ≤8B** only if PT-BR generation
  quality demands it (asymmetric: heavier language, lighter logic).
- **PT-BR risk:** M1's base must be Portuguese-capable (Nemotron's PT-BR is weak) —
  distill/fine-tune M1 with the SMAI PT-BR corpus (365k examples). M2's logic is
  largely language-agnostic.
- **ICE off-GPU:** Letta/Graphiti entity-extraction LLM → Empire API
  (`palace-api-llms`/Nemotron); Graphiti graph DB (Neo4j/FalkorDB) is CPU/RAM. The
  16 GB stays dedicated to M1/M2/PM.
- **GRPO fits:** only the tiny **PM** is the trainable policy; frozen specialists run
  quantized for rollouts. Reward = decoded-answer correctness − unnecessary-recall
  penalty. Feasible on one 16 GB card.

---

## 4. End-to-End Flow — the PM *assembles* the output

```
[Query PT-BR]
     │  M1(encode/language) → TM1 ─┐
     │  M2(solve/logic)     → TM2 ─┼─► shared tokens   (ONE format)
     │  ICE(recall)                ─┘   (+ retrieved facts)
     ▼
 ┌──────────────────────────────────────────────────────────────┐
 │  PM — EXECUTIVE TOKEN-ASSEMBLER  (the prefrontal cortex)      │
 │  Releases the final answer token by token. For each position │
 │  it decides SOURCE and ORDER:                                │
 │    • exact symbols (numbers, code, precise facts) are COPIED  │
 │      straight from the specialist that produced them          │
 │    • fluent language is drawn from M1                         │
 │  It does NOT regenerate the answer — it conducts.            │
 └──────────────────────────────────────────────────────────────┘
     ▼
[Response PT-BR]   — assembled, not re-derived
```

The PM is **not a router that hands a hint to M1.** It is the executive that *produces*
the answer by conducting the specialists' token streams — **copying** the reasoner's exact
result and weaving in the language model's phrasing, in the right order. Their power, as one.

---

## 5. The Shared Representation

- A **sequence of K shared tokens** (K small, e.g. 8–64), each a vector in one
  common space. Not a single pooled vector.
- Produced by adapters from specialist hidden states; consumed by the orchestrator
  and re-projected to a specialist's input space for generation.
- Trained so **meaning aligns across modalities** — the property that makes the
  space a real lingua franca and specialists swappable.
- Carries metadata (`source`, `type`, `confidence`) alongside content. The PM reads the
  **content** to assemble — it copies exact tokens and orders the output; selection and
  ordering use the metadata.

---

## 6. The Orchestrator (PM) — executive token-assembler, NOT a router

> ADA is not a simple router with a couple of models behind it. It is an **advanced
> modular brain**, and the PM is its **executive function** — the prefrontal cortex that
> brings the specialists together and uses their power **as one**.

The PM does **not** compute language (M1's faculty) or logic (M2's faculty). Its job is to
**assemble the output**: release the final token sequence, deciding for each position both
the **source** and the **order**.

Its faculties:

- **Select & sequence.** Decide which specialists a query needs and in what order to
  engage them. (Routing is a *step* here, never the product.)
- **Copy-assemble — THE KEYSTONE.** Emit the answer token by token: **copy exact symbols**
  (numbers, code, precise facts) *directly* from the specialist that produced them, and
  **draw fluent language** from M1, interleaved in the correct order. Exact information is
  **placed, never re-derived** — that is what preserves it.
- **Memory control.** Decide whether/what to recall (ICE) and fold facts into the assembly.
  Trained with **GRPO** (MemFactory / Memory-R1) against decoded-answer reward.

The PM operates in the unified **PM-token format** (one format); what it *releases* is the
final ordered sequence, sourced from the specialists and decoded to text.

> **Why an assembler, not a conditioner (a correction of record).** The first build made
> the PM produce a soft-prompt *hint* and let **M1 regenerate** the whole answer. That
> loses exact symbols: M2 solved GSM8K at **92%**, but the regenerated pipeline scored
> **75%** — the number was smeared through a continuous bottleneck and a weak-at-math M1
> had to *guess* it. Widening the bottleneck (K=16→48) did not help; the medium, not the
> space, was the problem. A token-assembler with a **copy path** removes it: the exact
> result flows straight from the specialist into the output; M1 supplies only language. M1
> never needs to be a generalist, and the thesis stays intact. (See RESULTS.md.)

---

## 7. ICE = Crystallized Intelligence  ⚠ PRIVATE / TRADE SECRET

ICE is ADA's **crystallized intelligence** — Cattell's Gc, engineered. The frozen
weights (M1, M2, PM, adapters) are pure **fluid intelligence** (Gf): the general
ability to reason over and verbalize whatever is in front of them. Everything
*accumulated* — facts, experience, learned skills — lives in ICE and **grows without
adding a single parameter**. A monolith pays for both in weights and must retrain to
learn; ADA's weights buy only Gf, and Gc is a memory write. (The name is literal:
ice is crystallized water.)

Substrate: **not** bespoke, **not** the retired `palace-memory-rag` (TF-IDF, destroyed),
not Cognee. ICE = the Empire's **Letta + Graphiti** stack, plus a private **custom
combination** layer — but always **ADA's own isolated instances and store**:

| System | Empire (off-limits) | **ADA (isolated)** | Role |
|---|---|---|---|
| **Graphiti** | `:8000` | **`:8004`** → `memory/ada_graphiti_kuzu.db` (embedded Kuzu, in-repo) | Temporal knowledge graph; the recall path (`/v1/search`, `/v1/sessions/{id}/episodes`) |
| **Letta** | `:8283` | **`:8285`** (optional; not needed for recall) | Stateful operational recall; self-editing agent memory |
| *(8002)* | Empire's `letta_oai_shim` | **never reuse** | — |

Launch ADA's instance: `scripts/start_ice.ps1` (forces the private Kuzu path even if
the shared `.env` says otherwise).

- **Access:** ADA's ICE adapter is a **Python HTTP client** to the **Delegator
  memory gateway** (`PalaceMemoryFactory` / `SharedMemoryService`, port 4827) or
  directly to the two daemons. This is the clean TS↔Python seam — consistent with
  the §3 hybrid (runtime calls services over HTTP).
- **Pattern:** retrieve **text + graph facts → inject as text/structure** into M1's
  context. ADA does **not** translate knowledge embeddings into shared tokens (the
  SMAI mistake).
- **Governance (reused):** writes pass the **pre-shared candidate queue**; workers
  are read-only; a scheduled **curator** promotes durable memories into
  Letta/Graphiti and rejects spam.
- **The custom combination (trade secret):** a private imperial module that fuses
  Letta (operational/episodic) + Graphiti (temporal graph) into one memory fabric,
  research-informed by **MemFactory** (plug-and-play memory ops + GRPO-trained
  controller). This is the asset to protect; private repo only.
- **Cognee:** removed from the palace; revivable as a third source only if a
  concrete need appears.

---

## 8. Evaluation (the part SMAI never did)

Metric of record = **decoded PT-BR text**, real M1/M2/ICE executing — never a
cosine proxy.

- **Benchmark:** the Canarim subset (exact-match / F1 where applicable + LLM-judge).
- **Baselines ADA must beat:** (1) **M1 alone** as an instruction follower;
  (2) **a plain tool-calling agent** (small LLM calling M2 + ICE as tools). If ADA
  doesn't beat these, it isn't earning its complexity.
- **Modularity test (the thesis):** swap M2 for a different logic model, retrain
  **only** TM2, confirm the PM still passes untouched.
- **Memory-controller eval:** reward = answer correctness with/without recall;
  penalize unnecessary recalls (MemFactory-style).

---

## 9. Control & Authority

Operator/creator authority is a **hard gate in code, outside the learned model** —
a check the network cannot route around. A learned prior in the weights is not a
security guarantee. *(Role/scope model to confirm before implementing.)*

---

## 10. Build Order

```
1. Specialists via Nemotron (Minitron prune+distill; reuse SMAI M1/M2 only if sound)
2. Aligned, sequence-valued adapters (TM1, TM2 with cross-modal alignment)
3. ICE adapter → Imperial Memory Fabric (Delegator gateway / Letta+Graphiti REST)
4. PM — routing            (gate on real routing accuracy)
5. PM — synthesis + memory control (GRPO; gate on DECODED text vs baselines)
6. Compile to RTX runtime  (TensorRT-LLM/GGUF; C++/Rust host; fused PM+adapters)
7. Modularity test         (swap a specialist, retrain only its adapter)
```

Each gate validated on decoded output before the next stage.

---

## 11. Resolved & Open Decisions

**Resolved:**
- Memory fabric = **Letta + Graphiti** (Cognee stays removed).
- Runtime = **hybrid** (Python train → TensorRT-LLM on RTX; C++/Rust host).
- Target HW = **RTX 5070 Ti**, deploy in **NVFP4**.
- Specialists = **distilled** (Minitron / ModelOpt), teacher **Nemotron Nano 2**.
- Memory controller trained with **GRPO**.

**Active build — the keystone:**
- **PM token-assembler with a copy path** — replace the soft-prompt-conditioner generation
  path (which loses exact symbols: M2 92% → ADA 75%) with an executive that **copies** exact
  tokens from specialists and **sources language** from M1, releasing the ordered sequence.
  This is the core idea; everything else serves it. See §6.

**Open:**
- ~~M1's PT-BR base~~ → **resolved: Qwen3-4B** (best open PT-BR at 4B, Apache-2.0;
  PT-BR fine-tune on the SMAI corpus). Fallbacks: GAIA (Gemma-3-4B-PT), Tucano-2.
  M2 distills from Nemotron Nano 2.
- Specialist sizes: symmetric **~4B** (max speed) vs asymmetric **M1 ≤8B / M2 ~4B**
  (better PT-BR generation). Decide on the eval.
- Reuse SMAI's trained M1/M2 only if they benchmark competitively vs a fresh distill.
- Shared-token count **K** and the exact cross-modal alignment objective.
- GRPO memory-controller depth vs supervised warm-start.
- Authority/role model scope (§9).

---

*ADA — Spec v0.4 — the PM is an executive **token-assembler with a copy path** (not a
router); an advanced modular brain. Supersedes the soft-prompt-conditioner build.*
