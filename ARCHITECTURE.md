# ADA — Architecture

> **CONFIDENTIAL — Imperial Trade Secret.** This repository and its memory-fabric
> design are private imperial assets. No public remotes, no external publishing.
>
> Source of truth for ADA's design. If an implementation decision contradicts this
> document, the implementation is wrong. Update this file *before* changing the
> architecture, not after.

ADA is a modular cognitive system: a small set of **frozen specialist models**
coordinated by a **lightweight orchestrator** over a **shared, sequence-valued
representation**, deployed on **RTX hardware via a compiled runtime**, and backed
by the **Imperial Memory Fabric** for knowledge. It is the ground-up rebuild of
the SMAI prototype — same skeleton, fixed connections, efficient runtime.

---

## 1. The Kept Core (unchanged from the original idea)

Separate the kinds of cognition into specialist modules, keep them **frozen and
swappable**, and let a separate orchestrator combine them.

| Component | Role | Representation |
|---|---|---|
| **M1 — Language** | NL understanding & generation (PT-BR). Nuance, phrasing. | Dense / continuous |
| **M2 — Logic** | Formal/symbolic reasoning, math, validity. Precision. | Discrete / symbolic |
| **ICE — Knowledge** | External knowledge = the Imperial Memory Fabric (§7). | Retrieved text + graph facts |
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

---

## 4. End-to-End Flow

```
[Query PT-BR]
     │  M1(encode) → TM1 → shared tokens
     ▼
    PM ── routes: M1 / M2 / M1+M2 / +ICE ; decides IF/WHAT to recall (memory controller)
     │
     ├─ (logic)      PM → TM2 → M2 → TM2 → shared tokens
     ├─ (knowledge)  PM → ICE query → Imperial Memory Fabric (Letta + Graphiti)
     │                                  → retrieved TEXT + graph facts
     ▼
    PM — SYNTHESIS: assemble shared tokens (+ retrieved text) into an
                    ordered instruction sequence
     │  TM1(shared → M1 input embeddings as soft prompt)
     ▼
   M1 — generates final PT-BR response (retrieved ICE text injected into context)
     ▼
[Response PT-BR]
```

The orchestrator decides **what goes where**; M1 produces the **ordered tokens**
during generation. The conductor doesn't play the violin.

---

## 5. The Shared Representation

- A **sequence of K shared tokens** (K small, e.g. 8–64), each a vector in one
  common space. Not a single pooled vector.
- Produced by adapters from specialist hidden states; consumed by the orchestrator
  and re-projected to a specialist's input space for generation.
- Trained so **meaning aligns across modalities** — the property that makes the
  space a real lingua franca and specialists swappable.
- Carries routing metadata (`source`, `type`, `confidence`) alongside content. The
  PM may read content for **synthesis** (it must, to combine) but routes mostly on
  metadata.

---

## 6. The Orchestrator (PM)

Three learned competences, cleanly separated:

- **Routing** — classify query → `M1` / `M2` / `M1+M2` / `ICE` / `NONE`.
- **Synthesis** — combine sequence-valued specialist outputs + retrieved knowledge
  into an ordered instruction sequence conditioning M1's generation. *Assembly, not
  averaging.* The keystone.
- **Memory control** — decide *whether* to recall, *what* to query, and *how* to
  fold results in. Per **MemFactory / Memory-R1 (arxiv 2603.29493)**, train this
  controller with **GRPO (RL)** against decoded-answer reward — not SMAI's
  supervised cosine.

The PM never generates PT-BR text or performs logic itself.

---

## 7. ICE = Imperial Memory Fabric  ⚠ PRIVATE / TRADE SECRET

ICE is **not** bespoke and **not** the retired `palace-memory-rag` (TF-IDF, destroyed)
or Cognee (removed from the palace). ICE = the Empire's deployed **Letta + Graphiti
Hive RAG**, plus a private **custom combination** layer over them.

| System | Port / API | Role |
|---|---|---|
| **Letta** | `8283` · `/v1/agents` | Stateful operational recall; self-editing agent memory |
| **Graphiti** | `8000` · `/v1/search`, `/v1/sessions/{id}/episodes`, `/v1/sessions/{id}/graph` | Temporal knowledge graph; entities + relationships, time-aware. Needs Neo4j/FalkorDB + an LLM for entity extraction |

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

## 11. Open Decisions

- Revive **Cognee** as a third memory source, or stay Letta + Graphiti?
- Specialist sourcing: Minitron-distill a base, start from Nemotron-Nano, or reuse
  SMAI's trained M1/M2?
- Target **RTX generation** (decides FP8 vs INT4-AWQ).
- Shared-token count **K** and the exact alignment objective.
- Depth of the GRPO memory-controller training vs supervised warm-start.
- Authority/role model scope (§9).

---

*ADA — clean rebuild. Spec v0.2 — Letta+Graphiti memory fabric, Nemotron/RTX runtime.*
