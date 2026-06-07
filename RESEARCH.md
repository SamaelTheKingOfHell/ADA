# ADA — Research Grounding

> Where ADA's two objectives sit in the field, honestly — the support *and* the
> strongest counter-argument. (Survey pass; not exhaustive.)

ADA's core idea — *intelligence as coordination, not scale* — is not fringe. It has a
name, an active literature, and a serious counter-thesis. Both matter.

## The paradigm has a name: **Compound AI Systems**

Berkeley (BAIR, Feb 2024) formally named the shift "from models to **systems**": tackle
tasks with *multiple interacting components* — model calls, retrievers, tools, symbolic
engines, smaller models — instead of one monolith. Their thesis, almost verbatim ADA's:
*"leading AI results can be achieved through clever engineering, not just scaling up
training,"* with the LLM as a **conductor of a heterogeneous ensemble**. Now mainstream:
~60% of enterprise LLM apps use RAG, ~30% multi-step chains.
- BAIR: <https://bair.berkeley.edu/blog/2024/02/18/compound-ai-systems/>
- Survey: <https://arxiv.org/abs/2506.04565>

**ADA *is* a compound AI system** — a specific one that explores a *learned latent
interface* (aligned shared tokens) instead of the usual *text* interface (tool-calling).

## Objective 1 — Decouple cognition from knowledge & logic  *(well-supported)*

- **Modular Deep Learning** (Pfeiffer et al.) gives the formal taxonomy ADA follows —
  computation / routing / aggregation / training — with **frozen backbones + small
  trained adapters/experts**. <https://arxiv.org/abs/2302.11529>
- Notably it states: experts that **share an identical vocabulary** have *directly
  comparable logits* — exactly the constraint that blocked our cross-family distillation
  (small Qwen 151936 vs 7B 152064). The field predicted our bug.
- **RAG** is the knowledge-decoupling half, already standard: retrieve, don't memorize.

This objective is the *consensus* direction. ADA's measured modularity (swap a
specialist, retrain only its adapter) is a concrete instance.

## Objective 2 — Coordination > brute-force size  *(active, contested bet)*

- **"Neurosymbolic AI as an antithesis to scaling laws"** (PNAS Nexus, 2025): smaller
  neuro-symbolic models *match or exceed much larger LLMs* on complex reasoning; one
  example **100× smaller** with superior reasoning.
  <https://academic.oup.com/pnasnexus/article/4/5/pgaf117/8134151>
- **"Small Language Models are the Future of Agentic AI"** (NVIDIA, Belcak et al., 2025):
  SLMs as the *default* agent engine, LLMs as selective fallback; Phi-2 (2.7B) ≈ 30B on
  reasoning/coding; cost down *orders of magnitude*. <https://arxiv.org/abs/2506.02153>

So the bet is live and respectable — but **not won**.

## The honest counter-argument: **The Bitter Lesson** (Sutton, 2019)

The strongest case *against* ADA's bet: general methods that scale with compute keep
beating hand-engineered, knowledge-structured ones. Twenty years of CV history backs it.
The blunt reading: don't engineer cleverness, just scale.

Two honest nuances that keep ADA's bet alive:
1. **Sutton himself (Sept 2025)** now says LLMs *aren't* following the bitter lesson —
   they "learn from training data, not from experience" — i.e. the current paradigm may
   itself be off-track.
2. But SLM/neurosymbolic wins **often rely on knowledge distilled *from* large models** —
   so they ride on scale rather than escaping it. **This is true of ADA**: M1 (Qwen3-4B)
   and M2 (Math-1.5B) are themselves products of large-scale pretraining. We *compose*
   scale; we don't yet *replace* it.

## Where this leaves ADA

- **Direction: validated.** Compound systems / modularity / SLM-orchestration are where
  the serious field is heading. Objective 1 is consensus; Objective 2 is a live bet.
- **ADA's distinctive, unproven angle:** a *learned latent* composition (aligned shared
  tokens + synthesis) rather than *text* composition (tool-calling). Our own result is
  honest about the cost: on single-specialist tasks, **text composition (a tool-agent)
  currently beats ADA's latent synthesis** (the K-bottleneck loss). ADA must show the
  latent interface earns its place — on composite tasks, with cheaper/cleaner modularity.
- **The paradigm question, precisely:** not "is coordination useful" (settled — yes) but
  "can a small *cognitive core* over a *learned* shared space match scale, better than
  simple text-tool composition?" That is ADA's actual, open contribution.
