# Objective: ADA

> **CONFIDENTIAL — Imperial Trade Secret.** Private asset. No public remotes.

## The Core Idea

Most AI capability today is bought with **brute-force scale**: pour the entire world —
language, facts, logic, skills — into one enormous set of weights. ADA bets the
opposite direction:

> **Intelligence as coordination, not bulk.**

Small models learn the *general skill of handling information* — basic cognition —
while the heavy, brittle content (formal logic, world knowledge) lives **outside**
them, in modular, swappable parts. We scale the **organization**, not the **size**.

The goal is **not to replace large models** — it is to deliver **comparable capability
at a fraction of the inference cost.** A monolith that can do language *and* logic *and*
recall must be huge, and pays for all of it on every token. ADA activates only the small
part(s) a query needs and *retrieves* knowledge instead of storing it in parameters.

---

## The Two Primary Objectives

### Objective 1 — Decouple cognition from knowledge & logic  *(the foundation)*

The cognitive/language core must not **contain** the world's facts or formal
reasoning. Those are externalized into independent modules:

- **Knowledge** lives in an external store (ICE) and is **retrieved** — not memorized.
- **Logic / formal reasoning** lives in a separate specialist (M2) and is **called** —
  not baked in.
- **Cognition** — understanding, routing, combining, presenting — is the small core
  (M1 + the orchestrator).

Every part must be independently **updatable, auditable, swappable, and
specializable** without retraining the others.

*Why it matters:* hallucination from stale weights, the cost of updates, and the
opacity of monoliths are all consequences of cramming knowledge + logic into one
frozen blob. Decoupling fixes them **by construction**.

*Status:* **demonstrated at validation scale** — a specialist was swapped (0.5B →
Math-1.5B) by retraining only its adapter, everything else frozen.

### Objective 2 — Match capability at a fraction of the inference cost  *(the real goal)*

Not "replace scale" — **undercut its inference cost.** The claim:

> A compound system of small specialists + external modules delivers the **breadth of a
> large generalist at far lower per-query compute** — by routing each query to only the
> small part(s) it needs, and retrieving knowledge instead of storing it in parameters.

The bar is **capability-per-compute**, not raw capability. A broad monolith activates
all of its (huge) parameters on every token; ADA aims to activate only what the query
needs, and to run on hardware the monolith can't fit.

*Status:* **open, and now measurable.** The saving is **system-level** (vs a broad
monolith), realized through routing — so the router must be sharp and the synthesis
cheap. Honest caveat: for a *single-domain* query, ADA's orchestration is *overhead*
versus the one right specialist; the win shows up across a *mix* of tasks a single small
model couldn't all handle. Measure: quality at a fixed compute / VRAM / latency budget
vs a monolith of matching breadth.

---

## What Success Looks Like

| Objective | The test |
|---|---|
| **1 — Decoupling** | Upgrade/replace any module (knowledge, logic, language) with **adapter-only** retraining; the rest untouched. Knowledge updates with no retraining at all. |
| **2 — Capability per compute** | Matches a large generalist's **breadth** (language + logic + knowledge) at a **fraction of per-query compute / VRAM / latency** — running on hardware a matching monolith can't fit. |

---

## Non-Negotiables

- **Honest measurement.** Decoded outputs, real components, real baselines — never
  embedding-space proxies, simulated parts, or faked metrics. A claim is earned or it
  is not made. (This is what separated ADA from its predecessor.)
- **Composition, not monoliths.** Capability is added by composing frozen specialists
  + external resources, not by retraining ever-larger models.
- **Compartmentalization.** ADA's memory and state are fully isolated from the
  Empire's shared systems.
