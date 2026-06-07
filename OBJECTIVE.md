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
The base models exist to learn *how information works and how to use it*, not to
memorize everything.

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

### Objective 2 — Capability from coordination, not brute-force size  *(the bet)*

The research thesis ADA exists to test:

> A small cognitive core, orchestrating external logic and knowledge, can **approach
> — and eventually match — the capability of far larger monolithic models.**

If coordinating small specialists + external resources can rival brute-force scale,
then the size race is not the only road to capability. This is an **open problem**,
not a solved one. ADA's job is to chase it honestly.

*Status:* **open.** First evidence: the coordinated system beat the language
generalist (+37.5% on GSM8K). It does **not** yet beat strong specialists or simple
tool-agents — the coordination is still lossy. That gap is the work.

---

## What Success Looks Like

| Objective | The test |
|---|---|
| **1 — Decoupling** | Upgrade/replace any module (knowledge, logic, language) with **adapter-only** retraining; the rest untouched. Knowledge updates with no retraining at all. |
| **2 — Coordination > scale** | The coordinated small-part system **matches or beats a much larger monolith** on real tasks, at a fraction of *active* parameters. |

---

## Non-Negotiables

- **Honest measurement.** Decoded outputs, real components, real baselines — never
  embedding-space proxies, simulated parts, or faked metrics. A claim is earned or it
  is not made. (This is what separated ADA from its predecessor.)
- **Composition, not monoliths.** Capability is added by composing frozen specialists
  + external resources, not by retraining ever-larger models.
- **Compartmentalization.** ADA's memory and state are fully isolated from the
  Empire's shared systems.
