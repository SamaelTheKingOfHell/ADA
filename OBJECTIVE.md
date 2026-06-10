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

In psychology's terms (Cattell): ADA splits **fluid intelligence (Gf)** from
**crystallized intelligence (Gc)**. The frozen weights — M1, M2, PM — are pure Gf:
reasoning, language, executive control. **ICE is the Gc**: everything accumulated —
facts, experience, learned skills — living outside the weights and growing **without
adding a single parameter**. A monolith fuses both into weights, so every fact it
knows is paid for in parameters and frozen at training time. That is why counting
ADA's params against a monolith's is the wrong comparison: the monolith's weights
must carry Gf *and* Gc; ADA's carry only Gf, and its Gc is unbounded. Mirroring
human development: fluid ability plateaus, crystallized keeps growing for decades.

The goal is **not to replace large models** — it is to deliver **comparable capability
at a fraction of the inference cost.** A monolith that can do language *and* logic *and*
recall must be huge, and pays for all of it on every token. ADA activates only the small
part(s) a query needs and *retrieves* knowledge instead of storing it in parameters.

---

## The Primary Objectives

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

### Objective 3 — Adapt without growing: frozen core, skills as recipes + memory

Once routing and synthesis are strong, the **entire cognitive core freezes** — M1, M2,
the PM, the adapters. From then on ADA adapts the way **the Empire itself** does: not by
retraining a brain, but by adding **modular skill recipes + knowledge in memory** that
the frozen coordinator reads and follows.

- **Most new skills are compositions, not new models.** A skill = existing primitives
  (reasoning + language) coordinated over external knowledge by a recipe. *Coding*, for
  instance, is reasoning (M2) + language/symbol manipulation (M1) + retrievable
  syntax/API/example knowledge (ICE) + a recipe — the way a human codes with general
  reasoning and the docs open, not a dedicated "coding lobe."
- **The PM is trained *once* to be a general, recipe-following coordinator** — it routes
  by interface and executes skill specs pulled from memory. After that, a new skill is
  **pure data** (a recipe + knowledge): no retraining, no unfreezing.
- **Knowledge/experience adaptation is a memory write, never a weight update** — so no
  catastrophic forgetting, and the frozen core can be optimized/quantized once forever.

**Honest ceiling:** composition + memory has a fluency/procedural limit. Reasoning +
language + docs gets *surprisingly far*, but genuinely new low-level proficiency may
still want a cheap specialist + adapter. **Doctrine: recipe + memory first; add a frozen
specialist only when quality demands it.**

---

## What Success Looks Like

| Objective | The test |
|---|---|
| **1 — Decoupling** | Upgrade/replace any module (knowledge, logic, language) with **adapter-only** retraining; the rest untouched. Knowledge updates with no retraining at all. |
| **2 — Capability per compute** | Matches a large generalist's **breadth** (language + logic + **knowledge**) at a **fraction of per-query compute / VRAM / latency** — running on hardware a matching monolith can't fit. The knowledge axis is where ADA *fights back*: Gc recall beats parametric memory at any monolith size. |
| **3 — Adapt without growth** | Teach ADA a **new skill** (e.g. basic coding) with **only a recipe + knowledge in memory** — no PM retraining, no new model — and reach usable quality. |

---

## Non-Negotiables

- **Honest measurement.** Decoded outputs, real components, real baselines — never
  embedding-space proxies, simulated parts, or faked metrics. A claim is earned or it
  is not made. (This is what separated ADA from its predecessor.)
- **Composition, not monoliths.** Capability is added by composing frozen specialists
  + external resources, not by retraining ever-larger models.
- **Compartmentalization.** ADA's memory and state are fully isolated from the
  Empire's shared systems.
