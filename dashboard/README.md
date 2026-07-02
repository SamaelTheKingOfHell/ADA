# ADA Console

> **CONFIDENTIAL — Imperial Trade Secret.** A standalone, local dashboard for ADA. Its
> own thing — it touches only ADA's **isolated** components, never the Empire's hive mind.

A place to **speak with her**, **watch her brain** as she answers, and **teach her like a
child** — telling her facts and rules in plain language (or by voice) that she remembers
instantly and can use right away.

## Run

```bash
# Starts private ICE and the CUDA-only console with bounded VRAM.
powershell -ExecutionPolicy Bypass -File scripts/start_runtime.ps1
#   open  http://127.0.0.1:8700
```

Teaching, memory browsing and health need **no GPU** and respond instantly. Palace can
explicitly wake the frozen core; status reports each load phase and final placement.
The local runtime uses INT8 to keep both specialists on GPU beneath a device-wide 14 GB
ceiling, with bounded RAM offload only when other applications consume the headroom.

## What you see

- **Speak with her** — chat. Enter to send, 🎙️ to talk (browser speech, PT-BR). A *speak*
  button reads her reply aloud.
- **Brain panel** — the live trace of the last answer:
  1. **Route** — every skill's semantic score (why she picked this one) + the plan ops.
  2. **Crystallized recall (ICE)** — the exact facts/rules she pulled from memory.
  3. **Logic (M2) → copy** — the math specialist's working and the *exact span she copied*
     (the lossless copy-assembler).
- **Crystallized memory** — everything she's been taught, searchable.
- **Teach (like a child)** — tell her something; it's written **verbatim** to ICE (the
  passage store — facts and procedures both), recallable on the very next question. This
  is the study-then-test mechanism, live.

## Compartmentalization (non-negotiable)

The server asserts `ice.use_gateway == false` and talks only to ADA's own ICE
(`:8004`, the in-repo passage store + Kuzu graph). It never reads or writes the Empire's
shared memory. See [../DEPLOY.md](../DEPLOY.md).

## Manual thinking mode (🧭)

Check **🧭 manual** next to Send. Her deliberation appears in the right panel as steps
(decompose → recall → solve → draft → critique → assemble) that *you* advance one at a
time. Recall and draft steps are editable — correct the evidence or the draft and the
rest of her thinking uses your correction; corrections are recorded in her autobiography.
The **critique** step is the mechanical symbol-grounding check: any exact symbol (number,
identifier) not present in her evidence forces a stricter re-draft, then an honest
"não sei" if it still can't be grounded.

## Notes

- Teaching writes to the **belief store** (instant, verbatim, write-verified). Promotion
  into the Graphiti graph (entity extraction) is a separate, slow curator step — off the
  live path on purpose (MIND.md Phase 4, "sleep").
