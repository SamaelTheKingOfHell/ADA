# ADA

> Modular cognitive architecture — a clean rebuild.

A small, frozen set of specialist models coordinated by a lightweight orchestrator
operating over a **shared, sequence-valued** representation. ADA is the ground-up
restart of the earlier SMAI prototype, redesigned around three principles that the
prototype missed:

1. **The shared space must actually be shared.** Adapters are aligned across
   modalities, not trained as independent autoencoders.
2. **Representations are sequence-valued, not single pooled vectors** — so the
   orchestrator can *assemble* specialist outputs into ordered, coherent
   responses rather than average them.
3. **Everything is judged on decoded output**, end to end, against a real
   baseline — not on cosine similarity inside an embedding space.

## Status

🌱 **Fresh start.** Repository initialized; architecture and components to be
built. Nothing here is carried over from SMAI except the lessons.

## Layout

_To be defined as the build proceeds._ Each folder will carry an `INDEX.md`.
