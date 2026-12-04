---
title: ADA — Modular Cognitive Architecture
emoji: 🧠
colorFrom: purple
colorTo: indigo
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
short_description: "Modular Gf/Gc AI: separate language, logic, and memory"
python_version: "3.12"
startup_duration_timeout: 1h
license: other
---

# ADA — Modular Cognitive Architecture

Interactive demonstration of **ADA** (*Intelligence as coordination, not scale*): separating **Fluid Intelligence ($G_f$)**—frozen language ($M_1$) and logic ($M_2$) specialists—from **Crystallized Intelligence ($G_c$)**—external calibrated beliefs, verbatim procedures, autobiographical episodes, and declarative skill recipes (**ICE**).

## What You Can Test Here

1. **Ask & Brain Trace (`@spaces.GPU`):** Send queries and inspect semantic skill routing (`math_explained`, `factual`, `language`, `conversa`), external memory recall (`ICE`), $M_2$ logic execution, and lossless exact-span copy assembly (`TokenAssembler`).
2. **Teach Manually & Inspect ICE (CPU):** Teach ADA new facts, contradictory claims, or novel operators/procedures (e.g., `A STAR B = (A * B) + A`) at runtime with zero retraining, inspect calibrated confidences (`[0.02, 0.98]`), and toggle Layer-2 Experience A/B isolation.
3. **System-2 Deliberation & Grounding Critic (`@spaces.GPU`):** Run the 6-step `Deliberator` (`decompose -> recall -> solve -> draft -> critique -> assemble`) and see the deterministic symbol-grounding critic catch ungrounded numbers and identifiers.
4. **Context-Overload Simulator (CPU):** Experiment with `BM25` selective recall vs. full-context prompt stuffing across increasing off-topic distractor loads alongside recorded HotpotQA-distractor benchmarks.

## Configuration

* **Default public mode:** Loads `Qwen/Qwen3-4B` ($M_1$) and `Qwen/Qwen2.5-Math-1.5B-Instruct` ($M_2$) in `bfloat16` on ZeroGPU (`zero-a10g`) with zero private credentials required.
* **Optional custom weights (`ADA_HF_REPO`):** Set `ADA_HF_REPO=<namespace>/<model-repo>` (plus `HF_TOKEN` secret if private) to pull fine-tuned `models/m1-merged`, `models/adapters`, and `models/pm-int`.
* **Testing & Setup:** See [`TESTING.md`](TESTING.md) and `scripts/test_space.py` for complete `hf` CLI login, Space deployment, log inspection, local smoke testing, and live `gradio_client` verification.

## License

Released under the **ADA Revenue-Share License v1.0** (`LICENSE`): free for non-commercial/research use and up to `$1,000 USD` commercial gross revenue; `1%` gross revenue share above `$1,000 USD`. Upstream models remain under their own licenses.
