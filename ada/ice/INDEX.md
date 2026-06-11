# Folder Index: ada/ice

ICE — ADA's crystallized intelligence (Gc). Torch-free. The mind's memory:
calibrated beliefs (two layers) + autobiography + graph/daemon clients.

| File | Description |
|---|---|
| `memory_fabric.py` | `MemoryFabric` — the unified mind interface: `as_context` (hybrid recall, confidence hedges, abstain instruction), `learn` (teach → core), `observe` (self-actualizing → experience), `wipe_experience` (A/B), `health`. |
| `belief_store.py` | **Beliefs, not text** (MIND.md §A–D): confidence ∈ (0,1) by construction, source priors, dedup-corroboration, contradiction links (rivals coexist), whole-unit procedures, write-verify, hybrid lexical+embedding retrieval, core/experience layers. |
| `episodes.py` | The autobiography: append-only autonoetic episode log + the v1 distiller (assertions → experience beliefs; corrections → feedback). Wipe = archive, never delete. |
| `embedder.py` | Optional multilingual embedder (fastembed, 384-d, CPU) with on-disk cache; lexical-only fallback when absent. |
| `passage_store.py` | Legacy verbatim store (auto-migrated into beliefs); still used directly by `eval_study.py`. |
| `graphiti_client.py` | Graphiti daemon client (`/v1/search`, episodes, graph). Verified routes. |
| `letta_client.py` | Letta server client (`/v1/agents`, archival recall). Optional. |
| `delegator_gateway.py` | Delegator memory gateway (candidate-queue writes). Unused when compartmentalized. |
| `reranker.py` | Retrieve-then-rerank: `LocalReranker` (nemotron-rerank-vl-1b on CPU, private) preferred; gateway chat-scoring fallback; identity-order on failure. |
| `backup.py` | `MindBackup` — her memory is never lost: ⬇ mind zip, push to `memory/live/<host>/` in the private hub repo (git = versioned snapshots), debounced auto-push thread. |
