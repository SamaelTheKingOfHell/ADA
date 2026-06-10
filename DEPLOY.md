# ADA — Deployment & Delegator Hookup

> **CONFIDENTIAL — Imperial Trade Secret.**

## 1. Memory compartmentalization (NON-NEGOTIABLE)

ADA must **never** read or write the Empire's shared hive mind. It uses the same
memory *software* (Letta + Graphiti, embedded **Kuzu** graph store — not Neo4j) but
**its own isolated instance and database file**.

| | Empire (shared) | **ADA (isolated)** |
|---|---|---|
| Graphiti (ICE recall path) | `:8000` → `ai-memory-venv/graphiti_kuzu.db` | **`:8004`** → **`<ADA>/memory/ada_graphiti_kuzu.db`** |
| Letta | `:8283` | **`:8285`** (optional; recall doesn't need it) |
| Letta OpenAI shim | `:8002` (Empire's — **never reuse this port**) | — |
| Delegator memory gateway | `:4827` | **not used** (`use_gateway: false`) |
| Session namespace | empire | **`ada-private`** |

Enforced by `ada.json` (`ice.use_gateway = false`, ADA-only ports). `ada/serve.py`
asserts `use_gateway == false` at startup and refuses to run otherwise.

**To run ADA's memory:** `powershell -ExecutionPolicy Bypass -File scripts/start_ice.ps1`
— launches a second `graphiti_server` on `:8004` from the shared venv, with
`GRAPHITI_KUZU_DB` **forced** to ADA's in-repo file (after the shared `.env` loads, so
it can't be redirected). Seed/inspect with `scripts/eval_knowledge.py --mode seed|check`.
Never point ADA at `:8283` / `:8000` / the Empire's Kuzu file.

## 2. Delegator hookup (for when ADA is ready to chat)

ADA exposes a chat service; the Delegator calls it as an external agent.

```bash
python -m ada.serve --config ada.json --weights models/pm-int --port 8600
```

Contract the Delegator uses:
```
GET  http://127.0.0.1:8600/health  -> {"ready": true, "quality": "preview"}
POST http://127.0.0.1:8600/chat    {"query": "..."}  -> {"answer", "route", "used_ice"}
```

Register `http://127.0.0.1:8600` in the Delegator as the ADA endpoint. ADA answers
in PT-BR via the full pipeline (route → specialists → synthesis → M1).

## 3. Status

**Preview, not production.** Current quality: language strong; math ~70% (the K=16
synthesis bottleneck loses ~10–25 pts of M2's accuracy — see RESULTS.md). Flip to
production after the adaptive-vector + GRPO improvements close that gap.
