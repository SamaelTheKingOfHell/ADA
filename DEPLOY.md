# ADA — Deployment & Delegator Hookup

> **CONFIDENTIAL — Imperial Trade Secret.**

## 1. Memory compartmentalization (NON-NEGOTIABLE)

ADA must **never** read or write the Empire's shared hive mind. It uses the same
memory *software* (Letta + Graphiti) but **its own isolated instances and database**.

| | Empire (shared) | **ADA (isolated)** |
|---|---|---|
| Letta | `:8283` | **`:8285`** |
| Graphiti | `:8000` | **`:8002`** |
| Neo4j DB | default `:7687` / db `neo4j` | **separate DB `ada` (or instance `:7688`)** |
| Delegator memory gateway | `:4827` | **not used** (`use_gateway: false`) |
| Session namespace | empire | **`ada-private`** |

Enforced by `ada.json` (`ice.use_gateway = false`, ADA-only ports). `ada/serve.py`
asserts `use_gateway == false` at startup and refuses to run otherwise.

**To run ADA's memory** (separate from the Empire's daemons):
- Start a **second** Letta on `:8285` with its own storage dir.
- Start a **second** Graphiti on `:8002` pointing at a **separate Neo4j database**
  (`NEO4J_DATABASE=ada`) or a separate Neo4j instance on `:7688`.
- Never point ADA at `:8283` / `:8000` / `:7687-empire-db`.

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
