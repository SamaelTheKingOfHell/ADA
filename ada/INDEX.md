# Folder Index: ada

The ADA Python package. Train/experiment here (Phase 0–3); Phase 4 compiles
specialists to TensorRT-LLM behind the same interfaces.

| File / Folder | Description |
|---|---|
| `__init__.py` | Package exports (torch-free: config + representation types). |
| `config.py` | Central configuration dataclasses, including the 14 GB device ceiling, runtime reserve, and inference quantization. |
| `representation.py` | `SharedTokens` (K-token sequence) + `KnowledgeChunk` + enums. |
| `cli.py` | CLI: `health`, `run`, `eval`. |
| `data/` | SMAI corpus → SFT pairs; Canarim → eval rows; SFT tokenization plumbing. |
| `specialists/` | Frozen M1 (language) and M2 (logic) wrappers. |
| `adapters/` | Sequence-valued, cross-modally aligned translation adapters. |
| `orchestrator/` | The PM: routing, memory control, synthesis-as-assembly. |
| `ice/` | Imperial Memory Fabric client (Letta + Graphiti + Delegator gateway). |
| `pipeline/` | End-to-end engine (query → … → decoded text). |
| `eval/` | Honest decoded-text evaluation + baselines. |
