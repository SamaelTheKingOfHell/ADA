# Folder Index: tests

| File | Description | Deps |
|---|---|---|
| `test_config.py` | Config defaults + JSON round-trip. | stdlib |
| `test_representation.py` | `KnowledgeChunk`/enum behavior; `SharedTokens` validation. | torch (skipped if absent) |
| `test_ice_clients.py` | Graphiti search request shaping + response parsing (MockTransport). | httpx |
| `test_adapters.py` | `TranslationAdapter` + `PM` tensor-shape contracts; alignment loss. | torch (skipped if absent) |
