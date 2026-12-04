# Folder Index: tests

| File | Description | Deps |
|---|---|---|
| `test_config.py` | Config defaults + JSON round-trip. | stdlib |
| `test_representation.py` | `KnowledgeChunk`/enum behavior; `SharedTokens` validation. | torch (skipped if absent) |
| `test_ice_clients.py` | Graphiti search request shaping + response parsing (MockTransport). | httpx |
| `test_adapters.py` | `TranslationAdapter` + `PM` tensor-shape contracts; alignment loss. | torch (skipped if absent) |
| `test_skills.py` | Skill recipe validation and semantic `SkillRegistry` selection + runtime addition. | torch (skipped if absent) |
| `test_space.py` | Hugging Face Space frontmatter, `requirements.txt`, ZeroGPU import order, and CPU handlers. | gradio/spaces (CPU handler skipped if absent) |
