# Folder Index: ada/pipeline

End-to-end orchestration: query → route → specialists/ICE → synthesis → decoded text.

| File | Description |
|---|---|
| `engine.py` | `ADAPipeline`: injects components; `from_config` builds/loads them; `run`/`predict`. Meaningful output requires trained adapters/PM (Phases 1–3). |
