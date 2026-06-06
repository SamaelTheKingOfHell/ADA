# Folder Index: ada/eval

Honest, end-to-end evaluation on decoded text (the metric of record). No proxies.

| File | Description |
|---|---|
| `harness.py` | `evaluate` over `{query, reference}` rows; `exact_match`, `token_f1`, optional judge hook. |
| `baselines.py` | `M1AloneBaseline` (real) and `ToolAgentBaseline` (Phase-3 scaffold). |
