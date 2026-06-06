# Folder Index: ada/data

Data loaders over the reused SMAI PT-BR corpus + Canarim benchmark. Torch-free.

| File | Description |
|---|---|
| `corpus.py` | Load SMAI JSONL records; `to_sft_pairs` → `{prompt, response}` for M1 SFT. |
| `canarim.py` | Map Canarim benchmark → harness rows `{query, reference}`. |
