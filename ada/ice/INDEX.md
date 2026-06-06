# Folder Index: ada/ice

ICE — the Imperial Memory Fabric client. Torch-free (httpx only). Reads go direct
to Graphiti; writes route through the Delegator candidate queue (governance).

| File | Description |
|---|---|
| `memory_fabric.py` | `MemoryFabric` facade: `recall`, `as_context`, `remember`, `health`. |
| `graphiti_client.py` | Graphiti daemon client (`/v1/search`, episodes, graph). Verified routes. |
| `letta_client.py` | Letta server client (`/v1/agents`, archival recall). |
| `delegator_gateway.py` | Delegator memory gateway (candidate-queue writes). Routes to confirm. |
