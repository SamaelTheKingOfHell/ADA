"""ADA — ICE: the Imperial Memory Fabric client (Letta + Graphiti).

Knowledge is retrieved as **text + structure** and injected into M1's context.
ADA never translates a knowledge embedding into a shared token (the SMAI mistake).

- Reads (recall): direct to Graphiti ``/v1/search`` (verified routes) + Letta.
- Writes (remember): through the Delegator candidate queue (governance:
  workers are read-only; a curator promotes durable memories).
"""

from ada.ice.graphiti_client import GraphitiClient
from ada.ice.letta_client import LettaClient
from ada.ice.delegator_gateway import DelegatorGateway
from ada.ice.memory_fabric import MemoryFabric

__all__ = ["MemoryFabric", "GraphitiClient", "LettaClient", "DelegatorGateway"]
