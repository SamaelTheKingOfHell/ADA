"""ADA — central configuration.

Plain dataclasses, no runtime dependencies. Defaults encode the resolved design
decisions (see ARCHITECTURE.md §11). Model-internal dims (hidden sizes) are left
``None`` and auto-detected from each model's own config at load time — never
hard-coded.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

#: Routing targets the PM classifies into.
ROUTE_LABELS: tuple[str, ...] = ("M1", "M2", "M1+M2", "ICE", "NONE")


@dataclass
class SpecialistConfig:
    """Frozen specialist models. Hidden dims auto-detected from the loaded model."""

    m1_model: str = "Qwen/Qwen3-4B"  # PT-BR language specialist base (resolved)
    m1_hidden: int | None = None
    m2_model: str = ""               # distilled-from-Nemotron-Nano-2 checkpoint
    m2_hidden: int | None = None
    max_seq_len: int = 2048


@dataclass
class SharedRepConfig:
    """The shared, sequence-valued representation (the SMAI mean-pool fix)."""

    shared_dim: int = 1024  # width of one shared token
    k_tokens: int = 16      # length of the shared token sequence (not a single vector)
    authority_max: int = 10


@dataclass
class PMConfig:
    """Orchestrator (router + synthesis + memory controller)."""

    hidden: int = 512
    num_routes: int = len(ROUTE_LABELS)
    dropout: float = 0.1


@dataclass
class ICEConfig:
    """Imperial Memory Fabric access (Letta + Graphiti, optionally via Delegator)."""

    use_gateway: bool = True                      # prefer the Delegator gateway
    delegator_url: str = "http://127.0.0.1:4827"
    letta_url: str = "http://127.0.0.1:8283"      # stock Letta server, /v1/agents
    graphiti_url: str = "http://127.0.0.1:8000"   # /v1/search, /v1/sessions/{id}/...
    session_id: str = "ada-default"
    top_k: int = 5
    timeout_s: float = 20.0


@dataclass
class RuntimeConfig:
    """Train in Python; deploy in NVFP4 on RTX 5070 Ti (Blackwell)."""

    device: str = "cuda"
    train_dtype: str = "bfloat16"
    deploy_quant: str = "nvfp4"  # Blackwell-native 4-bit; "fp8" fallback per-specialist
    gpu_mem_fraction: float = 0.9


@dataclass
class ADAConfig:
    specialists: SpecialistConfig = field(default_factory=SpecialistConfig)
    shared: SharedRepConfig = field(default_factory=SharedRepConfig)
    pm: PMConfig = field(default_factory=PMConfig)
    ice: ICEConfig = field(default_factory=ICEConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)

    # ── (de)serialization ────────────────────────────────────────────
    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, d: dict) -> "ADAConfig":
        return cls(
            specialists=SpecialistConfig(**d.get("specialists", {})),
            shared=SharedRepConfig(**d.get("shared", {})),
            pm=PMConfig(**d.get("pm", {})),
            ice=ICEConfig(**d.get("ice", {})),
            runtime=RuntimeConfig(**d.get("runtime", {})),
        )

    @classmethod
    def load(cls, path: str | Path) -> "ADAConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def default(cls) -> "ADAConfig":
        c = cls()
        import os
        if os.environ.get("ADA_K"):  # experiment knob: shared-token count (bottleneck width)
            c.shared.k_tokens = int(os.environ["ADA_K"])
        return c
