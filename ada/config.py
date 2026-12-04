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
    use_letta: bool = False                       # optional; Graphiti is the live recall path
    delegator_url: str = "http://127.0.0.1:4827"
    letta_url: str = "http://127.0.0.1:8283"      # stock Letta server, /v1/agents
    graphiti_url: str = "http://127.0.0.1:8000"   # /v1/search, /v1/sessions/{id}/...
    session_id: str = "ada-default"
    top_k: int = 5
    timeout_s: float = 20.0


@dataclass
class RuntimeConfig:
    """Train in Python (tested on RTX 3060 12 GB); optional NVFP4 deployment target."""

    device: str = "cuda"
    train_dtype: str = "bfloat16"
    deploy_quant: str = "nvfp4"  # optional 4-bit deploy format; "fp8" fallback per-specialist
    gpu_mem_fraction: float = 0.9
    max_vram_gb: float | None = 14.0
    vram_reserve_gb: float = 1.5
    min_ram_reserve_gb: float = 6.0
    inference_quant: str = "int8"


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
        return cls.from_dict(
            json.loads(Path(path).read_text(encoding="utf-8"))
        )._apply_runtime_environment()

    @classmethod
    def default(cls) -> "ADAConfig":
        c = cls()
        import os
        if os.environ.get("ADA_K"):  # experiment knob: shared-token count (bottleneck width)
            c.shared.k_tokens = int(os.environ["ADA_K"])
        return c._apply_runtime_environment()

    def _apply_runtime_environment(self) -> "ADAConfig":
        import os

        values = {
            "max_vram_gb": os.environ.get("ADA_MAX_VRAM_GB"),
            "vram_reserve_gb": os.environ.get("ADA_VRAM_RESERVE_GB"),
            "min_ram_reserve_gb": os.environ.get("ADA_MIN_RAM_RESERVE_GB"),
        }
        for field_name, raw in values.items():
            if raw is not None and raw.strip():
                setattr(self.runtime, field_name, float(raw))
        quant = os.environ.get("ADA_INFERENCE_QUANT")
        if quant is not None and quant.strip():
            self.runtime.inference_quant = quant.strip().lower()
        return self
