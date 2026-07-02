"""GPU-first placement for ADA's frozen specialists."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch

_GIB = 1024 ** 3


@dataclass(frozen=True)
class PlacementSnapshot:
    """Memory limits used for one specialist load.

    ```python
    limits = snapshot.max_memory()
    ```
    """

    gpu_budget_bytes: int
    cpu_budget_bytes: int
    process_vram_bytes: int
    process_vram_cap_bytes: int
    global_free_vram_bytes: int
    global_used_vram_bytes: int
    device_vram_ceiling_bytes: int
    runtime_reserve_bytes: int

    def max_memory(self) -> dict[int | str, int]:
        """Return the Accelerate device budget.

        ```python
        model = AutoModel.from_pretrained(name, max_memory=snapshot.max_memory())
        ```
        """
        return {0: self.gpu_budget_bytes, "cpu": self.cpu_budget_bytes}

    def to_dict(self) -> dict[str, float]:
        """Return human-readable GiB values.

        ```python
        print(snapshot.to_dict()["gpu_budget_gb"])
        ```
        """
        values = asdict(self)
        return {
            key.removesuffix("_bytes") + "_gb": round(value / _GIB, 2)
            for key, value in values.items()
        }


class GpuPlacementBudget:
    """Computes the remaining shared VRAM and RAM allowance before each model load.

    ```python
    snapshot = GpuPlacementBudget(14, 1.5, 6).snapshot()
    ```
    """

    def __init__(
        self,
        max_vram_gb: float,
        runtime_reserve_gb: float,
        min_ram_reserve_gb: float,
        device_index: int = 0,
    ) -> None:
        self.device_index = device_index
        self.hard_vram_cap_bytes = int(max_vram_gb * _GIB)
        self.runtime_reserve_bytes = int(runtime_reserve_gb * _GIB)
        self.min_ram_reserve_bytes = int(min_ram_reserve_gb * _GIB)
        self._configure_allocator_limit()

    def snapshot(self) -> PlacementSnapshot:
        """Read live device/process memory and return the next load allowance.

        ```python
        max_memory = budget.snapshot().max_memory()
        ```
        """
        free_vram, total_vram = device_memory_info(self.device_index)
        process_vram = max(
            torch.cuda.memory_allocated(self.device_index),
            torch.cuda.memory_reserved(self.device_index),
        )
        global_used = max(0, total_vram - free_vram)
        external_used = max(0, global_used - process_vram)
        device_ceiling = min(self.hard_vram_cap_bytes, total_vram)
        process_cap = max(0, device_ceiling - external_used)
        cap_remaining = max(0, process_cap - process_vram - self.runtime_reserve_bytes)
        ceiling_remaining = max(
            0, device_ceiling - global_used - self.runtime_reserve_bytes
        )
        gpu_budget = min(cap_remaining, ceiling_remaining)

        import psutil

        available_ram = psutil.virtual_memory().available
        cpu_budget = max(0, available_ram - self.min_ram_reserve_bytes)
        if cpu_budget == 0:
            raise RuntimeError(
                "ADA cannot reserve enough system RAM for safe model offload."
            )

        return PlacementSnapshot(
            gpu_budget_bytes=gpu_budget,
            cpu_budget_bytes=cpu_budget,
            process_vram_bytes=process_vram,
            process_vram_cap_bytes=process_cap,
            global_free_vram_bytes=free_vram,
            global_used_vram_bytes=global_used,
            device_vram_ceiling_bytes=device_ceiling,
            runtime_reserve_bytes=self.runtime_reserve_bytes,
        )

    def _configure_allocator_limit(self) -> None:
        free_vram, total_vram = device_memory_info(self.device_index)
        process_vram = max(
            torch.cuda.memory_allocated(self.device_index),
            torch.cuda.memory_reserved(self.device_index),
        )
        global_used = max(0, total_vram - free_vram)
        external_used = max(0, global_used - process_vram)
        device_ceiling = min(self.hard_vram_cap_bytes, total_vram)
        process_cap = max(0, device_ceiling - external_used)
        if process_cap <= 0:
            raise RuntimeError(
                "Other applications already exceed ADA's device-wide VRAM ceiling."
            )
        fraction = min(1.0, process_cap / total_vram)
        torch.cuda.set_per_process_memory_fraction(fraction, self.device_index)


def device_memory_info(device_index: int = 0) -> tuple[int, int]:
    """Return device-wide free and total VRAM, including non-PyTorch processes.

    ```python
    free_bytes, total_bytes = device_memory_info(0)
    ```
    """
    try:
        from pynvml import (
            nvmlDeviceGetHandleByIndex,
            nvmlDeviceGetMemoryInfo,
            nvmlInit,
            nvmlShutdown,
        )

        nvmlInit()
        try:
            memory = nvmlDeviceGetMemoryInfo(
                nvmlDeviceGetHandleByIndex(device_index)
            )
            return int(memory.free), int(memory.total)
        finally:
            nvmlShutdown()
    except Exception:
        return torch.cuda.mem_get_info(device_index)
