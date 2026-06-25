"""ADA — ZeroGPU lease helpers (HF Spaces only).

ZeroGPU attaches a GPU only for the duration of a ``@spaces.GPU`` call and
detaches right after. ADA's native design loads M1+M2 *resident* in VRAM
(``power`` on/off) — that cannot hold on ZeroGPU. These helpers let her run
there WITHOUT changing local behaviour.

EVERYTHING here is a no-op unless ``SPACES_ZERO_GPU`` is set, which is true
ONLY on the Space. Off the Space (home PC, real resident GPU) ADA loads once
and stays resident exactly as before — none of this code path activates.
"""

from __future__ import annotations

import os

# Set by the ZeroGPU runtime on the Space; never set on the local body.
ON_ZEROGPU = bool(os.environ.get("SPACES_ZERO_GPU"))


def gpu(duration: int = 120):
    """Decorator that schedules a ZeroGPU slice for the wrapped call.

    Identity decorator off ZeroGPU, so importing/decorating is safe on the
    local body (the ``spaces`` package isn't even imported there).
    """
    if not ON_ZEROGPU:
        def _identity(fn):
            return fn
        return _identity
    import spaces  # only present in the Space image
    return spaces.GPU(duration=duration)
