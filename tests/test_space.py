"""Tests for Hugging Face Space packaging, ZeroGPU ordering, and CPU demo handlers."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_SPEC = importlib.util.spec_from_file_location("ada_scripts_test_space", ROOT / "scripts" / "test_space.py")
assert _SPEC and _SPEC.loader
_SCRIPT_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_SCRIPT_MOD)
validate_static = _SCRIPT_MOD.validate_static


def test_space_static_rules():
    validate_static()


def test_space_cpu_handlers(monkeypatch):
    import pytest

    pytest.importorskip("spaces")
    pytest.importorskip("gradio")

    monkeypatch.setenv("ADA_SPACE_NO_MODELS", "1")
    sys.path.insert(0, str(ROOT / "space"))
    import app as space_app

    st = space_app.default_memory_state()
    msg, beliefs, _eps, st = space_app.teach_memory(
        "A STAR B = (A * B) + A.", kind="procedure", subject="math", mem_state=st
    )
    assert "Stored" in msg
    assert any("STAR" in str(r) for r in beliefs)

    summary, bench = space_app.overload_demo(
        "What is the capital?",
        "The capital of the modular realm is Aurora.",
        num_distractors=100,
        top_k=4,
        max_ctx_tokens=6000,
    )
    assert "BM25" in summary
    assert len(bench) == 7
