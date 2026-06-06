import pytest

torch = pytest.importorskip("torch")

from ada.adapters import TranslationAdapter, alignment_loss  # noqa: E402
from ada.orchestrator import PM  # noqa: E402


def test_adapter_shapes():
    a = TranslationAdapter(specialist_dim=768, shared_dim=256, k_tokens=8)
    hidden = torch.randn(2, 10, 768)
    mask = torch.ones(2, 10)
    shared = a.encode(hidden, mask)
    assert shared.shape == (2, 8, 256)
    decoded = a.decode(shared)
    assert decoded.shape == (2, 8, 768)


def test_pm_shapes():
    pm = PM(shared_dim=256, k_tokens=8, hidden=128, num_routes=5)
    q = torch.randn(2, 8, 256)
    out = pm(q)
    assert out["route_logits"].shape == (2, 5)
    assert out["recall_prob"].shape == (2,)
    assert out["ice_query"].shape == (2, 8, 256)
    instruction = pm.synthesize(q, torch.randn(2, 8, 256))  # +1 specialist seq
    assert instruction.shape == (2, 8, 256)


def test_alignment_loss_nonnegative():
    a = torch.randn(4, 8, 256)
    b = torch.randn(4, 8, 256)
    assert alignment_loss(a, b).item() >= 0.0
