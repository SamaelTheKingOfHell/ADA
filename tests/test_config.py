from ada.config import ADAConfig, ROUTE_LABELS


def test_defaults():
    c = ADAConfig.default()
    assert c.specialists.m1_model == "Qwen/Qwen3-4B"
    assert c.shared.k_tokens == 16
    assert c.shared.shared_dim == 1024
    assert c.pm.num_routes == len(ROUTE_LABELS)
    assert c.runtime.deploy_quant == "nvfp4"
    assert c.runtime.max_vram_gb == 14.0
    assert c.runtime.inference_quant == "int8"


def test_roundtrip(tmp_path):
    c = ADAConfig.default()
    c.shared.k_tokens = 8
    c.ice.session_id = "test-session"
    path = tmp_path / "c.json"
    c.save(path)
    loaded = ADAConfig.load(path)
    assert loaded.shared.k_tokens == 8
    assert loaded.ice.session_id == "test-session"
