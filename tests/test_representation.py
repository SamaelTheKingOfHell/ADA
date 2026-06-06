import pytest

from ada.representation import KnowledgeChunk, Route, Source, TokenType


def test_knowledge_chunk_context():
    kc = KnowledgeChunk(text="Paris é a capital da França", source="graphiti",
                        relationships=["Paris capital_de França"])
    ctx = kc.as_context()
    assert "GRAPHITI" in ctx and "Paris" in ctx and "facts:" in ctx


def test_enums():
    assert Route.M1M2.value == "M1+M2"
    assert Source.AUTHORITY.value == "AUTHORITY"
    assert TokenType.FINAL_INSTRUCTION.value == "final_instruction"


def test_shared_tokens_validation():
    torch = pytest.importorskip("torch")
    from ada.representation import SharedTokens

    st = SharedTokens(torch.randn(16, 1024), Source.M1, TokenType.LANGUAGE_OUTPUT)
    assert st.k == 16 and st.dim == 1024

    with pytest.raises(ValueError):
        SharedTokens(torch.randn(16), Source.M1, TokenType.LANGUAGE_OUTPUT)
    with pytest.raises(ValueError):
        SharedTokens(torch.randn(4, 8), Source.M1, TokenType.LANGUAGE_OUTPUT,
                     confidence=2.0)
