import json

import pytest

httpx = pytest.importorskip("httpx")

from ada.ice.graphiti_client import GraphitiClient  # noqa: E402


def test_graphiti_search_parsing():
    def handler(request: "httpx.Request") -> "httpx.Response":
        assert request.url.path == "/v1/search"
        body = json.loads(request.content)
        assert body["query"] == "capital da França"
        return httpx.Response(200, json={
            "entities": [{"name": "Paris"}, {"name": "França"}],
            "relationships": [
                {"source": "Paris", "predicate": "é capital de",
                 "object": "França", "score": 0.91},
            ],
        })

    c = GraphitiClient("http://x", "s")
    c._client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://x")
    chunks = c.search("capital da França", top_k=3)
    assert chunks
    assert "Paris" in chunks[0].text and "França" in chunks[0].text
    assert chunks[0].source == "graphiti"
    assert chunks[0].score == pytest.approx(0.91)


def test_stringify_rel_variants():
    rel = {"source": "Paris", "predicate": "é capital de", "object": "França"}
    assert "Paris" in GraphitiClient._stringify_rel(rel)
    assert GraphitiClient._stringify_rel("já é texto") == "já é texto"
