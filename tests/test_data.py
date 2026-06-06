from ada.data.canarim import load_canarim
from ada.data.corpus import to_sft_pairs


def test_to_sft_pairs_filters_empty():
    recs = [
        {"input": "a", "output": "b"},
        {"input": "", "output": "x"},
        {"input": "c", "output": ""},
        {"input": "d", "output": "e"},
    ]
    assert to_sft_pairs(recs) == [
        {"prompt": "a", "response": "b"},
        {"prompt": "d", "response": "e"},
    ]


def test_load_canarim_maps_and_skips(tmp_path):
    p = tmp_path / "canarim.jsonl"
    p.write_text(
        '{"input": "Q1", "output": "A1"}\n'
        '\n'
        '{"instruction": "Q2", "answer": "A2"}\n'
        '{"input": "", "output": "skip"}\n'
        'not-json\n',
        encoding="utf-8",
    )
    assert load_canarim(p) == [
        {"query": "Q1", "reference": "A1"},
        {"query": "Q2", "reference": "A2"},
    ]
