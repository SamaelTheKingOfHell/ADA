import pytest

torch = pytest.importorskip("torch")

import torch.nn.functional as F  # noqa: E402

from ada.skills.recipe import Recipe  # noqa: E402
from ada.skills.registry import SkillRegistry  # noqa: E402


def test_recipe_validation():
    Recipe(name="ok", plan=["solve", "answer"])
    with pytest.raises(ValueError):
        Recipe(name="bad-op", plan=["bogus", "answer"])
    with pytest.raises(ValueError):
        Recipe(name="no-answer", plan=["solve"])  # must end in 'answer'


def _bow_embedder(vocab):
    def embed(texts):
        v = torch.zeros(len(vocab))
        for t in texts:
            for i, w in enumerate(vocab):
                if w in t.lower():
                    v[i] += 1.0
        return F.normalize(v + 1e-6, dim=-1)
    return embed


def test_registry_select_and_runtime_add():
    embed = _bow_embedder(["math", "rewrite", "code"])
    reg = SkillRegistry(
        [Recipe(name="math", examples=["a math problem"], plan=["solve", "answer"]),
         Recipe(name="language", examples=["rewrite this text"], plan=["answer"])],
        embed, default="language")

    assert reg.select("please rewrite this text")[0].name == "language"
    assert reg.select("solve this math problem")[0].name == "math"

    # add a NEW skill at runtime — pure data, no retraining
    reg.add(Recipe(name="code", examples=["write code"], plan=["answer"]))
    assert reg.select("write code for me")[0].name == "code"
