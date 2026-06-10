"""ADA — optional local embedder for the hybrid retrieval channel (MIND.md §D).

Multilingual (PT-BR ↔ EN was a measured retrieval failure), CPU-only ONNX via
fastembed, 384-d. OPTIONAL by design: if fastembed isn't installed the belief store
falls back to lexical-only retrieval and says so once. Embeddings are cached on disk
keyed by belief id so teach/recall stays instant after first computation.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"  # 384-d


class Embedder:
    """Lazy, optional, cached. embed_one() returns None when unavailable."""

    def __init__(self, cache_path: str | Path) -> None:
        self.cache_path = Path(cache_path)
        self._cache: dict[str, list[float]] = {}
        self._model = None
        self._unavailable = False
        if self.cache_path.exists():
            try:
                self._cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
            except Exception:
                self._cache = {}

    # ── availability ─────────────────────────────────────────────────
    def _ensure(self) -> bool:
        if self._unavailable:
            return False
        if self._model is None:
            try:
                from fastembed import TextEmbedding
                self._model = TextEmbedding(model_name=_MODEL)
            except Exception as e:
                print(f"[ICE] embedder unavailable ({type(e).__name__}) — lexical-only retrieval")
                self._unavailable = True
                return False
        return True

    @property
    def available(self) -> bool:
        return self._ensure()

    # ── embed (cached by key) ────────────────────────────────────────
    def embed_one(self, key: str, text: str) -> list[float] | None:
        if key in self._cache:
            return self._cache[key]
        if not self._ensure():
            return None
        vec = [float(x) for x in next(iter(self._model.embed([text])))]
        self._cache[key] = vec
        self._save()
        return vec

    def embed_query(self, text: str) -> list[float] | None:
        if not self._ensure():
            return None
        return [float(x) for x in next(iter(self._model.embed([text])))]

    def _save(self) -> None:
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self._cache), encoding="utf-8")
        except Exception:
            pass  # cache is best-effort

    def drop(self, key: str) -> None:
        if self._cache.pop(key, None) is not None:
            self._save()


def cosine(a: list[float], b: list[float]) -> float:
    num = sum(x * y for x, y in zip(a, b))
    da = math.sqrt(sum(x * x for x in a)) or 1e-9
    db = math.sqrt(sum(y * y for y in b)) or 1e-9
    return num / (da * db)
