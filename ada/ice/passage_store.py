"""ADA — ICE verbatim passage store (crystallized PROCEDURES, not facts).

Graphiti crystallizes **facts** as entity-relationship triples — great for "the GPU
is an RTX 5070 Ti", useless for a **procedure**: the rule "A STAR B = (A*B)+A"
extracts to "imperial-math has-operator STAR" and the formula is lost. Procedures,
formulas, skills and recipes must be retrieved **verbatim**.

This is that second ICE path: a local, ADA-isolated passage store with lightweight
token-overlap retrieval that returns text exactly as written. Facts → graph (Graphiti);
procedures → passages (here). Together they are ICE's crystallized intelligence.
No daemon, no extraction LLM — the verbatim text is the value.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

_WORD = re.compile(r"[A-Za-z0-9_.]+")


def _toks(s: str) -> set[str]:
    return {w.lower() for w in _WORD.findall(s)}


class PassageStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._rows: list[dict] = []
        self._mtime = 0.0
        self._reload()

    def _reload(self) -> None:
        """(Re)load from disk — keeps separate instances (e.g. the dashboard's light
        teach path and the orchestrator's chat path) consistent."""
        try:
            m = self.path.stat().st_mtime
        except FileNotFoundError:
            return
        if m == self._mtime:
            return
        self._rows = [json.loads(ln) for ln in
                      self.path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self._mtime = m

    def add(self, text: str, subject: str = "", split: bool = True) -> int:
        """Store passages verbatim. By default split into sentence units so retrieval
        returns the one precise rule, not a whole blob."""
        self._reload()
        units = re.split(r"(?<=[.!?])\s+", text.strip()) if split else [text.strip()]
        n = 0
        with self.path.open("a", encoding="utf-8") as f:
            for u in units:
                u = u.strip()
                if u:
                    row = {"subject": subject, "text": u}
                    self._rows.append(row)
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    n += 1
        try:
            self._mtime = self.path.stat().st_mtime
        except FileNotFoundError:
            pass
        return n

    def all(self, subject: str | None = None) -> list[dict]:
        self._reload()
        return [r for r in self._rows if subject is None or r["subject"] == subject]

    def search(self, query: str, top_k: int = 3, subject: str | None = None) -> list[str]:
        self._reload()
        q = _toks(query)
        if not q:
            return []
        scored: list[tuple[float, str]] = []
        for r in self._rows:
            if subject is not None and r["subject"] != subject:
                continue
            t = _toks(r["text"])
            if not t:
                continue
            overlap = len(q & t) / ((len(q) ** 0.5) * (len(t) ** 0.5) + 1e-9)  # cosine-ish
            if overlap > 0:
                scored.append((overlap, r["text"]))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [t for _, t in scored[:top_k]]
