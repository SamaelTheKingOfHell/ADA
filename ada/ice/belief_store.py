"""ADA — the belief store: crystallized memory with calibrated confidence (MIND.md §A–§D).

Every memory is a BELIEF, not just text:

    { id, text, kind: fact|procedure, layer: core|experience,
      source: taught|experienced|inferred, subject,
      confidence ∈ [0.02 .. 0.98],            # never 0, never 1 — by construction
      first_seen, last_used, uses,
      support: [ids], contradicts: [ids], archived }

Mechanisms (all data-side; the Gf core stays frozen):
  - priors by source: taught 0.85 > experienced 0.60 > inferred 0.45
  - dedup-on-write: near-duplicates MERGE and corroborate (confidence ↑) instead of append
  - contradiction: "X é A" vs "X é B" → both sides ↓, linked, neither deleted
  - whole-unit procedures: step sequences are ONE belief (no sentence-splitting)
  - write-verify: every write is probe-recalled; failures are flagged, not assumed
  - hybrid retrieval: lexical (precision: exact symbols, copy doctrine) + multilingual
    embeddings (recall: paraphrase, PT↔EN), RRF-fused, confidence-weighted
  - layers: core (taught baby-ADA) / experience (self-actualizing) — experience is
    wipeable for A/B ("baby ADA" vs "experiential ADA")

Storage: one JSON file, atomic rewrite (validation scale). Embedding cache sidecar.
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from pathlib import Path

from ada.ice.embedder import Embedder, cosine

CMIN, CMAX = 0.02, 0.98
PRIORS = {"taught": 0.85, "experienced": 0.60, "inferred": 0.45}

_WORD = re.compile(r"[A-Za-z0-9_.À-ÿ]+")
_PROCEDURAL = re.compile(
    r"[=+\-*/×÷]|->|=>|\bdef\b|\bfunç|\bpasso\b|\bstep\b|\bprimeiro\b|\bdepois\b|\bentão\b",
    re.IGNORECASE)
# "X é/são/fica/chama-se Y" — the copula split used for v1 contradiction detection
_COPULA = re.compile(
    r"^(?P<head>.{3,80}?)\s+(?:é|sao|são|fica|chama-se|se chama|is|are|equals|=)\s+(?P<tail>.{1,120})$",
    re.IGNORECASE)


# function words carry no content: without this filter every query "matches"
# every belief a little, recall never comes back empty, and the curiosity ask
# (MIND.md §B) never fires
_STOP = {
    "a", "o", "as", "os", "um", "uma", "uns", "umas", "de", "do", "da", "dos", "das",
    "em", "no", "na", "nos", "nas", "por", "para", "pra", "com", "sem", "sob", "sobre",
    "e", "ou", "que", "se", "é", "ser", "são", "foi", "era", "está", "estão", "ao",
    "à", "às", "aos", "ele", "ela", "eles", "elas", "eu", "tu", "você", "vc", "vocês",
    "nós", "meu", "minha", "seu", "sua", "te", "me", "lhe", "isso", "isto", "aquilo",
    "como", "qual", "quais", "quem", "onde", "quando", "porque", "por", "mais", "menos",
    "muito", "pouco", "também", "já", "não", "sim", "the", "a", "an", "of", "in", "on",
    "at", "to", "for", "with", "and", "or", "is", "are", "was", "were", "be", "been",
    "it", "its", "this", "that", "what", "which", "who", "how", "why", "when", "where",
    "do", "does", "did", "you", "your", "i", "my", "me", "we", "our", "they", "their",
}


def _toks(s: str) -> set[str]:
    return {w.lower() for w in _WORD.findall(s)} - _STOP


def content_tokens(s: str) -> set[str]:
    """Public: the content-bearing tokens of a text (stopwords removed)."""
    return _toks(s)


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def clamp(c: float) -> float:
    return max(CMIN, min(CMAX, c))


def confidence_word(c: float) -> str:
    """Belief → human epistemic speech (PT-BR)."""
    if c >= 0.80:
        return "alta"
    if c >= 0.55:
        return "média"
    return "baixa"


class BeliefStore:
    def __init__(self, path: str | Path = "memory/ada_beliefs.json") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.embedder = Embedder(self.path.with_suffix(".emb.json"))
        self._rows: dict[str, dict] = {}
        self._mtime = 0.0
        self._load()
        self._migrate_passages()

    # ── persistence ──────────────────────────────────────────────────
    def _load(self) -> None:
        try:
            m = self.path.stat().st_mtime
        except FileNotFoundError:
            return
        if m == self._mtime:
            return
        try:
            self._rows = json.loads(self.path.read_text(encoding="utf-8"))
            self._mtime = m
        except Exception:
            pass

    def _save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._rows, ensure_ascii=False, indent=0),
                       encoding="utf-8")
        os.replace(tmp, self.path)
        self._mtime = self.path.stat().st_mtime

    def _migrate_passages(self) -> None:
        """One-time import of the old verbatim passage file as core/taught beliefs."""
        legacy = self.path.parent / "ada_passages.jsonl"
        if self._rows or not legacy.exists():
            return
        for ln in legacy.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                self.add(r["text"], subject=r.get("subject", ""), source="taught",
                         layer="core", verify=False)
        print(f"[ICE] migrated {len(self._rows)} legacy passages -> beliefs")

    # ── write path ───────────────────────────────────────────────────
    def add(self, text: str, kind: str = "auto", subject: str = "",
            source: str = "taught", layer: str = "core",
            verify: bool = True, prior: float | None = None) -> dict:
        """Store a belief: dedup-merge, contradiction-link, write-verify.
        `prior` overrides the source prior (e.g. ASR confidence scales a spoken lesson)."""
        self._load()
        text = " ".join((text or "").split())
        if not text:
            return {"stored": False, "error": "empty"}
        if kind == "auto":
            kind = "procedure" if _PROCEDURAL.search(text) else "fact"

        # whole-unit procedures; facts split into sentences (each its own belief)
        units = ([text] if kind == "procedure"
                 else [u.strip() for u in re.split(r"(?<=[.!?])\s+", text) if u.strip()])

        results = []
        for u in units:
            results.append(self._add_unit(u, kind, subject, source, layer, prior))
        self._save()

        verified = True
        if verify:  # write-verify: each unit must come back from recall (MIND.md §C1)
            for r in results:
                got = [b["id"] for b in self.search(r["text"], top_k=5)]
                r["verified"] = r["id"] in got
                verified &= r["verified"]
        return {"stored": True, "kind": kind, "layer": layer, "units": results,
                "verified": verified}

    def _add_unit(self, text: str, kind: str, subject: str, source: str,
                  layer: str, prior: float | None = None) -> dict:
        t = _toks(text)
        # 1) dedup: near-duplicate merges + corroborates instead of appending
        for b in self._rows.values():
            if b["archived"] or b["kind"] != kind:
                continue
            sim = _jaccard(t, _toks(b["text"]))
            if sim < 0.85:
                vec_q = self.embedder.embed_query(text) if sim >= 0.5 else None
                vec_b = (self.embedder.embed_one(b["id"], b["text"])
                         if vec_q is not None else None)
                if not (vec_q and vec_b and cosine(vec_q, vec_b) >= 0.95):
                    continue
            independent = b["source"] != source or b["layer"] != layer
            b["confidence"] = clamp(
                b["confidence"] + (CMAX - b["confidence"]) * (0.30 if independent else 0.15))
            b["last_used"] = time.time()
            return {"id": b["id"], "text": b["text"], "merged": True,
                    "confidence": round(b["confidence"], 3)}

        # 2) new belief
        bid = uuid.uuid4().hex[:12]
        row = {"id": bid, "text": text, "kind": kind, "layer": layer, "source": source,
               "subject": subject,
               "confidence": clamp(prior) if prior is not None else PRIORS.get(source, 0.5),
               "first_seen": time.time(), "last_used": time.time(), "uses": 0,
               "support": [], "contradicts": [], "archived": False}

        # 3) contradiction (v1, copula heuristic): same head, different tail
        m = _COPULA.match(text)
        if m:
            head, tail = _toks(m.group("head")), _toks(m.group("tail"))
            for b in self._rows.values():
                if b["archived"]:
                    continue
                mb = _COPULA.match(b["text"])
                if not mb:
                    continue
                # Same subject, SAME attribute frame, different value. The tails
                # must OVERLAP (shared frame, e.g. "cidade dos ratos" vs "cidade
                # das árvores" = 0.33) without being the same claim. Requiring
                # dissimilar tails (< 0.3) had it backwards: it missed real
                # minimal-pair contradictions and linked compatible facts
                # ("fica em São Paulo" vs "é a cidade dos ratos" = 0.0).
                tail_sim = _jaccard(tail, _toks(mb.group("tail")))
                if _jaccard(head, _toks(mb.group("head"))) >= 0.6 and \
                   0.0 < tail_sim < 0.8:
                    # linked rivals; both lose confidence, neither dies (MIND.md §B)
                    b["confidence"] = clamp(b["confidence"] * 0.80)
                    row["confidence"] = clamp(row["confidence"] * 0.80)
                    b["contradicts"] = sorted(set(b["contradicts"]) | {bid})
                    row["contradicts"] = sorted(set(row["contradicts"]) | {b["id"]})

        self._rows[bid] = row
        self.embedder.embed_one(bid, text)  # warm the embedding cache (best-effort)
        return {"id": bid, "text": text, "merged": False,
                "confidence": round(row["confidence"], 3),
                "conflicts": row["contradicts"]}

    # ── read path: hybrid retrieval (MIND.md §D) ────────────────────
    def search(self, query: str, top_k: int = 5, layers: tuple = ("core", "experience"),
               subject: str | None = None) -> list[dict]:
        self._load()
        rows = [b for b in self._rows.values()
                if not b["archived"] and b["layer"] in layers
                and (subject is None or b["subject"] == subject)]
        if not rows:
            return []
        q = _toks(query)
        lex = sorted(rows, key=lambda b: -_jaccard(q, _toks(b["text"])))
        lex_rank = {b["id"]: i for i, b in enumerate(lex)
                    if _jaccard(q, _toks(b["text"])) > 0}

        emb_rank: dict[str, int] = {}
        vq = self.embedder.embed_query(query)
        if vq is not None:
            scored = []
            for b in rows:
                vb = self.embedder.embed_one(b["id"], b["text"])
                if vb is not None:
                    scored.append((cosine(vq, vb), b["id"]))
            scored.sort(reverse=True)
            # MEASURED on her own store: unrelated PT sentences score 0.19–0.45,
            # true matches 0.30–0.76 — the bands OVERLAP, so no single floor
            # separates them. When the query carries content words, demand a
            # strong semantic match (0.55) and let the lexical path handle exact
            # anchors; an unknown topic then correctly returns EMPTY and she asks
            # to be taught. A query of pure function words ("quem é você?") has no
            # lexical anchor available, so it keeps the permissive floor.
            floor = 0.55 if q else 0.30
            emb_rank = {bid: i for i, (s, bid) in enumerate(scored) if s > floor}

        # reciprocal-rank fusion, then weight by belief confidence
        fused: dict[str, float] = {}
        for rank in (lex_rank, emb_rank):
            for bid, i in rank.items():
                fused[bid] = fused.get(bid, 0.0) + 1.0 / (60 + i)
        ranked = sorted(fused.items(),
                        key=lambda kv: -kv[1] * (0.5 + self._rows[kv[0]]["confidence"]))
        out = []
        for bid, _ in ranked[:top_k]:
            b = self._rows[bid]
            b["uses"] += 1
            b["last_used"] = time.time()
            out.append(dict(b))
        if out:
            self._save()
        return out

    def get(self, belief_id: str) -> dict | None:
        """One belief by id (read-only; does not count as a use)."""
        self._load()
        b = self._rows.get(belief_id)
        return dict(b) if b else None

    # ── feedback / belief maintenance ────────────────────────────────
    def reinforce(self, belief_id: str, positive: bool) -> None:
        """External feedback on a used belief (corrections lower it)."""
        self._load()
        b = self._rows.get(belief_id)
        if not b:
            return
        b["confidence"] = clamp(b["confidence"] + (CMAX - b["confidence"]) * 0.2) \
            if positive else clamp(b["confidence"] * 0.70)
        self._save()

    def wipe_layer(self, layer: str = "experience") -> int:
        """Archive (not delete) a whole layer — autobiographies keep their past."""
        self._load()
        n = 0
        for b in self._rows.values():
            if b["layer"] == layer and not b["archived"]:
                b["archived"] = True
                n += 1
        self._save()
        return n

    def all(self, layers: tuple = ("core", "experience"),
            include_archived: bool = False) -> list[dict]:
        self._load()
        return [dict(b) for b in self._rows.values()
                if (include_archived or not b["archived"]) and b["layer"] in layers]

    def stats(self) -> dict:
        self._load()
        live = [b for b in self._rows.values() if not b["archived"]]
        return {
            "total": len(live),
            "core": sum(b["layer"] == "core" for b in live),
            "experience": sum(b["layer"] == "experience" for b in live),
            "conflicts": sum(bool(b["contradicts"]) for b in live) // 2,
            "archived": sum(b["archived"] for b in self._rows.values()),
            "embedder": self.embedder.available,
        }
