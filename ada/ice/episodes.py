"""ADA — the autobiographical layer: episodes + on-the-fly distillation (MIND.md §A).

Layer 2 of the two-layer mind. Every interaction is recorded as an EPISODE — autonoetic,
about herself: what was said, what she recalled, what she answered, with what confidence,
and any feedback. From contact she DISTILLS knowledge by herself (self-actualizing):

  - a declarative user statement  → experience belief (source=experienced, prior 0.60)
  - a correction ("não, errado…") → negative feedback on the beliefs she used
                                    + the correction stored as an experience belief
  - her own answers               → episodes ONLY, never beliefs (no self-reinforcement)

Episodes are append-only JSONL (an autobiography is immutable); wiping for A/B archives
the file and the experience layer rather than destroying them.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

# declarative-statement heuristic (v1): not a question, carries an informative verb
_ASSERTION = re.compile(
    r"\b(é|sao|são|fica|ficam|chama-se|se chama|chamam|significa|custa|custam|tem|têm"
    r"|roda|rodam|opera|operam|usa|usam|funciona|funcionam|está|estão|mora|moram"
    r"|vive|vivem|pertence|pertencem|trabalha|trabalham|nasceu|foi|eram?"
    r"|is|are|was|were|means|equals|runs?|uses?|costs?|lives?|works?)\b", re.IGNORECASE)
_CORRECTION = re.compile(
    r"^\s*(n[aã]o[.,!\s]|errad|incorret|na verdade|wrong|incorrect|actually)", re.IGNORECASE)
# the marker itself, stripped so the CORRECTED FACT is what gets stored — never
# "Incorreto é a cidade das árvores" (whose grammatical subject is "Incorreto")
_CORRECTION_MARK = re.compile(
    r"^\s*(n[aã]o|errad[oa]|incorret[oa]|na verdade|wrong|incorrect|actually)"
    r"[\s.,!;:—-]*", re.IGNORECASE)
# a predicate with no subject ("é a cidade das árvores") refers to whatever the
# PREVIOUS turn was about; it must be bound to that topic before storing
_LEADING_COPULA = re.compile(
    r"^\s*(é|e|s[aã]o|fica|ficam|chama-se|se chama|is|are)\b", re.IGNORECASE)
_QUESTION = re.compile(
    r"\?|^\s*(o que|oq|que|qual|quais|quem|quando|onde|aonde|como|por ?qu[eê]|cad[eê]"
    r"|what|who|whom|when|where|why|how|which)\b", re.IGNORECASE)


class EpisodeLog:
    def __init__(self, path: str | Path = "memory/ada_episodes.jsonl") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    # ── record ───────────────────────────────────────────────────────
    def record(self, who: str, said: str, my_answer: str = "",
               my_recall: list[str] | None = None, my_confidence: float | None = None,
               skill: str = "", feedback: str | None = None,
               distilled: list[str] | None = None) -> dict:
        ep = {"ts": time.time(), "who": who, "said": said, "my_answer": my_answer,
              "my_recall": my_recall or [], "my_confidence": my_confidence,
              "skill": skill, "feedback": feedback, "distilled": distilled or []}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ep, ensure_ascii=False) + "\n")
        return ep

    def recent(self, n: int = 50) -> list[dict]:
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return [json.loads(ln) for ln in lines[-n:] if ln.strip()]

    def count(self) -> int:
        if not self.path.exists():
            return 0
        return sum(1 for ln in self.path.read_text(encoding="utf-8").splitlines()
                   if ln.strip())

    def archive(self) -> str:
        """Wipe-for-testing = rename, never delete (the autobiography survives)."""
        if not self.path.exists():
            return ""
        dest = self.path.with_name(f"{self.path.stem}.archived-{int(time.time())}.jsonl")
        self.path.rename(dest)
        return str(dest)


class Distiller:
    """What an interaction teaches her, decided by herself (v1 heuristics, honest)."""

    @staticmethod
    def is_correction(text: str) -> bool:
        return bool(_CORRECTION.match(text or ""))

    @staticmethod
    def is_question(text: str) -> bool:
        """'o que e deus pra vc' counts — casual PT/EN interrogatives, no '?' needed."""
        return bool(_QUESTION.search((text or "").strip()))

    @staticmethod
    def strip_correction(text: str) -> str:
        """Drop the correction marker, keeping only the corrected claim.
        'Incorreto é a cidade das árvores' → 'é a cidade das árvores'."""
        return _CORRECTION_MARK.sub("", (text or "").strip()).strip()

    @staticmethod
    def is_subjectless(text: str) -> bool:
        """True for a bare predicate ('é a cidade das árvores') — it inherits the
        subject of the turn being corrected."""
        return bool(_LEADING_COPULA.match((text or "").strip()))

    @staticmethod
    def topic_of(text: str) -> str:
        """The entity a turn is about, used to bind a subjectless correction.
        'Você sabe o que é Araras?' → 'Araras' (proper noun preferred)."""
        from ada.ice.belief_store import content_tokens
        toks = content_tokens(text)
        if not toks:
            return ""
        words = re.findall(r"[\wÀ-ÿ]+", text or "")
        for i, w in enumerate(words):   # a mid-sentence capital = proper noun
            if i > 0 and w[:1].isupper() and w.lower() in toks:
                return w
        for w in reversed(words):
            if w.lower() in toks:
                return w
        return ""

    @staticmethod
    def bind_subject(predicate: str, topic: str) -> str:
        """'é a cidade das árvores' + 'Araras' → 'Araras é a cidade das árvores'."""
        return f"{topic} {predicate.strip()}".strip()

    @staticmethod
    def assertions(text: str) -> list[str]:
        """Declarative statements worth remembering from a user message.
        Per-SENTENCE: a mixed message ('my cat is Loki. what's the capital?') still
        teaches the assertion while the question is ignored."""
        out = []
        for sent in re.split(r"(?<=[.!?])\s+", (text or "").strip()):
            s = sent.strip()
            # short imperatives/acks aren't knowledge; questions aren't assertions
            if len(s) >= 15 and not s.endswith("?") and _ASSERTION.search(s):
                out.append(s)
        return out
