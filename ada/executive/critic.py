"""ADA — the mechanical critic: symbol-grounding check (MIND.md §F step 3, "TEST").

Targets her measured confabulation mode exactly: exact-looking symbols invented under
pressure ("porta 1337", "GPU 4827", `result.get()`). Deterministic, model-free:

    every exact symbol in the DRAFT — multi-digit numbers, dotted/underscored/camel
    identifiers — must appear in a SOURCE (the question, the recalled evidence, or
    the specialist's solution). Anything else is UNGROUNDED.

The executive uses the verdict to re-draft stricter, and to force an honest
"não sei" if grounding still fails. No LLM judge needed for v1 — and unlike one,
this critic cannot itself hallucinate.
"""

from __future__ import annotations

import re

# exact symbols worth grounding: numbers (2+ digits), dotted calls, snake/camel ids
_NUMBER = re.compile(r"\b\d[\d.,]{1,}\b")
_DOTTED = re.compile(r"\b[A-Za-z_]\w*\.[A-Za-z_]\w*(?:\(\))?\b")
_SNAKE = re.compile(r"\b[A-Za-z]+_[A-Za-z0-9_]+\b")
_CAMEL = re.compile(r"\b[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+\b")


def _norm_num(s: str) -> str:
    return s.replace(",", "").replace(".", "").strip()


def exact_symbols(text: str) -> set[str]:
    syms = set()
    for m in _NUMBER.findall(text or ""):
        n = _norm_num(m)
        if len(n) >= 2:           # single digits are language, not claims
            syms.add(n)
    for rx in (_DOTTED, _SNAKE, _CAMEL):
        for m in rx.findall(text or ""):
            syms.add(m.replace("()", "").lower())
    return syms


def review(draft: str, sources: list[str]) -> dict:
    """Every exact symbol in `draft` must be grounded in some source."""
    pool = set()
    for s in sources:
        pool |= exact_symbols(s or "")
    ungrounded = sorted(sym for sym in exact_symbols(draft) if sym not in pool)
    return {"ok": not ungrounded, "ungrounded": ungrounded,
            "checked": len(exact_symbols(draft))}


STRICTER = ("\nIMPORTANTE: use APENAS nomes e números presentes nas evidências acima "
            "ou na pergunta. Se a informação exata não estiver lá, diga honestamente "
            "que não sabe. NUNCA invente números, portas, nomes ou códigos.")

ABSTAIN = ("Não sei ao certo — não tenho essa informação confirmada na minha memória. "
           "Pode me ensinar?")
