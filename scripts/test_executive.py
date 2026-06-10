"""ADA — Phase-2 executive tests (MIND.md §F). No GPU: stub M1/M2, real belief store.

Covers: strategy selection · the symbol-grounding critic (catches planted confabulation,
passes grounded drafts, identifiers) · fato flow end-to-end · stricter-retry → forced
abstain · calculo flow (copy doctrine through deliberation) · decompose+aggregate recall ·
manual step edit flows into later steps · abstain on empty memory.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ada.config import ICEConfig                    # noqa: E402
from ada.executive import critic                     # noqa: E402
from ada.executive.deliberator import Deliberator    # noqa: E402
from ada.ice.memory_fabric import MemoryFabric       # noqa: E402

PASS = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS
    PASS += ok
    print(f"  [{'OK' if ok else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))
    if not ok:
        sys.exit(f"FAILED: {name}")


class StubM1:
    """Plays M1: decompose answers fixed; drafts pop from a queue; prompts recorded."""

    def __init__(self, drafts: list[str]) -> None:
        self.drafts = list(drafts)
        self.prompts: list[str] = []

    def build_prompt(self, instruction: str, context: str = "") -> str:
        return f"{context}\n\nPergunta: {instruction}"

    def generate(self, prompt: str, max_new_tokens: int = 0, **kw) -> str:
        self.prompts.append(prompt)
        if "subperguntas" in prompt:
            return "Qual é a porta do Delegator?\nQuem comanda o Império?"
        return self.drafts.pop(0) if self.drafts else "…"


class StubM2:
    def solve(self, query: str, max_new_tokens: int = 0) -> str:
        return "Pelas regras: 4*3+4 = 16. \\boxed{16}"


def fabric(tmp: Path) -> MemoryFabric:
    return MemoryFabric(ICEConfig(use_gateway=False, graphiti_url="http://127.0.0.1:1",
                                  letta_url="http://127.0.0.1:1", delegator_url=""),
                        beliefs_path=tmp / "b.json", episodes_path=tmp / "e.jsonl")


tmp = Path(tempfile.mkdtemp(prefix="ada_exec_"))
try:
    # ── critic unit tests ────────────────────────────────────────────
    r = critic.review("A porta do Delegator é 1337.", ["qual a porta?", "porta 4827"])
    check("critic catches invented number", not r["ok"] and "1337" in r["ungrounded"])
    r = critic.review("A porta do Delegator é 4827.", ["qual a porta?", "porta 4827"])
    check("critic passes grounded number", r["ok"])
    r = critic.review("Use result.get() para isso.", ["a API é aether.bind e unwrap"])
    check("critic catches invented identifier", not r["ok"])
    r = critic.review("Use aether.bind('norte').", ["a função é aether.bind"])
    check("critic passes grounded identifier", r["ok"])

    # ── fato flow: grounded answer survives ──────────────────────────
    fab = fabric(tmp)
    fab.learn("O Delegator imperial opera na porta 4827.")
    m1 = StubM1(drafts=["O Delegator opera na porta 4827."])
    dl = Deliberator(SimpleNamespace(m1=m1, m2=StubM2(), memory=fab))
    d = dl.start("Qual é a porta onde o Delegator imperial opera?")
    check("fato strategy selected", d.strategy == "fato", d.strategy)
    dl.run_all(d)
    check("evidence recalled", any("4827" in e for e in d.state["evidence"]))
    check("critique ok (grounded)", d.state["critique"]["ok"] is True)
    check("final grounded answer", "4827" in d.state["final"])
    check("confidence reported", d.state["confidence"] is not None)

    # ── confabulation → stricter retry fixes it ──────────────────────
    m1 = StubM1(drafts=["A porta é 1337.", "A porta é 4827."])   # bad, then grounded
    dl2 = Deliberator(SimpleNamespace(m1=m1, m2=StubM2(), memory=fab))
    d = dl2.run_all(dl2.start("Qual é a porta do Delegator?"))
    check("retry was stricter", any("NUNCA invente" in p for p in m1.prompts))
    check("retry recovers grounding", d.state["critique"]["ok"] and "4827" in d.state["final"],
          d.state["final"][:60])

    # ── persistent confabulation → forced honest abstain ─────────────
    m1 = StubM1(drafts=["A porta é 1337.", "Com certeza é 9999."])
    dl3 = Deliberator(SimpleNamespace(m1=m1, m2=StubM2(), memory=fab))
    d = dl3.run_all(dl3.start("Qual é a porta do Delegator?"))
    check("forced abstain on persistent confabulation",
          "Não sei" in d.state["final"], d.state["final"][:60])

    # ── calculo flow: copy doctrine through deliberation ─────────────
    fab.learn("O operador estrela é definido como: a STAR b = (a*b)+a.")
    m1 = StubM1(drafts=["Vou calcular com a definição."])
    dl4 = Deliberator(SimpleNamespace(m1=m1, m2=StubM2(), memory=fab))
    d = dl4.start("Quanto é, calcule: 4 estrela 3?")
    check("calculo strategy selected", d.strategy == "calculo", d.strategy)
    dl4.run_all(d)
    check("M2 got the recalled rule", d.state["m2_solution"] is not None)
    check("exact result copied", d.state["final"].rstrip().endswith("16"),
          d.state["final"][-30:])

    # ── investigar: decompose + aggregated recall ────────────────────
    fab.learn("O comandante do Império se chama Samael.")
    m1 = StubM1(drafts=["Samael comanda o Império usando a porta 4827."])
    dl5 = Deliberator(SimpleNamespace(m1=m1, m2=StubM2(), memory=fab))
    d = dl5.start("Explique por que o Império funciona: analise comando e portas.")
    check("investigar strategy selected", d.strategy == "investigar", d.strategy)
    dl5.run_all(d)
    check("decomposed into subqueries", len(d.state["subqueries"]) == 2)
    ev = " ".join(d.state["evidence"])
    check("recall aggregates across subqueries", "Samael" in ev and "4827" in ev)
    check("multi-symbol draft fully grounded", d.state["critique"]["ok"] is True)

    # ── manual thinking: edit a step, later steps use the correction ──
    m1 = StubM1(drafts=["O céu imperial é roxo."])
    dl6 = Deliberator(SimpleNamespace(m1=m1, m2=StubM2(), memory=fab))
    d = dl6.start("Qual é a cor do céu imperial?")
    dl6.run_next(d)                                   # recall (finds nothing useful)
    dl6.apply_edit(d, 0, "- O céu imperial é roxo.")  # commander corrects the evidence
    check("edit recorded", d.steps[0].status == "edited" and bool(d.state["edits"]))
    dl6.run_all(d)
    check("draft saw the corrected evidence", "roxo" in m1.prompts[-1])
    check("final uses correction", "roxo" in d.state["final"])

    # ── abstain on empty memory ──────────────────────────────────────
    fab2 = fabric(tmp / "empty")
    m1 = StubM1(drafts=["Não sei — não tenho essa informação."])
    dl7 = Deliberator(SimpleNamespace(m1=m1, m2=StubM2(), memory=fab2))
    d = dl7.run_all(dl7.start("Qual é o aniversário do comandante?"))
    check("empty-memory abstain", "Não sei" in d.state["final"])
    check("abstain instruction was in prompt", "nada relevante" in m1.prompts[-1])

    print(f"\nALL {PASS} CHECKS PASSED")
finally:
    shutil.rmtree(tmp, ignore_errors=True)
