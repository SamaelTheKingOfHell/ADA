"""ADA — Phase-1 memory tests (MIND.md). No GPU; runs against a temp store.

Covers: priors · dedup-corroboration · contradiction links (both survive, hedged) ·
whole-unit procedures · write-verify · hybrid retrieval (paraphrase + cross-language) ·
clamps (never 0/1) · episodes + distillation + correction feedback · wipe/A-B sandbox.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ada.config import ICEConfig                       # noqa: E402
from ada.ice.belief_store import BeliefStore, CMAX, CMIN  # noqa: E402
from ada.ice.memory_fabric import MemoryFabric         # noqa: E402

PASS = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS
    PASS += ok
    print(f"  [{'OK' if ok else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))
    if not ok:
        sys.exit(f"FAILED: {name}")


tmp = Path(tempfile.mkdtemp(prefix="ada_mind_"))
try:
    bs = BeliefStore(tmp / "beliefs.json")

    # 1) priors by source
    a = bs.add("A capital do Império é Aurora.", source="taught")["units"][0]
    check("taught prior 0.85", abs(a["confidence"] - 0.85) < 1e-6, str(a["confidence"]))

    # 2) dedup: same fact again MERGES and corroborates (no duplicate row)
    b = bs.add("A capital do Império é Aurora.", source="experienced",
               layer="experience")["units"][0]
    check("dedup merges", b["merged"] is True)
    check("corroboration raises confidence", b["confidence"] > 0.85, str(b["confidence"]))
    check("no duplicate row", bs.stats()["total"] == 1)

    # 3) contradiction: rival belief — both survive, linked, both weakened
    c = bs.add("A capital do Império é Nova.", source="taught")["units"][0]
    check("conflict detected", bool(c.get("conflicts")))
    rows = {r["text"]: r for r in bs.all()}
    aurora = next(r for t, r in rows.items() if "Aurora" in t)
    nova = next(r for t, r in rows.items() if "Nova" in t)
    check("both rivals survive", not aurora["archived"] and not nova["archived"])
    check("both weakened", nova["confidence"] < 0.85 and aurora["confidence"] < b["confidence"])
    check("linked both ways", nova["id"] in aurora["contradicts"]
          and aurora["id"] in nova["contradicts"])

    # 4) whole-unit procedure (no sentence splitting)
    p = bs.add("Para calcular a STAR b: primeiro multiplique a por b. Depois some a. "
               "O resultado é (a*b)+a.", kind="procedure")
    check("procedure stays whole", len(p["units"]) == 1)
    check("write-verify passed", p["verified"] is True)

    # 5) hybrid retrieval: paraphrase (no shared keywords with the stored fact)
    bs.add("O comandante do Império se chama Samael.", source="taught")
    hits = bs.search("quem manda no Império?", top_k=3)
    check("paraphrase recall (hybrid)", any("Samael" in h["text"] for h in hits),
          " | ".join(h["text"][:40] for h in hits))
    # cross-language: EN query → PT belief
    hits = bs.search("who is the commander of the Empire?", top_k=3)
    check("cross-language recall", any("Samael" in h["text"] for h in hits))

    # 6) clamps: confidence never reaches 0 or 1
    for _ in range(30):
        bs.add("O comandante do Império se chama Samael.", source="taught")
    s = next(r for r in bs.all() if "Samael" in r["text"])
    check("never certain (≤0.98)", s["confidence"] <= CMAX, str(s["confidence"]))
    bid = s["id"]
    for _ in range(30):
        bs.reinforce(bid, positive=False)
    s = next(r for r in bs.all() if "Samael" in r["text"])
    check("never zero (≥0.02)", s["confidence"] >= CMIN, str(s["confidence"]))

    # 7) fabric: episodes + distillation + correction + wipe (graph daemons not needed)
    fab = MemoryFabric(ICEConfig(use_gateway=False, graphiti_url="http://127.0.0.1:1",
                                 letta_url="http://127.0.0.1:1", delegator_url=""),
                       beliefs_path=tmp / "fb.json", episodes_path=tmp / "ep.jsonl")
    fab.learn("O operador anel é definido como: a ANEL b = (a+b)-2.")
    ctx = fab.as_context("quanto é 7 anel 5?")
    check("recall context carries the rule + hedge",
          "ANEL" in ctx and "confiança" in ctx)
    check("abstain instruction present", "não sabe" in ctx)

    obs = fab.observe("commander", "O delegador imperial roda na porta 4827.",
                      my_answer="entendido")
    check("assertion distilled into experience", any("4827" in d for d in obs["distilled"]))
    exp = [r for r in fab.beliefs.all() if r["layer"] == "experience"]
    check("experience belief at 0.60 prior", exp and abs(exp[0]["confidence"] - 0.60) < 1e-6)

    fab.as_context("qual a porta do delegador?")     # she uses the belief...
    pre = exp[0]["confidence"]
    obs = fab.observe("commander", "Não, errado. A porta é 4830.", my_answer="")
    check("correction registered", obs["feedback"] == "correction")
    post = next(r["confidence"] for r in fab.beliefs.all() if "4827" in r["text"])
    check("used belief weakened by correction", post < pre, f"{pre} -> {post}")

    # curiosity loop (MIND.md §B): empty recall asks to be taught; the answer to
    # HER question is captured at a boosted prior
    from ada.ice.episodes import Distiller
    check("casual PT interrogative detected", Distiller.is_question("o que e deus pra vc"))
    check("greeting is not a question", not Distiller.is_question("bom dia ADA"))
    ctx = fab.as_context("o que é xamanismo quântico?")
    check("empty recall asks to be taught",
          "nada relevante" in ctx and "PEÇA para ser ensinada" in ctx)
    check("recall strength tracked (empty -> None)", fab.last_recall_conf is None)
    obs = fab.observe("commander", "Deus pra mim é a consciência que organiza o caos.",
                      answered_my_question=True)
    check("answer-to-her-question feedback", obs["feedback"] == "answered-my-question")
    boosted = [r for r in fab.beliefs.all()
               if r["layer"] == "experience" and "caos" in r["text"]]
    check("captured at boosted prior 0.75",
          boosted and abs(boosted[0]["confidence"] - 0.75) < 1e-6,
          str(boosted[0]["confidence"]) if boosted else "missing")

    check("episodes recorded", fab.episodes.count() >= 2)
    w = fab.wipe_experience()
    check("wipe archives experience layer", w["archived_beliefs"] >= 1)
    check("baby ADA after wipe", fab.beliefs.stats()["experience"] == 0)
    check("core untouched by wipe", fab.beliefs.stats()["core"] >= 1)
    check("autobiography archived, not deleted",
          w["episodes_file"] and Path(w["episodes_file"]).exists())

    print(f"\nALL {PASS} CHECKS PASSED")
finally:
    shutil.rmtree(tmp, ignore_errors=True)
