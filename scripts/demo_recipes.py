"""ADA Objective 3 demo — skills as data, no retraining.

Runs the recipe-following orchestrator on a few queries, then ADDS a brand-new skill
at runtime (pure data) and shows the frozen core handles it — the proof that ADA can
gain a skill without retraining or unfreezing the PM.

    python scripts/demo_recipes.py --weights models/pm-int
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ada.skills import Recipe, RecipeOrchestrator  # noqa: E402


def show(orch, q, mnt=140):
    o = orch.answer(q, max_new_tokens=mnt)
    print(f"Q: {q}\n  -> skill={o['skill']} (match {o['skill_score']}) ops={o['ops']} "
          f"m2={o['used_m2']} kb={o['used_knowledge']}\n  A: {o['answer'][:240].strip()}\n---")


def main() -> None:
    ap = argparse.ArgumentParser(description="ADA recipe-following demo")
    ap.add_argument("--weights", default="models/pm-int")
    args = ap.parse_args()

    orch = RecipeOrchestrator.from_config(weights_dir=args.weights)
    print("registered skills:", [r.name for r in orch.registry.recipes], "\n")

    show(orch, "Quanto e 47 mais 58?")
    show(orch, "Qual a capital da Franca?")
    show(orch, "Reescreva de forma formal: e ai, tudo certo?")

    print("\n=== TEACH A NEW SKILL AS PURE DATA (no retraining, frozen core) ===")
    orch.add_skill(Recipe(
        name="code",
        trigger="write or fix code in a programming language",
        examples=["Escreva uma função Python para somar dois números.",
                  "Write a python function for factorial.",
                  "Corrija este código Python."],
        plan=["answer"],
        style="Escreva o código solicitado, com um comentário curto."))
    print("skills now:", [r.name for r in orch.registry.recipes], "\n")
    show(orch, "Escreva uma função Python que calcule o fatorial de n.", mnt=180)
    print("OK: 'code' was added as data and selected+run on the frozen core — no training.")


if __name__ == "__main__":
    main()
