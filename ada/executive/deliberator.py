"""ADA — the deliberative executive (MIND.md §F): System 2 in the prefrontal cortex.

Runs a STEPPABLE deliberation over the frozen primitives — pause after any step,
inspect it, correct it (manual thinking mode), continue:

    decompose  M1 lists the sub-questions the query needs
    recall     hybrid belief recall for the query + sub-questions (evidence)
    solve      M2 computes, with recalled rules prepended (Gf over Gc)
    draft      M1 writes a grounded draft from the evidence
    critique   mechanical symbol-grounding check → stricter re-draft → abstain
    assemble   copy exact symbols (copy doctrine); the draft becomes the answer

Reasoning is DATA: which ops run, in what order, is the selected Strategy —
teachable at runtime, zero retraining. The executive itself is frozen machinery.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ada.executive import critic
from ada.executive.strategy import StrategyRegistry
from ada.ice.belief_store import confidence_word
from ada.orchestrator.assembler import TokenAssembler
from ada.skills.executor import _exact_span

STRATEGIES_DIR = Path(__file__).resolve().parent / "strategies"

_ABSTAIN_NOTE = ("Se a informação necessária não estiver nas evidências nem for de "
                 "conhecimento comum, diga honestamente que não sabe e peça para ser "
                 "ensinada. Nunca invente.")


@dataclass
class Step:
    op: str
    note: str
    status: str = "pending"      # pending | done | edited
    output: Any = None

    def view(self) -> dict:
        return {"op": self.op, "note": self.note, "status": self.status,
                "output": self.output}


@dataclass
class Deliberation:
    query: str
    strategy: str
    steps: list[Step]
    tid: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    cursor: int = 0
    done: bool = False
    state: dict = field(default_factory=lambda: {
        "subqueries": [], "evidence": [], "evidence_conf": [], "evidence_ids": [],
        "m2_solution": None, "draft": "", "critique": None, "final": "",
        "confidence": None, "edits": []})

    def view(self) -> dict:
        return {"tid": self.tid, "query": self.query, "strategy": self.strategy,
                "cursor": self.cursor, "done": self.done,
                "steps": [s.view() for s in self.steps],
                "final": self.state["final"], "confidence": self.state["confidence"],
                "edits": self.state["edits"]}


class Deliberator:
    def __init__(self, pipeline, strategies_dir: str | Path = STRATEGIES_DIR,
                 embed_fn=None, reranker=None) -> None:
        self.p = pipeline                      # m1, m2, memory (the frozen primitives)
        self.assembler = TokenAssembler(pipeline.m1)
        self.registry = StrategyRegistry.from_dir(strategies_dir, embed_fn)
        self.reranker = reranker               # optional retrieve-then-rerank (opt-in)

    # ── lifecycle ────────────────────────────────────────────────────
    def start(self, query: str) -> Deliberation:
        strategy, _ = self.registry.select(query)
        steps = [Step(op=s["op"], note=s.get("note", s["op"])) for s in strategy.steps]
        return Deliberation(query=query, strategy=strategy.name, steps=steps)

    def run_next(self, d: Deliberation) -> Deliberation:
        if d.done:
            return d
        step = d.steps[d.cursor]
        getattr(self, f"_op_{step.op}")(d, step)
        if step.status == "pending":
            step.status = "done"
        d.cursor += 1
        if d.cursor >= len(d.steps):
            d.done = True
        return d

    def run_all(self, d: Deliberation) -> Deliberation:
        while not d.done:
            self.run_next(d)
        return d

    def apply_edit(self, d: Deliberation, index: int, new_output: str) -> Deliberation:
        """Manual thinking: correct an executed step; later steps use the correction."""
        step = d.steps[index]
        if step.op == "recall":
            lines = [ln.lstrip("- ").strip() for ln in new_output.splitlines() if ln.strip()]
            d.state["evidence"] = lines
            d.state["evidence_conf"] = [0.98] * len(lines)   # commander-corrected
            step.output = lines
        elif step.op == "draft":
            d.state["draft"] = new_output.strip()
            step.output = d.state["draft"]
        else:
            return d
        step.status = "edited"
        d.state["edits"].append({"index": index, "op": step.op})
        return d

    # ── ops ──────────────────────────────────────────────────────────
    def _op_decompose(self, d: Deliberation, step: Step) -> None:
        prompt = self.p.m1.build_prompt(
            f"Para responder à pergunta abaixo, liste até 3 subperguntas necessárias, "
            f"uma por linha, sem numeração e sem explicações.\n\nPergunta: {d.query}")
        raw = self.p.m1.generate(prompt, max_new_tokens=96)
        subs = [ln.strip("-•* \t") for ln in raw.splitlines() if ln.strip()][:3]
        d.state["subqueries"] = subs
        step.output = subs

    def _op_recall(self, d: Deliberation, step: Step) -> None:
        overfetch = 12 if self.reranker else 4   # retrieve-then-rerank: cast wider
        seen, evid, confs, ids = set(), [], [], []
        for q in [d.query] + d.state["subqueries"]:
            for b in self.p.memory.beliefs.search(q, top_k=overfetch):
                if b["id"] not in seen:
                    seen.add(b["id"])
                    evid.append(b["text"])
                    confs.append(b["confidence"])
                    ids.append(b["id"])
        if self.reranker and len(evid) > 4:      # cross-scorer reorders; top slice wins
            order = self.reranker.rerank(d.query, evid, top_k=6)
            evid = [evid[i] for i in order]
            confs = [confs[i] for i in order]
            ids = [ids[i] for i in order]
        d.state["evidence"], d.state["evidence_conf"] = evid, confs
        d.state["evidence_ids"] = ids
        step.output = [f"{t}  (confiança: {confidence_word(c)})"
                       for t, c in zip(evid, confs)]

    def _op_solve(self, d: Deliberation, step: Step) -> None:
        rules = "\n".join(d.state["evidence"])
        q = f"{rules}\n{d.query}" if rules else d.query
        d.state["m2_solution"] = self.p.m2.solve(q, max_new_tokens=512)
        step.output = d.state["m2_solution"][:400]

    def _evidence_block(self, d: Deliberation) -> str:
        if not d.state["evidence"]:
            return f"=== ICE: nada relevante recuperado ===\n{_ABSTAIN_NOTE}"
        body = "\n".join(f"- {t}  (confiança: {confidence_word(c)})"
                         for t, c in zip(d.state["evidence"], d.state["evidence_conf"]))
        return (f"=== CONHECIMENTO RECUPERADO (ICE) ===\n{body}\n"
                f"=====================================\n{_ABSTAIN_NOTE}")

    def _op_draft(self, d: Deliberation, step: Step, stricter: bool = False) -> None:
        block = self._evidence_block(d) + (critic.STRICTER if stricter else "")
        prompt = self.p.m1.build_prompt(d.query, block)
        d.state["draft"] = self.p.m1.generate(prompt, max_new_tokens=224).strip()
        step.output = d.state["draft"]

    def _op_critique(self, d: Deliberation, step: Step) -> None:
        sources = [d.query] + d.state["evidence"] + [d.state["m2_solution"] or ""]
        report = critic.review(d.state["draft"], sources)
        if not report["ok"]:   # one stricter retry, then forced honesty
            self._op_draft(d, step, stricter=True)
            retry = critic.review(d.state["draft"], sources)
            if not retry["ok"]:
                d.state["draft"] = critic.ABSTAIN
            report = {"ok": retry["ok"], "ungrounded_first_pass": report["ungrounded"],
                      "after_retry": "grounded" if retry["ok"] else "forced abstain"}
        d.state["critique"] = report
        step.output = report

    def _op_assemble(self, d: Deliberation, step: Step) -> None:
        if d.state["m2_solution"]:
            prompt = self.p.m1.build_prompt(d.query, self._evidence_block(d))
            d.state["final"] = self.assembler.assemble_deterministic(
                prompt, _exact_span(d.state["m2_solution"]), max_new_tokens=192)
        else:
            d.state["final"] = d.state["draft"]
        d.state["confidence"] = (round(max(d.state["evidence_conf"]), 2)
                                 if d.state["evidence_conf"] else None)
        step.output = d.state["final"]
