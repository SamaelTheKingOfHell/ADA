"""ADA Console — the brain wrapper the dashboard talks to.

Exposes ADA's internals so you can *watch her think* and *teach her like a child*:

  status()        — component + ICE health (no GPU; instant)
  teach(text)     — write a fact/procedure to ICE, verbatim, recallable NOW (no GPU)
  memory()        — everything she has been taught (no GPU)
  chat(text)      — run the real pipeline and return the answer + a full brain TRACE
                    (recipe scores, ICE recall, M2 solution, the copied span). Lazy-loads
                    the frozen core on first call.

COMPARTMENTALIZED: only ADA's own components (ICE :8004, its passage store). Never the
Empire's shared hive mind (asserts use_gateway == false).
"""

from __future__ import annotations

from ada.config import ADAConfig
from ada.ice.memory_fabric import MemoryFabric


class Brain:
    def __init__(self, config_path: str = "ada.json", weights_dir: str = "models/pm-int") -> None:
        self.cfg = ADAConfig.load(config_path)
        assert not self.cfg.ice.use_gateway, "COMPARTMENTALIZATION: ADA must not use the gateway"
        self.weights_dir = weights_dir
        self._mem = MemoryFabric(self.cfg.ice)   # light: teach / memory / health (no GPU)
        self._orch = None                         # heavy: lazy-loaded on first chat

    # ── light paths (no GPU) ─────────────────────────────────────────
    def status(self) -> dict:
        passages = self._mem.passages.all()
        subjects: dict[str, int] = {}
        for r in passages:
            subjects[r["subject"]] = subjects.get(r["subject"], 0) + 1
        return {
            "ready": self._orch is not None,
            "brain_loaded": self._orch is not None,
            "ice": self._mem.health(),
            "graphiti_url": self.cfg.ice.graphiti_url,
            "session": self.cfg.ice.session_id,
            "m1": self.cfg.specialists.m1_model,
            "m2": self.cfg.specialists.m2_model,
            "memory_items": len(passages),
            "subjects": subjects,
        }

    def teach(self, text: str, kind: str = "auto", subject: str = "taught") -> dict:
        text = (text or "").strip()
        if not text:
            return {"stored": False, "error": "empty"}
        res = self._mem.learn(text, kind=kind, subject=subject)
        res["echo"] = text
        return res

    def memory(self, query: str = "", limit: int = 200) -> dict:
        if query.strip():
            hits = self._mem.passages.search(query, top_k=limit)
            return {"query": query, "items": [{"subject": "", "text": t} for t in hits]}
        rows = self._mem.passages.all()[-limit:]
        return {"query": "", "items": rows}

    # ── heavy path (GPU) ─────────────────────────────────────────────
    def _ensure(self):
        if self._orch is None:
            from ada.skills.orchestrator import RecipeOrchestrator
            self._orch = RecipeOrchestrator.from_config(self.cfg, weights_dir=self.weights_dir)
        return self._orch

    def chat(self, text: str, max_new_tokens: int = 256) -> dict:
        orch = self._ensure()
        reg = orch.registry
        # every recipe's semantic score — the routing decision, made visible
        q = reg.embed([text])
        import torch.nn.functional as F
        scores = sorted(
            ([r.name, round(float(F.cosine_similarity(q, e, dim=-1)), 3)]
             for r, e in zip(reg.recipes, reg._embs)),
            key=lambda x: x[1], reverse=True)
        recipe, score = reg.select(text)

        trace: dict = {}
        out = orch.executor.run(text, recipe, max_new_tokens=max_new_tokens, trace=trace)
        ice = trace.get("knowledge") or ""
        ice_lines = [ln[2:] for ln in ice.splitlines() if ln.startswith("- ")]
        return {
            "answer": out["answer"],
            "trace": {
                "skill": recipe.name,
                "skill_score": round(score, 3),
                "all_scores": scores,
                "plan": recipe.plan,
                "used_ice": bool(ice),
                "ice_recall": ice_lines,
                "used_m2": out["used_m2"],
                "m2_solution": (trace.get("m2_solution") or "")[:400],
                "copied_span": trace.get("copied_span"),
            },
        }
