"""ADA Console — the brain wrapper the dashboard talks to.

Exposes ADA's internals so you can *watch her think* and *teach her like a child*:

  status()            — components, ICE health, belief/episode counts (no GPU)
  teach(text)         — explicit lesson → CORE layer, write-verified (no GPU)
  memory()            — her beliefs (confidence, layer, conflicts) (no GPU)
  episodes()          — her autobiography (no GPU)
  set_experience(on)  — Layer 2 sandbox toggle (A/B: baby vs experiential ADA)
  wipe_experience()   — archive Layer 2 (never deletes)
  chat(text)          — the real pipeline + full brain TRACE; afterwards she OBSERVES
                        the exchange (episode + self-distilled experience beliefs).

COMPARTMENTALIZED: only ADA's own components. Never the Empire's hive mind.
"""

from __future__ import annotations

import threading
import time

from ada.config import ADAConfig
from ada.ice.memory_fabric import MemoryFabric


class Brain:
    def __init__(self, config_path: str = "ada.json", weights_dir: str = "models/pm-int") -> None:
        self.cfg = ADAConfig.load(config_path)
        assert not self.cfg.ice.use_gateway, "COMPARTMENTALIZATION: ADA must not use the gateway"
        self.weights_dir = weights_dir
        self._mem = MemoryFabric(self.cfg.ice)   # light: teach / memory / health (no GPU)
        self._orch = None                         # heavy: lazy-loaded on first chat
        self._load_lock = threading.Lock()
        self._wake_thread = None
        self._power_state = "sleeping"
        self._power_detail = "Brain is sleeping"
        self._power_error = None
        self._power_started_at = None

    # ── light paths (no GPU) ─────────────────────────────────────────
    def status(self) -> dict:
        h = self._mem.health()
        return {
            "ready": self._orch is not None,
            "brain_loaded": self._orch is not None,
            "ice": {k: h[k] for k in ("gateway", "graphiti", "letta")},
            "beliefs": h["beliefs"],
            "episodes": h["episodes"],
            "experience_enabled": h["experience_enabled"],
            "graphiti_url": self.cfg.ice.graphiti_url,
            "session": self.cfg.ice.session_id,
            "m1": self.cfg.specialists.m1_model,
            "m2": self.cfg.specialists.m2_model,
            "memory_items": h["beliefs"]["total"],
            "power": self._power_status(),
        }

    def teach(self, text: str, kind: str = "auto", subject: str = "taught",
              asr_confidence: float | None = None) -> dict:
        text = (text or "").strip()
        if not text:
            return {"stored": False, "error": "empty"}
        res = self._mem.learn(text, kind=kind, subject=subject,
                              asr_confidence=asr_confidence)
        res["echo"] = text
        return res

    def hear(self, audio_bytes: bytes) -> dict:
        """M4 — her own ears (local, offline ASR). Returns transcript + confidence;
        the console then routes it as chat/teach input, confidence attached."""
        if getattr(self, "_ears", None) is None:
            from ada.senses import Ears
            self._ears = Ears()
        return self._ears.transcribe(audio_bytes)

    def memory(self, query: str = "", limit: int = 200) -> dict:
        if query.strip():
            items = self._mem.beliefs.search(query, top_k=limit)
        else:
            items = sorted(self._mem.beliefs.all(), key=lambda b: b["first_seen"])[-limit:]
        return {"query": query, "items": [
            {"text": b["text"], "subject": b.get("subject", ""), "layer": b["layer"],
             "kind": b["kind"], "source": b["source"],
             "confidence": round(b["confidence"], 2),
             "conflicts": len(b.get("contradicts", []))}
            for b in items]}

    def episodes(self, limit: int = 50) -> dict:
        return {"items": self._mem.episodes.recent(limit),
                "experience_enabled": self._mem.experience_enabled}

    def set_experience(self, enabled: bool) -> dict:
        self._mem.experience_enabled = bool(enabled)
        return {"experience_enabled": self._mem.experience_enabled}

    def wipe_experience(self) -> dict:
        return self._mem.wipe_experience()

    def power(self, on: bool) -> dict:
        """Explicit on/off for the heavy core (M1+M2 in VRAM). Off drops the
        loaded pipeline and frees the GPU; memory/teach keep working, and the
        next chat (or power on) wakes her again."""
        if on:
            self._ensure()
        else:
            with self._load_lock:
                self._orch = None
                self._delib = None
                self._think = {}
                self._ears = None
                self._set_power_state("sleeping", "VRAM released")
                import gc
                gc.collect()
                try:
                    import torch
                    torch.cuda.empty_cache()
                except Exception:
                    pass
        return {
            "brain_loaded": self._orch is not None,
            "power": self._power_status(),
        }

    def wake_async(self) -> dict:
        """Start model loading in the background and return the current phase.

        ```python
        status = brain.wake_async()
        ```
        """
        if self._orch is not None:
            self._set_power_state("ready", "Brain is live")
            return self._power_status()
        if self._wake_thread is not None and self._wake_thread.is_alive():
            return self._power_status()
        self._set_power_state("starting", "Preparing CUDA runtime")
        self._wake_thread = threading.Thread(
            target=self._wake_worker,
            name="ada-brain-wake",
            daemon=True,
        )
        self._wake_thread.start()
        return self._power_status()

    # ── heavy path (GPU) ─────────────────────────────────────────────
    def _ensure(self):
        if self._orch is None:
            with self._load_lock:
                if self._orch is None:
                    self._set_power_state("starting", "Preparing CUDA runtime")
                    try:
                        from ada.skills.orchestrator import RecipeOrchestrator
                        self._orch = RecipeOrchestrator.from_config(
                            self.cfg,
                            weights_dir=self.weights_dir,
                            progress_callback=self._set_power_state,
                        )
                        self._orch.p.memory = self._mem
                        self._orch.executor.p.memory = self._mem
                        self._set_power_state("ready", "Brain is live")
                    except Exception as exc:
                        self._set_power_state(
                            "error", f"{type(exc).__name__}: {exc}"
                        )
                        raise
        return self._orch

    def _wake_worker(self) -> None:
        try:
            self._ensure()
        except Exception:
            pass

    def _set_power_state(self, state: str, detail: str) -> None:
        self._power_state = state
        self._power_detail = detail
        if state == "starting" and self._power_started_at is None:
            self._power_started_at = time.time()
        if state == "error":
            self._power_error = detail
        elif state in ("ready", "sleeping"):
            self._power_error = None
            if state == "sleeping":
                self._power_started_at = None

    def _power_status(self) -> dict:
        result = {
            "state": self._power_state,
            "detail": self._power_detail,
            "started_at": self._power_started_at,
            "error": self._power_error,
        }
        if self._orch is not None:
            result["placement"] = {
                "m1": self._orch.p.m1.placement_report(),
                "m2": self._orch.p.m2.placement_report(),
            }
            try:
                import torch
                from ada.specialists.placement import device_memory_info

                free, total = torch.cuda.mem_get_info(0)
                device_free, device_total = device_memory_info(0)
                result["vram"] = {
                    "allocated_gb": round(
                        torch.cuda.memory_allocated(0) / 1024 ** 3, 2
                    ),
                    "reserved_gb": round(
                        torch.cuda.memory_reserved(0) / 1024 ** 3, 2
                    ),
                    "free_gb": round(free / 1024 ** 3, 2),
                    "total_gb": round(total / 1024 ** 3, 2),
                    "device_used_gb": round(
                        (device_total - device_free) / 1024 ** 3, 2
                    ),
                    "device_free_gb": round(device_free / 1024 ** 3, 2),
                    "cap_gb": self.cfg.runtime.max_vram_gb,
                }
            except Exception:
                pass
        return result

    def _ensure_deliberator(self):
        if getattr(self, "_delib", None) is None:
            from pathlib import Path
            from ada.executive import Deliberator
            from ada.ice.reranker import GatewayReranker, LocalReranker
            # retrieve-then-rerank: prefer the LOCAL nemotron reranker (private, no
            # gateway); gateway scoring only if the local model isn't downloaded
            rr = (LocalReranker() if Path("models/reranker-vl-1b").exists()
                  else GatewayReranker())
            self._delib = Deliberator(self._ensure().p, reranker=rr)
            self._think: dict[str, object] = {}
        return self._delib

    # ── manual thinking mode (MIND.md §F) ────────────────────────────
    def think_start(self, text: str) -> dict:
        dl = self._ensure_deliberator()
        d = dl.start(text.strip())
        self._think[d.tid] = d
        return d.view()

    def think_step(self, tid: str) -> dict:
        dl = self._ensure_deliberator()
        d = self._think.get(tid)
        if d is None:
            return {"error": "unknown deliberation"}
        dl.run_next(d)
        if d.done:   # she observes the deliberation; corrections are feedback
            self._mem.observe(
                who="commander", said=d.query, my_answer=d.state["final"],
                skill=f"think:{d.strategy}", my_confidence=d.state["confidence"])
            if d.state["edits"]:
                self._mem.episodes.record(
                    who="commander", said=f"[manual thinking: corrigiu "
                    f"{len(d.state['edits'])} passo(s) em '{d.query[:60]}']",
                    feedback="step-correction", skill=f"think:{d.strategy}")
        return d.view()

    def think_edit(self, tid: str, index: int, output: str) -> dict:
        dl = self._ensure_deliberator()
        d = self._think.get(tid)
        if d is None:
            return {"error": "unknown deliberation"}
        dl.apply_edit(d, int(index), output)
        return d.view()

    def route(self, text: str) -> dict:
        """Light probe: the routing decision only — no generation, no episode written."""
        reg = self._ensure().registry
        scores = [[n, round(s, 3)] for n, s in reg.scores(text)]
        recipe, score = reg.select(text)
        return {"selected": recipe.name, "score": round(score, 3),
                "plan": recipe.plan, "all_scores": scores,
                "fallback": recipe.name != scores[0][0]}

    def chat(self, text: str, max_new_tokens: int = 256) -> dict:
        orch = self._ensure()
        reg = orch.registry
        # every recipe's semantic score — the routing decision, made visible
        scores = [[n, round(s, 3)] for n, s in reg.scores(text)]
        recipe, score = reg.select(text)

        trace: dict = {}
        out = orch.executor.run(text, recipe, max_new_tokens=max_new_tokens, trace=trace)
        ice = trace.get("knowledge") or ""
        ice_lines = [ln[2:] for ln in ice.splitlines() if ln.startswith("- ")]

        # recall confidence = strongest belief she used (None if no recall)
        used = [b for b in self._mem.beliefs.all()
                if b["id"] in self._mem._last_recall_ids]
        conf = round(max((b["confidence"] for b in used), default=0.0), 2) if used else None

        # curiosity loop (MIND.md §B): was this turn the answer to a question SHE
        # asked? A non-question reply right after her ask is captured high-value.
        from ada.ice.episodes import Distiller
        answered = bool(getattr(self, "_pending_ask", None)) \
            and not Distiller.is_question(text)

        # she OBSERVES the exchange — the self-actualizing Layer-2 loop
        obs = self._mem.observe(who="commander", said=text, my_answer=out["answer"],
                                skill=recipe.name, my_confidence=conf,
                                answered_my_question=answered)

        # did she just ask? — the executor's deterministic gate, or judged by HER
        # OWN answer (an honest "não sei" + a question back); never by recall
        # strength — recalled-but-irrelevant beliefs must not mask curiosity.
        # Next non-question turn is her answer.
        import re
        asked = bool(re.search(r"n[aã]o sei|ainda n[aã]o|me ensin|pode me ensinar"
                               r"|me explic|me cont[ae]", out["answer"], re.IGNORECASE))
        curious = bool(out.get("curious")) or (
            Distiller.is_question(text) and "?" in out["answer"] and asked)
        self._pending_ask = {"query": text} if curious else None

        return {
            "answer": out["answer"],
            "trace": {
                "skill": recipe.name,
                "skill_score": round(score, 3),
                "all_scores": scores,
                "plan": recipe.plan,
                "used_ice": bool(ice_lines),
                "ice_recall": ice_lines,
                "recall_confidence": conf,
                "used_m2": out["used_m2"],
                "m2_solution": (trace.get("m2_solution") or "")[:400],
                "copied_span": trace.get("copied_span"),
                "curious": curious,
                "observed": {"distilled": obs["distilled"], "feedback": obs["feedback"],
                             "answered_my_question": answered,
                             "experience_enabled": obs["experience_enabled"]},
            },
        }
