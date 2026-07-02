"""ADA — the end-to-end engine.

Wires the full flow (ARCHITECTURE.md §4):

    query → M1.encode → TM1 → shared tokens
          → PM (route + recall gate + ice query)
          → [M2 logic] / [ICE recall text]
          → PM.synthesize (assemble instruction tokens)
          → TM1.decode (soft prompts) → M1 generates final PT-BR text

Components are injected (testable). ``from_config`` builds/loads them (heavy).

HONESTY NOTE: the structure runs with random-init adapters/PM, but the output is
meaningful only after Phases 1–3 train TM1, TM2 and the PM. Until then this is a
wired skeleton, not a working model — by design (no fabricated competence).
"""

from __future__ import annotations

from contextlib import contextmanager

import torch

from ada.config import ADAConfig, ROUTE_LABELS


class ADAPipeline:
    def __init__(self, m1, m2, tm1, tm2, pm, memory, config: ADAConfig,
                 recall_threshold: float = 0.5) -> None:
        self.m1 = m1
        self.m2 = m2
        self.tm1 = tm1
        self.tm2 = tm2
        self.pm = pm
        self.memory = memory
        self.config = config
        self.recall_threshold = recall_threshold
        self.device = config.runtime.device

    # ── ZeroGPU lease (no-op off the Space) ──────────────────────────
    def to(self, device: str) -> "ADAPipeline":
        """Move every module to ``device`` and update the recorded device so the
        specialists tokenize and generate on the right one. Additive — unused on
        the local body, where the pipeline is already resident on its device."""
        for spec in (self.m1, self.m2):
            spec.model.to(device)
            spec.device = device
        for mod in (self.tm1, self.tm2, self.pm):
            mod.to(device)
        self.device = device
        return self

    @contextmanager
    def gpu_lease(self):
        """On ZeroGPU: pull the whole pipeline onto the leased GPU for the call,
        release it back to CPU after so ZeroGPU can reclaim it. No-op everywhere
        else — off the Space the pipeline is already resident on its device, so
        local behaviour is unchanged."""
        from ada.zerogpu import ON_ZEROGPU
        if not ON_ZEROGPU:
            yield
            return
        self.to("cuda")
        try:
            yield
        finally:
            self.to("cpu")
            import gc
            gc.collect()
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    # ── construction ─────────────────────────────────────────────────
    @classmethod
    def from_config(cls, config: ADAConfig | None = None,
                    weights_dir: str | None = None,
                    progress_callback=None) -> "ADAPipeline":
        """Build the full pipeline. Loads frozen specialists + (optional) trained
        adapter/PM weights. Imports are local to keep heavy deps lazy."""
        from ada.adapters import TranslationAdapter
        from ada.ice import MemoryFabric
        from ada.orchestrator import PM
        from ada.specialists import M1LanguageSpecialist, M2LogicSpecialist

        cfg = config or ADAConfig.default()
        from ada.zerogpu import ON_ZEROGPU
        if cfg.runtime.device == "cuda" and not torch.cuda.is_available():
            if ON_ZEROGPU:
                # ZeroGPU: no GPU at load time — it's leased per call. Hold the
                # weights resident on CPU but KEEP bf16: every matmul runs inside
                # a gpu_lease() (on the leased GPU), so the pathological CPU bf16
                # path is never hit. The lease moves the pipeline to cuda per call.
                print("[ADA] ZeroGPU — weights resident on CPU, GPU leased per call")
                cfg.runtime.device = "cpu"
            else:
                # CPU hosts (e.g. a sleeping HF Space tier): degrade, don't die.
                # bf16 matmuls are pathological on CPU — use fp32 there.
                print("[ADA] no CUDA — falling back to CPU/float32")
                cfg.runtime.device = "cpu"
                cfg.runtime.train_dtype = "float32"
        dtype = (
            torch.float16
            if cfg.runtime.device == "cuda" and cfg.runtime.inference_quant == "int8"
            else getattr(torch, cfg.runtime.train_dtype)
        )

        if progress_callback:
            progress_callback("loading_m1", "Loading language specialist into VRAM")
        m1 = M1LanguageSpecialist(
            cfg.specialists.m1_model,
            cfg.runtime.device,
            dtype,
            cfg.specialists.max_seq_len,
            max_vram_gb=cfg.runtime.max_vram_gb,
            vram_reserve_gb=cfg.runtime.vram_reserve_gb,
            min_ram_reserve_gb=cfg.runtime.min_ram_reserve_gb,
            inference_quant=cfg.runtime.inference_quant,
        )
        if progress_callback:
            progress_callback("loading_m2", "Loading logic specialist with safe offload")
        m2 = M2LogicSpecialist(
            cfg.specialists.m2_model,
            cfg.runtime.device,
            dtype,
            cfg.specialists.max_seq_len,
            max_vram_gb=cfg.runtime.max_vram_gb,
            vram_reserve_gb=cfg.runtime.vram_reserve_gb,
            min_ram_reserve_gb=cfg.runtime.min_ram_reserve_gb,
            inference_quant=cfg.runtime.inference_quant,
        )

        if progress_callback:
            progress_callback("loading_adapters", "Loading adapters and coordinator")
        d, k = cfg.shared.shared_dim, cfg.shared.k_tokens
        tm1 = TranslationAdapter(m1.hidden_size, d, k,
                                 specialist_input_dim=m1.hidden_size).to(cfg.runtime.device)
        tm2 = TranslationAdapter(m2.hidden_size, d, k).to(cfg.runtime.device)
        pm = PM(d, k, cfg.pm.hidden, cfg.pm.num_routes, cfg.pm.dropout).to(cfg.runtime.device)

        if weights_dir:
            cls._load_weights(weights_dir, tm1=tm1, tm2=tm2, pm=pm)
        else:
            print("[ADA] WARNING: no weights_dir — adapters/PM are random-init; "
                  "output is not yet meaningful (train Phases 1–3 first).")

        return cls(m1, m2, tm1, tm2, pm, MemoryFabric(cfg.ice), cfg)

    @staticmethod
    def _load_weights(weights_dir: str, **modules) -> None:
        from pathlib import Path
        for name, module in modules.items():
            path = Path(weights_dir) / f"{name}.pt"
            if path.exists():
                module.load_state_dict(torch.load(str(path), map_location="cpu"))
            else:
                print(f"[ADA] WARNING: missing weights {path} — {name} stays random-init.")

    # ── inference ────────────────────────────────────────────────────
    def _query_tokens(self, query: str) -> torch.Tensor:
        hidden, mask = self.m1.encode([query])
        return self.tm1.encode(hidden.float(), mask)  # (1, K, D)

    @torch.no_grad()
    def run(self, query: str, max_new_tokens: int = 256) -> dict:
        q_tokens = self._query_tokens(query)
        decision = self.pm(q_tokens)
        route_idx = int(decision["route_logits"].argmax(-1).item())
        route = ROUTE_LABELS[route_idx]
        recall_prob = float(decision["recall_prob"].item())

        specialist_tokens: list[torch.Tensor] = []
        if route in ("M2", "M1+M2"):
            m2_solution = self.m2.solve(query)                   # M2 actually computes
            m2_hidden, m2_mask = self.m2.encode([m2_solution])   # encode its SOLUTION
            specialist_tokens.append(self.tm2.encode(m2_hidden.float(), m2_mask))

        ice_context = ""
        if route == "ICE" or recall_prob >= self.recall_threshold:
            ice_context = self.memory.as_context(query)

        instruction = self.pm.synthesize(q_tokens, *specialist_tokens)  # (1, K, D)
        soft_prompts = self.tm1.decode(instruction)                     # (1, K, H)
        prompt = self.m1.build_prompt(query, ice_context)
        answer = self.m1.generate_with_prefix(soft_prompts, prompt, max_new_tokens)

        return {"answer": answer, "route": route, "recall_prob": recall_prob,
                "used_ice": bool(ice_context)}

    def predict(self, query: str, max_new_tokens: int = 256) -> str:
        return self.run(query, max_new_tokens)["answer"]
