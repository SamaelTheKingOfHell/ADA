"""ADA Hugging Face Space — Gradio + ZeroGPU interactive demo.

Demonstrates ADA's core architecture (*Intelligence as coordination, not scale*):
  1. Ask & Brain Trace: semantic skill routing, ICE recall, M2 logic, lossless copy-assembly
  2. Teach Manually (ICE): teach facts or whole-unit procedures at runtime (zero retraining)
  3. System-2 Deliberation: 6-step deliberative executive + mechanical symbol-grounding critic
  4. Context-Overload Simulator: selective BM25 recall vs. prompt-stuffing scaling

ZeroGPU conventions:
  - `import spaces` precedes `torch` / `transformers` / `accelerate`
  - Specialists (`M1`, `M2`) load eagerly at module scope via `.to("cuda")` in `bfloat16`
  - Gradio event handlers bind `@spaces.GPU` functions directly at module scope
  - Per-visitor ICE beliefs and episodes live in JSON-serializable `gr.State`
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

# ZeroGPU Rule 1: allocator & CUDA-init guards MUST precede spaces / torch / transformers
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("NUMBA_DISABLE_CUDA", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

_HERE = Path(__file__).resolve().parent
_CODE_ROOT = _HERE if (_HERE / "ada").is_dir() else _HERE.parent
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))

import spaces  # noqa: E402  — MUST precede torch / transformers for ZeroGPU hijack
import gradio as gr  # noqa: E402

from ada.config import ADAConfig, ICEConfig  # noqa: E402
from ada.executive import critic  # noqa: E402
from ada.ice.belief_store import confidence_word  # noqa: E402
from ada.ice.embedder import Embedder  # noqa: E402
from ada.ice.episodes import Distiller  # noqa: E402
from ada.ice.memory_fabric import MemoryFabric  # noqa: E402

NO_MODELS = os.environ.get("ADA_SPACE_NO_MODELS", "").strip() == "1"
_HF_REPO = os.environ.get("ADA_HF_REPO", "").strip()
_RECIPES_DIR = _CODE_ROOT / "ada" / "skills" / "recipes"

if _HF_REPO and not NO_MODELS:
    from huggingface_hub import snapshot_download

    print(f"[ADA Space] Downloading weights from {_HF_REPO}...")
    snapshot_download(
        _HF_REPO,
        local_dir=str(_HERE),
        allow_patterns=["models/**", "ada.json"],
    )

_SHARED_EMBEDDER = Embedder(_HERE / ".space_emb_cache.json")
_SHARED_EMBEDDER._ensure()

PIPE = None
REGISTRY = None
DELIB_STRATEGIES = None

if not NO_MODELS:
    import torch  # noqa: E402
    from ada.pipeline import ADAPipeline  # noqa: E402
    from ada.skills.executor import RecipeExecutor  # noqa: E402
    from ada.skills.registry import SkillRegistry, make_m1_embedder  # noqa: E402

    cfg_path = _HERE / "ada.json"
    if not cfg_path.exists():
        cfg_path = _CODE_ROOT / "ada.json"
    cfg = ADAConfig.load(cfg_path) if cfg_path.exists() else ADAConfig.default()

    local_m1 = _HERE / "models" / "m1-merged"
    default_m1 = str(local_m1) if local_m1.is_dir() else "Qwen/Qwen3-4B"
    cfg.specialists.m1_model = os.environ.get("ADA_M1_MODEL", default_m1)
    cfg.specialists.m2_model = os.environ.get(
        "ADA_M2_MODEL",
        cfg.specialists.m2_model or "Qwen/Qwen2.5-Math-1.5B-Instruct",
    )

    # ZeroGPU / clean full-precision GPU loading: plain .to("cuda") in bfloat16,
    # never device_map="auto" or bitsandbytes inside the ZeroGPU main process.
    cfg.runtime.device = "cuda"
    cfg.runtime.train_dtype = "bfloat16"
    cfg.runtime.inference_quant = "none"
    cfg.runtime.max_vram_gb = None

    local_weights = _HERE / "models" / "pm-int"
    weights_dir = str(local_weights) if local_weights.is_dir() else None
    PIPE = ADAPipeline.from_config(cfg, weights_dir=weights_dir)
    REGISTRY = SkillRegistry.from_dir(_RECIPES_DIR, make_m1_embedder(PIPE.m1))


def default_memory_state() -> dict[str, Any]:
    """Return a clean JSON-serializable visitor memory state."""
    return {
        "beliefs": {},
        "embeddings": {},
        "episodes": [],
        "experience_enabled": True,
    }


def _normalize_state(state: dict[str, Any] | None) -> dict[str, Any]:
    base = default_memory_state()
    if isinstance(state, dict):
        if isinstance(state.get("beliefs"), dict):
            base["beliefs"] = state["beliefs"]
        if isinstance(state.get("embeddings"), dict):
            base["embeddings"] = state["embeddings"]
        if isinstance(state.get("episodes"), list):
            base["episodes"] = state["episodes"]
        if "experience_enabled" in state:
            base["experience_enabled"] = bool(state["experience_enabled"])
    return base


@contextlib.contextmanager
def _session_fabric(state: dict[str, Any] | None):
    """Hydrate an isolated per-request MemoryFabric from JSON gr.State."""
    st = _normalize_state(state)
    with tempfile.TemporaryDirectory(prefix="ada_space_") as tmpdir:
        tmp = Path(tmpdir)
        b_path = tmp / "beliefs.json"
        emb_path = tmp / "beliefs.emb.json"
        ep_path = tmp / "episodes.jsonl"

        b_path.write_text(json.dumps(st["beliefs"], ensure_ascii=False), encoding="utf-8")
        emb_path.write_text(json.dumps(st["embeddings"]), encoding="utf-8")
        if st["episodes"]:
            ep_path.write_text(
                "\n".join(json.dumps(e, ensure_ascii=False) for e in st["episodes"]) + "\n",
                encoding="utf-8",
            )

        fab = MemoryFabric(
            ICEConfig(
                use_gateway=False,
                use_letta=False,
                graphiti_url="http://127.0.0.1:1",
                delegator_url="",
            ),
            beliefs_path=str(b_path),
            episodes_path=str(ep_path),
        )
        fab.experience_enabled = st["experience_enabled"]
        fab.beliefs.embedder._model = _SHARED_EMBEDDER._model
        fab.beliefs.embedder._unavailable = _SHARED_EMBEDDER._unavailable

        yield fab, st

        # Persist mutated state back into the returned JSON dictionary
        if b_path.exists():
            st["beliefs"] = json.loads(b_path.read_text(encoding="utf-8"))
        if emb_path.exists():
            st["embeddings"] = json.loads(emb_path.read_text(encoding="utf-8"))
        elif fab.beliefs.embedder._cache:
            st["embeddings"] = dict(fab.beliefs.embedder._cache)
        if ep_path.exists():
            st["episodes"] = [
                json.loads(ln)
                for ln in ep_path.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
        else:
            st["episodes"] = []
        st["experience_enabled"] = bool(fab.experience_enabled)


def _format_beliefs(fab: MemoryFabric, query: str = "") -> list[list[Any]]:
    rows = fab.beliefs.search(query, top_k=100) if query.strip() else sorted(
        fab.beliefs.all(), key=lambda b: b["first_seen"], reverse=True
    )
    return [
        [
            b["layer"],
            b["kind"],
            b["source"],
            round(float(b["confidence"]), 3),
            len(b.get("contradicts", [])),
            b.get("subject", ""),
            b["text"],
        ]
        for b in rows
    ]


def _format_episodes(fab: MemoryFabric, limit: int = 30) -> list[list[Any]]:
    eps = list(reversed(fab.episodes.recent(limit)))
    return [
        [
            e.get("skill", ""),
            e.get("feedback") or "",
            e.get("my_confidence"),
            e.get("said", ""),
            e.get("my_answer", "")[:160],
            ", ".join(e.get("distilled", [])),
        ]
        for e in eps
    ]


def _request_pipeline(fab: MemoryFabric) -> SimpleNamespace:
    assert PIPE is not None
    return SimpleNamespace(
        m1=PIPE.m1,
        m2=PIPE.m2,
        tm1=PIPE.tm1,
        tm2=PIPE.tm2,
        pm=PIPE.pm,
        memory=fab,
        config=PIPE.config,
        device=PIPE.device,
    )


@spaces.GPU(duration=90)
def ask_ada(
    query: str,
    max_new_tokens: int = 256,
    mem_state: dict[str, Any] | None = None,
) -> tuple[str, str, str, str, dict[str, Any]]:
    """Run ADA's modular skill routing, ICE recall, M2 logic, and copy-assembly.

    Args:
        query: User prompt in Portuguese or English.
        max_new_tokens: Maximum generation tokens for M1.
        mem_state: Per-session serialized ICE state.
    """
    q = (query or "").strip()
    state = _normalize_state(mem_state)
    if not q:
        return "Enter a prompt to query ADA.", "", "", "", state

    if PIPE is None or REGISTRY is None:
        return (
            "Model inference is disabled in local smoke mode (`ADA_SPACE_NO_MODELS=1`).",
            "Routing requires loaded specialist weights (`M1`, `M2`).",
            "Memory tab (CPU) and Overload tab (CPU) remain active.",
            "No `M2` execution in `ADA_SPACE_NO_MODELS=1` mode.",
            state,
        )

    with _session_fabric(state) as (fab, updated):
        scores = [(n, round(s, 3)) for n, s in REGISTRY.scores(q)]
        recipe, best_score = REGISTRY.select(q)

        req_pipe = _request_pipeline(fab)
        executor = RecipeExecutor(req_pipe)
        trace: dict[str, Any] = {}
        out = executor.run(q, recipe, max_new_tokens=int(max_new_tokens), trace=trace)

        used = [b for b in fab.beliefs.all() if b["id"] in fab._last_recall_ids]
        conf = round(max((b["confidence"] for b in used), default=0.0), 2) if used else None
        obs = fab.observe(
            who="visitor",
            said=q,
            my_answer=out["answer"],
            skill=recipe.name,
            my_confidence=conf,
        )

        board = "\n".join(f"- `{name}`: `{sc:.3f}`" for name, sc in scores)
        route_md = (
            f"**Selected skill:** `{recipe.name}` (score `{best_score:.3f}`)  \n"
            f"**Plan:** `{' -> '.join(recipe.plan)}`\n\n"
            f"**All recipe scores:**\n{board}"
        )

        ice_ctx = trace.get("knowledge") or ""
        ice_lines = [ln[2:] for ln in ice_ctx.splitlines() if ln.startswith("- ")]
        recall_md = (
            ("**Recalled beliefs:**\n" + "\n".join(f"- {ln}" for ln in ice_lines))
            if ice_lines
            else "*No matching ICE beliefs recalled.*"
        )
        recall_md += (
            f"\n\n**Layer-2 observation:** distilled `{len(obs['distilled'])}` item(s), "
            f"feedback=`{obs['feedback']}`, experience_enabled=`{obs['experience_enabled']}`"
        )

        if out["used_m2"]:
            m2_sol = (trace.get("m2_solution") or "")[:600]
            copied = trace.get("copied_span") or ""
            logic_md = (
                f"**M2 used:** `True`  \n"
                f"**Exact copied span:** `{copied}`\n\n"
                f"**M2 reasoning excerpt:**\n```\n{m2_sol}\n```"
            )
        else:
            logic_md = "**M2 used:** `False` (language/memory path only; M2 stayed idle)."

        return out["answer"], route_md, recall_md, logic_md, updated


def teach_memory(
    text: str,
    kind: str = "auto",
    subject: str = "taught",
    mem_state: dict[str, Any] | None = None,
) -> tuple[str, list[list[Any]], list[list[Any]], dict[str, Any]]:
    """Teach ADA a fact or whole-unit procedure directly into Core ICE memory.

    Args:
        text: Declarative fact or formula/procedure to store verbatim.
        kind: One of ``auto``, ``fact``, or ``procedure``.
        subject: Topic tag for the stored belief.
        mem_state: Per-session serialized ICE state.
    """
    cleaned = (text or "").strip()
    state = _normalize_state(mem_state)
    with _session_fabric(state) as (fab, updated):
        if not cleaned:
            return "Enter text to teach.", _format_beliefs(fab), _format_episodes(fab), updated
        res = fab.learn(cleaned, kind=kind, subject=(subject or "taught").strip() or "taught")
        units = res.get("units", [])
        conflicts = sum(len(u.get("conflicts", [])) for u in units)
        msg = (
            f"Stored `{len(units)}` unit(s) as `{res.get('kind')}` in `core` "
            f"(write-verify={'PASS' if res.get('verified') else 'MISS'}, conflicts={conflicts})."
        )
        return msg, _format_beliefs(fab), _format_episodes(fab), updated


def search_memory(
    query: str = "",
    mem_state: dict[str, Any] | None = None,
) -> tuple[list[list[Any]], list[list[Any]]]:
    """Search or browse active ICE beliefs and autobiographical episodes.

    Args:
        query: Optional search query (empty returns newest beliefs).
        mem_state: Per-session serialized ICE state.
    """
    with _session_fabric(mem_state) as (fab, _):
        return _format_beliefs(fab, query or ""), _format_episodes(fab)


def toggle_experience(
    enabled: bool,
    mem_state: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Enable or disable Layer-2 self-distilled experience (A/B sandbox toggle).

    Args:
        enabled: Whether new interactions distill Layer-2 experience beliefs.
        mem_state: Per-session serialized ICE state.
    """
    with _session_fabric(mem_state) as (fab, updated):
        fab.experience_enabled = bool(enabled)
        label = "enabled (L1 + L2)" if fab.experience_enabled else "disabled (Core L1 only)"
        return f"Layer-2 Experience is now **{label}**.", updated


def wipe_experience(
    mem_state: dict[str, Any] | None = None,
) -> tuple[str, list[list[Any]], list[list[Any]], dict[str, Any]]:
    """Archive Layer-2 experience beliefs while preserving taught Core memory.

    Args:
        mem_state: Per-session serialized ICE state.
    """
    with _session_fabric(mem_state) as (fab, updated):
        res = fab.wipe_experience()
        msg = (
            f"Archived `{res.get('archived_beliefs', 0)}` Layer-2 experience belief(s); "
            f"Core beliefs remain intact."
        )
        return msg, _format_beliefs(fab), _format_episodes(fab), updated


_PRESETS: dict[str, list[tuple[str, str, str]]] = {
    "Invented Math Operators (STAR / RING)": [
        (
            "In modular math, A STAR B = (A * B) + A.",
            "procedure",
            "math",
        ),
        (
            "In modular math, A RING B = (A + B) - 2.",
            "procedure",
            "math",
        ),
    ],
    "Novel Aether SDK": [
        (
            "Aether SDK is a Python library for invoking runes on realms. "
            "aether.bind connects to a realm and returns a Session. "
            "Session.invoke executes a rune and returns a Result. "
            "Result.unwrap returns the value and raises AetherFault on failure. "
            "Wrap invocations with session.ward.",
            "fact",
            "aether",
        ),
    ],
    "Contradiction Drill": [
        ("Araras é a cidade dos ratos.", "fact", "araras"),
        ("Araras é a cidade das árvores.", "fact", "araras"),
    ],
}


def load_preset(
    preset_name: str,
    mem_state: dict[str, Any] | None = None,
) -> tuple[str, list[list[Any]], list[list[Any]], dict[str, Any]]:
    """Seed one of ADA's built-in Study-Then-Test or contradiction presets into Core ICE.

    Args:
        preset_name: Name of the preset study pack to inject.
        mem_state: Per-session serialized ICE state.
    """
    items = _PRESETS.get(preset_name, [])
    with _session_fabric(mem_state) as (fab, updated):
        count = 0
        for text, kind, subj in items:
            res = fab.learn(text, kind=kind, subject=subj)
            count += len(res.get("units", []))
        return (
            f"Loaded preset **{preset_name}** (`{count}` unit(s) stored in `core`).",
            _format_beliefs(fab),
            _format_episodes(fab),
            updated,
        )


@spaces.GPU(duration=90)
def deliberate_ada(
    query: str,
    mem_state: dict[str, Any] | None = None,
) -> tuple[str, str, str, dict[str, Any]]:
    """Run ADA's 6-step System-2 Deliberator and mechanical symbol-grounding critic.

    Args:
        query: Question to resolve via decompose -> recall -> solve -> draft -> critique -> assemble.
        mem_state: Per-session serialized ICE state.
    """
    q = (query or "").strip()
    state = _normalize_state(mem_state)
    if not q:
        return "Enter a prompt to deliberate.", "", "", state

    if PIPE is None:
        return (
            "Model inference is disabled in local smoke mode (`ADA_SPACE_NO_MODELS=1`).",
            "Deliberation requires loaded specialist weights (`M1`, `M2`).",
            "Critic inactive without drafted output.",
            state,
        )

    from ada.executive import Deliberator

    with _session_fabric(state) as (fab, updated):
        req_pipe = _request_pipeline(fab)
        dl = Deliberator(req_pipe)
        d = dl.start(q)
        dl.run_all(d)

        fab.observe(
            who="visitor",
            said=q,
            my_answer=d.state["final"],
            skill=f"think:{d.strategy}",
            my_confidence=d.state["confidence"],
        )

        lines = [f"**Strategy:** `{d.strategy}` · **Confidence:** `{d.state['confidence']}`\n"]
        for i, step in enumerate(d.steps, 1):
            val = step.output
            if isinstance(val, list):
                body = "\n  - " + "\n  - ".join(str(x) for x in val) if val else " *(empty)*"
            elif isinstance(val, dict):
                body = f"`{json.dumps(val, ensure_ascii=False)}`"
            else:
                body = str(val or "")[:500]
            lines.append(f"### Step {i}: `{step.op}` ({step.note})\n{body}\n")

        crit = d.state.get("critique") or {}
        if crit:
            critic_md = (
                f"**Grounded:** `{crit.get('ok')}`  \n"
                f"**Checked exact symbols:** `{crit.get('checked', 'n/a')}`  \n"
                f"**Ungrounded symbols (pass 1):** `{crit.get('ungrounded_first_pass', crit.get('ungrounded', []))}`  \n"
                f"**Outcome:** `{crit.get('after_retry', 'passed' if crit.get('ok') else 'abstained')}`"
            )
        else:
            critic_md = "*Strategy bypassed draft/critique (direct `M2` copy path).*"

        return d.state["final"], "\n".join(lines), critic_md, updated


_BM25_TOK = re.compile(r"[a-z0-9]+")


def _bm25_tokens(s: str) -> list[str]:
    return _BM25_TOK.findall(s.lower())


def _bm25_top(docs: list[str], query: str, k: int) -> list[int]:
    tok = [_bm25_tokens(d) for d in docs]
    lengths = [len(t) for t in tok]
    avg = (sum(lengths) / len(lengths)) if lengths else 1.0
    tfs = [Counter(t) for t in tok]
    df: Counter[str] = Counter()
    for t in tok:
        df.update(set(t))
    n = len(docs)
    idf = {w: math.log(1.0 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
    q = _bm25_tokens(query)
    scored: list[tuple[float, int]] = []
    for i, tf in enumerate(tfs):
        s = 0.0
        dl = lengths[i] or 1
        for w in q:
            if w in tf:
                s += idf.get(w, 0.0) * tf[w] * 2.5 / (tf[w] + 1.5 * (0.25 + 0.75 * dl / avg))
        scored.append((s, i))
    scored.sort(reverse=True)
    return [i for _, i in scored[:k]]


def overload_demo(
    question: str,
    gold_facts: str,
    num_distractors: int = 200,
    top_k: int = 4,
    max_ctx_tokens: int = 6000,
) -> tuple[str, list[list[Any]]]:
    """Simulate selective BM25 external recall vs. full prompt-stuffing under distractor overload.

    Args:
        question: Target query referencing the gold facts.
        gold_facts: Supporting facts separated by newlines.
        num_distractors: Number of off-topic distractor paragraphs added to the pool.
        top_k: Number of paragraphs retrieved by ADA's sparse BM25 channel.
        max_ctx_tokens: Context budget ceiling in approximate word/subword tokens.
    """
    gold = [ln.strip() for ln in (gold_facts or "").splitlines() if ln.strip()]
    if not gold:
        gold = ["The capital of the modular realm is Aurora, founded in June 2026."]

    topics = [
        "botanical taxonomy of alpine mosses and subarctic lichens",
        "medieval maritime shipping ledgers from Baltic port towns",
        "acoustic resonance of brass valves in pipe organs",
        "sedimentary limestone strata across karst river basins",
        "historical clockmaking escapement mechanisms in eighteenth-century workshops",
    ]
    n_dist = max(0, min(int(num_distractors), 1000))
    distractors = [
        f"Distractor record {i + 1}: archival engineering notes concerning "
        f"{topics[i % len(topics)]}, catalog reference R-{1000 + i}, covering "
        f"measurement tables, maintenance schedules, calibration intervals, and "
        f"material tolerances unrelated to the target query."
        for i in range(n_dist)
    ]

    pool = gold + distractors
    top_idx = _bm25_top(pool, question or "", max(1, int(top_k)))
    retrieved = [pool[i] for i in top_idx]
    gold_set = set(gold)
    gold_recalled = sum(1 for p in retrieved if p in gold_set)

    # Approximate subword tokens (~1.35 tokens per whitespace word)
    ada_tokens = int(sum(len(p.split()) for p in retrieved) * 1.35)
    stuffed_tokens = int(sum(len(p.split()) for p in pool) * 1.35)
    window_cap = max(256, int(max_ctx_tokens))

    # Shuffled greedy window fill simulating monolith prompt stuffing
    order = sorted(range(len(pool)), key=lambda j: (j * 2654435761) % 1000)
    used = 0
    kept_gold = 0
    for j in order:
        bt = int(len(pool[j].split()) * 1.35)
        if used + bt > window_cap:
            continue
        used += bt
        if pool[j] in gold_set:
            kept_gold += 1

    summary = (
        f"**Pool size:** `{len(pool)}` paragraphs (`{len(gold)}` gold + `{n_dist}` distractors)  \n"
        f"**ADA selective BM25 top-{int(top_k)}:** `{ada_tokens}` approx. tokens injected · "
        f"gold recalled `{gold_recalled}/{len(gold)}`  \n"
        f"**Full context stuffing:** `{stuffed_tokens}` total tokens vs. `{window_cap}`-token budget · "
        f"gold surviving inside window: `{kept_gold}/{len(gold)}` "
        f"(`{'OVERFLOW' if stuffed_tokens > window_cap else 'fits'}`)"
    )

    recorded_bench = [
        ["ADA (BM25 top-4 of 3,163 pool -> M1)", "30%", "38%", "65% recall", "0 / 20"],
        ["Qwen2.5-7B (4-bit) — cold", "20%", "23%", "—", "0 / 20"],
        ["Qwen2.5-7B (4-bit) — gold only (L=0)", "60%", "73%", "100% in-window", "0 / 20"],
        ["Qwen2.5-7B (4-bit) — +8 distractors", "55%", "67%", "100% in-window", "0 / 20"],
        ["Qwen2.5-7B (4-bit) — +50 distractors", "10%", "10%", "95% in-window", "17 / 20 OOM"],
        ["Qwen2.5-7B (4-bit) — +200 distractors", "0%", "0%", "0% (overflow)", "20 / 20 OOM"],
        ["Qwen2.5-7B (4-bit) — +600 distractors", "0%", "0%", "0% (overflow)", "20 / 20 OOM"],
    ]
    return summary, recorded_bench


CSS = """
#col-container { max-width: 1120px; margin: 0 auto; }
.dark .gradio-container { color: var(--body-text-color); }
"""

with gr.Blocks(title="ADA — Modular Cognitive Architecture") as demo:
    mem_state = gr.State(default_memory_state)

    with gr.Column(elem_id="col-container"):
        gr.Markdown(
            "# ADA — Modular Cognitive Architecture\n"
            "*Intelligence as coordination, not scale.* Separates **Fluid Intelligence ($G_f$)** "
            "(frozen Language $M_1$ + Logic $M_2$ + copy-assembling Executive) from **Crystallized "
            "Intelligence ($G_c$)** (external calibrated memory, verbatim procedures, and skill recipes).  \n"
            "See `TECHNICAL_REPORT.md` and `LICENSE` (free research/personal; 1% commercial > $1,000 USD) in the repository."
        )

        with gr.Tabs():
            with gr.Tab("1. Ask & Brain Trace"):
                with gr.Row():
                    ask_in = gr.Textbox(
                        label="Query",
                        placeholder="Ask a math, factual, language, or newly taught question...",
                        scale=4,
                    )
                    ask_btn = gr.Button("Ask ADA", variant="primary", scale=1)
                with gr.Accordion("Generation Options", open=False):
                    max_tok = gr.Slider(64, 512, value=256, step=32, label="Max New Tokens")

                ans_out = gr.Textbox(label="ADA Answer", lines=4)
                with gr.Row():
                    route_out = gr.Markdown(label="Skill Routing")
                    recall_out = gr.Markdown(label="ICE Recall & Observation")
                    logic_out = gr.Markdown(label="M2 Logic & Copied Span")

                ask_btn.click(
                    fn=ask_ada,
                    inputs=[ask_in, max_tok, mem_state],
                    outputs=[ans_out, route_out, recall_out, logic_out, mem_state],
                    api_name="ask",
                )
                ask_in.submit(
                    fn=ask_ada,
                    inputs=[ask_in, max_tok, mem_state],
                    outputs=[ans_out, route_out, recall_out, logic_out, mem_state],
                )
                gr.Examples(
                    examples=[
                        ["What is 47 plus 58?"],
                        ["Quanto é 12 vezes 8 menos 5?"],
                        ["Reescreva esta frase de forma mais formal: e ai, tudo certo?"],
                        ["Hello ADA, how are you?"],
                    ],
                    inputs=[ask_in],
                    outputs=[ans_out, route_out, recall_out, logic_out, mem_state],
                    fn=ask_ada,
                    cache_examples=True,
                    cache_mode="lazy",
                )

            with gr.Tab("2. Teach Manually & Inspect ICE"):
                gr.Markdown(
                    "Teach facts or whole-unit formulas/procedures directly into **Core ICE** (zero weight updates), "
                    "then test them in **Tab 1** or **Tab 3**."
                )
                with gr.Row():
                    teach_in = gr.Textbox(
                        label="Lesson / Rule / Fact",
                        placeholder="e.g., A STAR B = (A * B) + A",
                        scale=4,
                    )
                    kind_in = gr.Dropdown(["auto", "fact", "procedure"], value="auto", label="Kind", scale=1)
                    subj_in = gr.Textbox(value="taught", label="Subject", scale=1)
                    teach_btn = gr.Button("Teach ADA", variant="primary", scale=1)

                with gr.Row():
                    preset_dd = gr.Dropdown(
                        choices=list(_PRESETS.keys()),
                        value="Invented Math Operators (STAR / RING)",
                        label="Study-Then-Test Preset",
                        scale=3,
                    )
                    preset_btn = gr.Button("Load Preset into Core ICE", scale=1)
                    exp_chk = gr.Checkbox(value=True, label="Layer-2 Experience Enabled", scale=1)
                    wipe_btn = gr.Button("Archive Experience (L2)", scale=1)

                teach_status = gr.Markdown()
                with gr.Row():
                    search_in = gr.Textbox(label="Search Beliefs", placeholder="Filter by keyword or leave blank", scale=3)
                    search_btn = gr.Button("Refresh / Search", scale=1)

                beliefs_tbl = gr.Dataframe(
                    headers=["Layer", "Kind", "Source", "Confidence", "Conflicts", "Subject", "Text"],
                    datatype=["str", "str", "str", "number", "number", "str", "str"],
                    label="Active Beliefs (confidence clamped in [0.02, 0.98])",
                    wrap=True,
                )
                episodes_tbl = gr.Dataframe(
                    headers=["Skill", "Feedback", "Conf", "Said", "Answer", "Distilled"],
                    datatype=["str", "str", "number", "str", "str", "str"],
                    label="Autobiographical Episodes (Layer 2)",
                    wrap=True,
                )

                teach_btn.click(
                    fn=teach_memory,
                    inputs=[teach_in, kind_in, subj_in, mem_state],
                    outputs=[teach_status, beliefs_tbl, episodes_tbl, mem_state],
                    api_name="teach_memory",
                )
                preset_btn.click(
                    fn=load_preset,
                    inputs=[preset_dd, mem_state],
                    outputs=[teach_status, beliefs_tbl, episodes_tbl, mem_state],
                    api_name="load_preset",
                )
                search_btn.click(
                    fn=search_memory,
                    inputs=[search_in, mem_state],
                    outputs=[beliefs_tbl, episodes_tbl],
                    api_name="search_memory",
                )
                exp_chk.change(
                    fn=toggle_experience,
                    inputs=[exp_chk, mem_state],
                    outputs=[teach_status, mem_state],
                    api_name="toggle_experience",
                )
                wipe_btn.click(
                    fn=wipe_experience,
                    inputs=[mem_state],
                    outputs=[teach_status, beliefs_tbl, episodes_tbl, mem_state],
                    api_name="wipe_experience",
                )

            with gr.Tab("3. System-2 Deliberation & Critic"):
                gr.Markdown(
                    "Runs the 6-step `Deliberator` (`decompose -> recall -> solve -> draft -> critique -> assemble`) "
                    "with the deterministic symbol-grounding critic."
                )
                with gr.Row():
                    delib_in = gr.Textbox(
                        label="Deliberation Query",
                        placeholder="e.g., Compute 4 STAR 3, or ask a question with missing facts to test abstention.",
                        scale=4,
                    )
                    delib_btn = gr.Button("Deliberate", variant="primary", scale=1)

                delib_ans = gr.Textbox(label="Final Grounded Answer", lines=3)
                with gr.Row():
                    delib_trace = gr.Markdown(label="Step-by-Step Trace")
                    delib_critic = gr.Markdown(label="Mechanical Symbol-Grounding Critic")

                delib_btn.click(
                    fn=deliberate_ada,
                    inputs=[delib_in, mem_state],
                    outputs=[delib_ans, delib_trace, delib_critic, mem_state],
                    api_name="deliberate",
                )

            with gr.Tab("4. Context-Overload Simulator"):
                gr.Markdown(
                    "Demonstrates why selective retrieval over external $G_c$ stays constant under heavy distractor "
                    "loads while prompt-stuffing overflows fixed context windows (see `scripts/eval_bench.py` & `RESULTS.md`)."
                )
                ov_q = gr.Textbox(
                    value="What is the capital of the modular realm?",
                    label="Query",
                )
                ov_gold = gr.Textbox(
                    value="The capital of the modular realm is Aurora, founded in June 2026.\n"
                          "The STAR operator is defined as A STAR B = (A * B) + A.",
                    label="Gold Evidence Facts (one per line)",
                    lines=3,
                )
                with gr.Row():
                    ov_dist = gr.Slider(0, 600, value=200, step=10, label="Off-Topic Distractor Paragraphs")
                    ov_k = gr.Slider(1, 10, value=4, step=1, label="ADA BM25 Top-K")
                    ov_win = gr.Slider(1000, 16000, value=6000, step=500, label="Monolith Window Ceiling (tokens)")
                    ov_btn = gr.Button("Simulate Overload", variant="primary")

                ov_summary = gr.Markdown()
                ov_table = gr.Dataframe(
                    headers=["Recorded HotpotQA RTX 3060 (12 GB) Run (N=20, 3,163-para pool)", "EM", "F1", "Evidence", "OOM"],
                    datatype=["str", "str", "str", "str", "str"],
                    label="Recorded Benchmark Reference (RESULTS.md / eval_bench.py)",
                )

                ov_btn.click(
                    fn=overload_demo,
                    inputs=[ov_q, ov_gold, ov_dist, ov_k, ov_win],
                    outputs=[ov_summary, ov_table],
                    api_name="overload_demo",
                )


if __name__ == "__main__":
    server_name = os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0")
    server_port = int(os.environ.get("GRADIO_SERVER_PORT", os.environ.get("PORT", "7860")))
    demo.launch(
        server_name=server_name,
        server_port=server_port,
        theme=gr.themes.Citrus(),
        css=CSS,
        mcp_server=True,
    )
