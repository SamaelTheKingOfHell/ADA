"""ADA — study-then-test: can crystallized intelligence (ICE) lift her potential?

The thesis made falsifiable. A monolith's subject knowledge is frozen at training —
you cannot make a 7B better at a subject it never saw. ADA's reasoning core (Gf) is
also frozen, but her crystallized knowledge (Gc = ICE) is not: teach her the subject
into ICE, and the SAME frozen core should now perform better. We measure ADA-before
(no study) vs ADA-after (studied) vs a monolith (can't study).

Rigorous choice: the subjects are **novel** — a fictional SDK and invented math
operators that exist in NO training data. That isolates every gain to ICE; the base
model cannot have memorized them. Studying lifts Gc-bound performance, not raw Gf.

Subjects:
  coding  — the fictional "Aether SDK"; solver = M1 (language). Did she use the
            taught API symbols?
  math    — invented "imperial operators"; solver = M2 (logic) reasoning OVER the
            taught rule. Did she compute the right number?

Modes:
  seed     --subject X   ingest the subject's study material into ICE (slow; gateway)
  verify   --subject X   probe ICE recall for the subject (no GPU)
  run      --subject X   load the solver ONCE; print baseline (no study) + tested
                         (studied) + the delta
  monolith --subject X   a plain LLM answers the same questions (control)
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ── the subjects (novel — unknowable to any pretrained model) ─────────────────
SUBJECTS = {
    "coding": {
        "solver": "m1",
        "store": "graph",
        "session": "study-aether",
        "study": (
            "A Aether SDK é uma biblioteca Python para invocar runas em realms. "
            "A função aether.bind conecta a um realm e retorna uma Session. "
            "Para conectar ao realm chamado norte, escreve-se aether.bind('norte'). "
            "O método Session.invoke executa uma runa e retorna um Result. "
            "O método Result.unwrap retorna o valor final da runa. "
            "O método unwrap lança a exceção AetherFault quando a runa falha. "
            "Toda invocação de runa deve ser envolvida pelo gerenciador de contexto "
            "session.ward para capturar falhas."
        ),
        "questions": [
            ("Na Aether SDK, qual função conecta a um realm?", ["aether.bind", "bind("]),
            ("Na Aether SDK, qual método executa uma runa?", ["invoke"]),
            ("Na Aether SDK, qual método retorna o valor final de um Result?", ["unwrap"]),
            ("Na Aether SDK, qual gerenciador de contexto protege uma invocação contra falhas?", ["ward"]),
            ("Na Aether SDK, que exceção o método unwrap lança quando a runa falha?", ["AetherFault"]),
            ("Na Aether SDK, escreva a linha Python que conecta ao realm chamado norte.", ["aether.bind"]),
        ],
    },
    # Math is delivered in M2's native modality (English/symbolic): in ADA's full
    # pipeline, M1/the adapter translates the user's PT-BR into the logic specialist's
    # form. Feeding raw PT-BR prose straight to the math model garbles it (a real
    # delivery finding — see RESULTS). The crystallized rule itself is what's taught.
    "math": {
        "solver": "m2",
        "store": "passage",  # a FORMULA is procedural — graph extraction drops it
        "session": "study-impmath",
        "study": (
            "In imperial mathematics there are two operators, STAR and RING. "
            "The STAR operator is defined as: A STAR B = (A * B) + A. "
            "The RING operator is defined as: A RING B = (A + B) - 2."
        ),
        "questions": [
            ("Compute 4 STAR 3. Answer with only the final number.", ["16"]),   # 4*3+4
            ("Compute 6 STAR 2. Answer with only the final number.", ["18"]),   # 6*2+6
            ("Compute 5 STAR 5. Answer with only the final number.", ["30"]),   # 5*5+5
            ("Compute 7 RING 5. Answer with only the final number.", ["10"]),   # 7+5-2
            ("Compute 9 RING 4. Answer with only the final number.", ["11"]),   # 9+4-2
            ("Compute 12 RING 3. Answer with only the final number.", ["13"]),  # 12+3-2
        ],
    },
}


def _hit(answer: str, spans: list[str]) -> bool:
    # Token boundary that ALLOWS a leading dot (so "Session.invoke" counts for span
    # "invoke") but rejects partials ("16" must not match inside "160").
    return any(re.search(rf"(?<!\w){re.escape(s)}(?!\w)", answer, re.IGNORECASE) for s in spans)


_PASSAGE_DB = Path(__file__).resolve().parent.parent / "memory" / "ada_passages.jsonl"


def _client(session: str, timeout: float = 60.0):
    from ada.config import ADAConfig
    from ada.ice.graphiti_client import GraphitiClient
    cfg = ADAConfig.load("ada.json")
    assert not cfg.ice.use_gateway, "compartmentalization: ADA must not use the gateway"
    return GraphitiClient(cfg.ice.graphiti_url, session, timeout_s=timeout), cfg


def _texts(subject: str, query: str, top_k: int = 6) -> list[str]:
    """Retrieve crystallized knowledge from the right ICE store for this subject."""
    if SUBJECTS[subject].get("store") == "passage":
        from ada.ice.passage_store import PassageStore
        return PassageStore(_PASSAGE_DB).search(query, top_k=top_k, subject=subject)
    g, _ = _client(SUBJECTS[subject]["session"])
    return [c.text for c in g.search(query, top_k=top_k)]


def _context(subject: str, query: str, top_k: int = 6) -> str:
    texts = _texts(subject, query, top_k)
    if not texts:
        return ""
    body = "\n".join(f"- {t}" for t in texts)
    return f"\n=== CONHECIMENTO RECUPERADO (ICE) ===\n{body}\n=====================================\n"


# ── modes ─────────────────────────────────────────────────────────────────────
def cmd_seed(subject: str) -> None:
    if SUBJECTS[subject].get("store") == "passage":
        from ada.ice.passage_store import PassageStore
        n = PassageStore(_PASSAGE_DB).add(SUBJECTS[subject]["study"], subject=subject)
        print(f"  seeded {subject}: {n} passages -> {_PASSAGE_DB.name}", flush=True)
        return
    g, _ = _client(SUBJECTS[subject]["session"], timeout=3000.0)
    r = g.add_episode(SUBJECTS[subject]["study"])
    print(f"  seeded {subject}: {r}", flush=True)


def cmd_verify(subject: str) -> None:
    for q, _ in SUBJECTS[subject]["questions"]:
        ctx = _context(subject, q)
        print(f"[{'OK' if ctx else 'EMPTY'}] {q}")
        for line in ctx.splitlines():
            if line.startswith("- "):
                print("     ", line[2:])


def _solve(subject: str, solver, question: str, context: str, max_new_tokens: int) -> str:
    if SUBJECTS[subject]["solver"] == "m1":
        return solver.generate(solver.build_prompt(question, context),
                               max_new_tokens=max_new_tokens)
    # m2: reason OVER the retrieved rule (Gf specialist applied to Gc material)
    q = (f"{context}\n{question}" if context else question)
    return solver.solve(q, max_new_tokens=max_new_tokens)


def cmd_run(subject: str, max_new_tokens: int) -> None:
    from ada.config import ADAConfig
    cfg = ADAConfig.load("ada.json")
    if SUBJECTS[subject]["solver"] == "m1":
        from ada.specialists.m1_language import M1LanguageSpecialist
        solver = M1LanguageSpecialist(cfg.specialists.m1_model)
    else:
        from ada.specialists.m2_logic import M2LogicSpecialist
        solver = M2LogicSpecialist(cfg.specialists.m2_model)

    qs = SUBJECTS[subject]["questions"]
    base = stud = 0
    print(f"\n=== {subject.upper()} — ADA BEFORE study (no ICE material) ===")
    for q, spans in qs:
        a = _solve(subject, solver, q, "", max_new_tokens)
        ok = _hit(a, spans); base += ok
        print(f"  [{'OK' if ok else 'X '}] {q}  ->  {a.strip()[:90]!r}")

    print(f"\n=== {subject.upper()} — ADA AFTER study (ICE recall on) ===")
    for q, spans in qs:
        ctx = _context(subject, q)
        a = _solve(subject, solver, q, ctx, max_new_tokens)
        ok = _hit(a, spans); stud += ok
        print(f"  [{'OK' if ok else 'X '}] {q}  ->  {a.strip()[:90]!r}  (recall={bool(ctx)})")

    n = len(qs)
    print(f"\n{subject}: BEFORE {base}/{n} = {100*base//n}%  ->  AFTER {stud}/{n} = {100*stud//n}%  "
          f"(delta +{100*(stud-base)//n} pts)")


def cmd_monolith(subject: str, model_id: str, bits: int, max_new_tokens: int,
                 studied: bool = False) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    kw = {"device_map": {"": 0}}
    if bits == 4:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16)
    else:
        kw["dtype"] = torch.bfloat16
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
    qs = SUBJECTS[subject]["questions"]
    # The fair control: hand the monolith the SAME material, in-context (RAG/ICL).
    material = SUBJECTS[subject]["study"] if studied else ""
    score = 0
    tag = "WITH material in-context (fair control)" if studied else "cold (no material)"
    print(f"\n=== {subject.upper()} — monolith {model_id} — {tag} ===")
    for q, spans in qs:
        user = (f"{material}\n\n{q}" if material else q)
        prompt = tok.apply_chat_template([{"role": "user", "content": user}],
                                         tokenize=False, add_generation_prompt=True)
        ids = tok(prompt, return_tensors="pt").to(model.device)
        out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False)
        a = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        ok = _hit(a, spans); score += ok
        print(f"  [{'OK' if ok else 'X '}] {q}  ->  {a.strip()[:90]!r}")
    print(f"\n{subject} monolith ({'studied' if studied else 'cold'}): "
          f"{score}/{len(qs)} = {100*score//len(qs)}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["seed", "verify", "run", "monolith"])
    ap.add_argument("--subject", required=True, choices=list(SUBJECTS))
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--bits", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--studied", action="store_true",
                    help="monolith mode: hand it the study material in-context (fair control)")
    a = ap.parse_args()
    if a.mode == "seed":
        cmd_seed(a.subject)
    elif a.mode == "verify":
        cmd_verify(a.subject)
    elif a.mode == "run":
        cmd_run(a.subject, a.max_new_tokens)
    else:
        cmd_monolith(a.subject, a.model, a.bits, a.max_new_tokens, a.studied)
