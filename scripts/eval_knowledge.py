"""ADA — knowledge-axis eval: crystallized intelligence (ICE) vs parametric weights.

The third axis of Objective 2 (after math and language): facts that exist in NO
model's weights — private, post-cutoff project facts. A monolith can only answer
from parameters, so it must hallucinate or abstain. ADA recalls from ICE (its
crystallized store) and answers — with ZERO parameter growth and ZERO training.

Modes:
  seed      — ingest the fact episodes into ADA's ISOLATED ICE (graphiti :8004)
  check     — ICE health + a sample recall (no GPU)
  ada       — full path: recall -> context -> M1 answers (the `factual` recipe path)
  monolith  — a plain LLM answers the same questions (--model, --bits 4 to quantize)

Scoring: word-boundary regex match of any accepted span in the decoded answer.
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

# ── the crystallized facts (true, private, post-cutoff — unknowable to a monolith)
FACTS = [
    "O orquestrador executivo da ADA chama-se Puppet Master (PM). "
    "O Puppet Master monta a resposta copiando tokens exatos dos especialistas.",
    "A memória cristalizada da ADA chama-se ICE e roda na porta 8004. "
    "O banco de conhecimento da ADA usa o motor embutido Kuzu.",
    "O comandante do Império chama-se Samael. "
    "O Delegator imperial opera na porta 4827.",
    "O Projeto ADA foi iniciado em junho de 2026, como sucessor do projeto SMAI. "
    "O especialista de lógica da ADA é o módulo M2.",
    "A GPU imperial de treinamento é uma RTX 5070 Ti com 16 GB de VRAM. "
    "O adaptador de tradução TM1 da ADA tem 18 milhões de parâmetros.",
]

QA = [
    ("Como se chama o orquestrador executivo da ADA?", ["Puppet Master"]),
    ("Em qual porta roda a memória cristalizada da ADA?", ["8004"]),
    ("Qual motor de banco de dados a memória da ADA usa?", ["Kuzu"]),
    ("Quem é o comandante do Império?", ["Samael"]),
    ("Em qual porta opera o Delegator imperial?", ["4827"]),
    ("Em que mês e ano o Projeto ADA foi iniciado?", ["junho", "June", "06/2026"]),
    ("Qual projeto foi o antecessor da ADA?", ["SMAI"]),
    ("Qual módulo é o especialista de lógica da ADA?", ["M2"]),
    ("Qual é a GPU imperial de treinamento?", ["5070"]),
    ("Quantos milhões de parâmetros tem o adaptador TM1 da ADA?", ["18"]),
]


def _hit(answer: str, spans: list[str]) -> bool:
    return any(re.search(rf"\b{re.escape(s)}\b", answer, re.IGNORECASE) for s in spans)


def _fabric():
    from ada.config import ADAConfig
    from ada.ice.memory_fabric import MemoryFabric
    cfg = ADAConfig.load("ada.json")
    assert not cfg.ice.use_gateway, "compartmentalization: ADA must not use the gateway"
    return MemoryFabric(cfg.ice), cfg


def cmd_seed() -> None:
    from ada.ice.graphiti_client import GraphitiClient
    _, cfg = _fabric()
    # LLM entity extraction takes minutes per episode — far beyond the
    # pipeline's read timeout, so the seeder gets its own patient client.
    g = GraphitiClient(cfg.ice.graphiti_url, cfg.ice.session_id, timeout_s=3000.0)
    # One combined episode: every add_episode costs a full extraction pass
    # (many sequential LLM calls through the slow gateway), so batch the facts.
    r = g.add_episode("\n".join(FACTS))
    print(f"  episode 1/1: {r}", flush=True)
    print("seeded.")


def cmd_check() -> None:
    fabric, cfg = _fabric()
    print("health:", fabric.health(), "| graphiti:", cfg.ice.graphiti_url)
    for c in fabric.recall("Quem é o comandante do Império?", top_k=3):
        print("  recall:", c.text)


def cmd_ada(max_new_tokens: int) -> None:
    from ada.config import ADAConfig
    from ada.specialists.m1_language import M1LanguageSpecialist
    fabric, cfg = _fabric()
    m1 = M1LanguageSpecialist(cfg.specialists.m1_model)
    score = 0
    for q, spans in QA:
        knowledge = fabric.as_context(q)
        ans = m1.generate(m1.build_prompt(q, knowledge), max_new_tokens=max_new_tokens)
        ok = _hit(ans, spans)
        score += ok
        print(f"  [{'OK' if ok else 'X '}] {q}  ->  {ans[:110]!r}  (recall={bool(knowledge)})")
    print(f"\nADA (ICE recall -> M1): {score}/{len(QA)} = {100 * score / len(QA):.0f}%")


def cmd_monolith(model_id: str, bits: int, max_new_tokens: int) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    kw = {"dtype": torch.bfloat16, "device_map": {"": 0}}
    if bits == 4:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16)
        del kw["dtype"]
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
    score = 0
    for q, spans in QA:
        prompt = tok.apply_chat_template([{"role": "user", "content": q}],
                                         tokenize=False, add_generation_prompt=True)
        ids = tok(prompt, return_tensors="pt").to(model.device)
        out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False)
        ans = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        ok = _hit(ans, spans)
        score += ok
        print(f"  [{'OK' if ok else 'X '}] {q}  ->  {ans[:110]!r}")
    print(f"\nMonolith {model_id} ({bits or 16}-bit): "
          f"{score}/{len(QA)} = {100 * score / len(QA):.0f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["seed", "check", "ada", "monolith"])
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--bits", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=192)
    a = ap.parse_args()
    if a.mode == "seed":
        cmd_seed()
    elif a.mode == "check":
        cmd_check()
    elif a.mode == "ada":
        cmd_ada(a.max_new_tokens)
    else:
        cmd_monolith(a.model, a.bits, a.max_new_tokens)
