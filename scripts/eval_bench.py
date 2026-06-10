"""ADA — standard-benchmark overload test: retrievable crystallized memory vs context-stuffing.

The experiment (HotpotQA-distractor, a benchmark labs use): overload BOTH systems with
far more knowledge than any question needs — most of it OFF-TOPIC — and see who stays
sharp.

  - Pool = every paragraph from all sampled questions (≈10×N), pooled. For any single
    question only ~2 are gold; the rest are distractors. We can pad with more.
  - ADA      : the whole pool lives in ICE; BM25 retrieves the top-k per question, the
               frozen core answers. Selective — scales with the pool.
  - mono-cold: closed-book (parametric only).
  - mono-load: the SAME knowledge stuffed into the monolith's context (gold + L off-topic
               distractors, shuffled) — NO ADA structure, just the knowledge. As L grows,
               the gold is buried among distractors / overflows the window.

Hypothesis: as the off-topic load grows, the monolith decays (lost-in-the-middle); ADA
stays flat (retrieval ignores the noise). Metric = SQuAD/HotpotQA exact-match + token-F1.

Honest notes: ADA answers via a 4B PT-BR model, so ABSOLUTE scores are modest — the
RELATIVE scaling curve is the measurement. Retrieval is BM25 (sparse, dependency-free);
a monolith + retriever would also scale, but then it is a RAG system, not a monolith.

Modes:
  smoke   — CPU only: load N, build the pool, show structure + a BM25 retrieval. No models.
  ada     — BM25 retrieve top-k from the full pool → M1 answers. (--topk)
  mono    — monolith answers; --load L sets off-topic distractors in context
            (L=-1 = cold/closed-book). --bits 4 to quantize.
"""

from __future__ import annotations

import argparse
import math
import re
import string
import sys
from collections import Counter
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ── SQuAD/HotpotQA answer scoring ─────────────────────────────────────────────
def _norm(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _em(pred: str, gold: str) -> int:
    return int(_norm(pred) == _norm(gold))


def _f1(pred: str, gold: str) -> float:
    p, g = _norm(pred).split(), _norm(gold).split()
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


def _answer_hit(pred: str, gold: str) -> tuple[int, float]:
    """HotpotQA answers are short; reward the gold appearing as a span too (EM is strict)."""
    em = _em(pred, gold)
    if not em and _norm(gold) and _norm(gold) in _norm(pred):
        em = 1  # gold phrase present verbatim in a longer answer
    return em, _f1(pred, gold)


# ── BM25 (sparse retriever, dependency-free) ──────────────────────────────────
_TOK = re.compile(r"[a-z0-9]+")


def _toks(s: str) -> list[str]:
    return _TOK.findall(s.lower())


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = docs
        self.tok = [_toks(d) for d in docs]
        self.len = [len(t) for t in self.tok]
        self.avg = (sum(self.len) / len(self.len)) if self.len else 0.0
        self.tf = [Counter(t) for t in self.tok]
        df: Counter = Counter()
        for t in self.tok:
            df.update(set(t))
        n = len(docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.k1, self.b = k1, b

    def top(self, query: str, k: int) -> list[int]:
        q = _toks(query)
        scores = []
        for i, tf in enumerate(self.tf):
            s = 0.0
            dl = self.len[i] or 1
            for w in q:
                if w in tf:
                    idf = self.idf.get(w, 0.0)
                    s += idf * tf[w] * (self.k1 + 1) / (
                        tf[w] + self.k1 * (1 - self.b + self.b * dl / (self.avg or 1)))
            scores.append((s, i))
        scores.sort(reverse=True)
        return [i for _, i in scores[:k]]


# ── HotpotQA loading + pool building ──────────────────────────────────────────
def _load(n: int, seed: int = 0, reservoir: int = 0):
    """n scored questions + their paragraphs; plus `reservoir` extra questions whose
    paragraphs become pure OFF-TOPIC filler (never scored) — to grow the pile past the
    monolith's window."""
    from datasets import load_dataset
    ds = load_dataset("hotpot_qa", "distractor", split="validation")
    idx = list(range(len(ds)))
    off = 7919
    picked = [idx[(i * off + seed) % len(idx)] for i in range(n)]
    rows = [ds[i] for i in picked]
    questions = []
    paras: dict[str, str] = {}  # title -> text (dedup pool)
    for r in rows:
        for t, ss in zip(r["context"]["title"], r["context"]["sentences"]):
            paras.setdefault(t, "".join(ss).strip())
        gold = list(dict.fromkeys(r["supporting_facts"]["title"]))
        questions.append({"q": r["question"], "a": r["answer"], "gold": gold})
    if reservoir:  # off-topic filler from disjoint rows
        for i in range(reservoir):
            r = ds[idx[((n + i) * off + 1013) % len(idx)]]
            for t, ss in zip(r["context"]["title"], r["context"]["sentences"]):
                paras.setdefault(t, "".join(ss).strip())
    return questions, paras


def _para_text(title: str, body: str) -> str:
    return f"{title}. {body}"


# ── modes ─────────────────────────────────────────────────────────────────────
def cmd_smoke(n: int, topk: int) -> None:
    questions, paras = _load(n)
    titles = list(paras)
    bm = BM25([_para_text(t, paras[t]) for t in titles], )
    print(f"loaded {len(questions)} questions; pool = {len(paras)} unique paragraphs "
          f"(~{len(paras)//max(len(questions),1)} per question; most OFF-TOPIC per query)")
    for qd in questions[:3]:
        hits = bm.top(qd["q"], topk)
        got = [titles[i] for i in hits]
        found = sum(t in qd["gold"] for t in got)
        print(f"\nQ: {qd['q']}\n  gold titles: {qd['gold']}")
        print(f"  BM25 top-{topk}: {got}")
        print(f"  gold recalled: {found}/{len(qd['gold'])}   answer: {qd['a']!r}")


def _gen_m1(m1, question: str, context: str, max_new_tokens: int) -> str:
    instr = (f"{question}\n\nResponda APENAS com a resposta curta, em inglês "
             f"(palavras-chave, sem explicação).")
    return m1.generate(m1.build_prompt(instr, context), max_new_tokens=max_new_tokens).strip()


def cmd_ada(n: int, topk: int, max_new_tokens: int, reservoir: int = 0) -> None:
    from ada.config import ADAConfig
    from ada.specialists.m1_language import M1LanguageSpecialist
    questions, paras = _load(n, reservoir=reservoir)
    titles = list(paras)
    bm = BM25([_para_text(t, paras[t]) for t in titles])
    cfg = ADAConfig.load("ada.json")
    m1 = M1LanguageSpecialist(cfg.specialists.m1_model)
    em = f1 = 0.0
    rec = 0
    for qd in questions:
        hits = bm.top(qd["q"], topk)
        got = [titles[i] for i in hits]
        rec += sum(t in qd["gold"] for t in got) / max(len(qd["gold"]), 1)
        ctx = "\n".join(f"- {_para_text(t, paras[t])}" for t in got)
        pred = _gen_m1(m1, qd["q"], f"\n=== ICE (top-{topk} of {len(paras)}) ===\n{ctx}\n", max_new_tokens)
        e, f = _answer_hit(pred, qd["a"])
        em += e; f1 += f
        print(f"  [{'OK' if e else 'X '}] {qd['q'][:60]}  -> {pred[:50]!r}  (gold {qd['a']!r})")
    k = len(questions)
    print(f"\nADA (BM25 top-{topk} of {len(paras)} pool, M1): "
          f"EM {em/k*100:.0f}%  F1 {f1/k*100:.0f}%  | gold-recall {rec/k*100:.0f}%  (N={k})")


def cmd_mono(n: int, load: int, model_id: str, bits: int, max_new_tokens: int,
             maxctx: int = 6000, reservoir: int = 0, offload: bool = False) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    questions, paras = _load(n, reservoir=reservoir)
    titles = list(paras)
    # --offload lets the monolith RUN at high context (CPU/disk spillover) instead of
    # OOMing — slow, but isolates distraction-decay from the hard VRAM limit.
    kw = {"max_memory": {0: "12GiB", "cpu": "48GiB"}, "device_map": "auto"} if offload \
        else {"device_map": {"": 0}}
    if bits == 4:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_enable_fp32_cpu_offload=offload)
    else:
        kw["dtype"] = torch.bfloat16
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, **kw)

    em = f1 = 0.0
    gold_kept = 0
    oom = 0
    for qi, qd in enumerate(questions):
        gold_survived = True
        if load < 0:
            ctx = ""  # cold / closed-book
        else:
            # gold for THIS question + L off-topic distractors, shuffled together
            others = [t for t in titles if t not in qd["gold"]]
            stride = 104729
            picked = [others[(j * stride + qi) % len(others)] for j in range(min(load, len(others)))]
            gold_blocks = {_para_text(t, paras[t]) for t in qd["gold"]}
            blocks = [_para_text(t, paras[t]) for t in qd["gold"]] + \
                     [_para_text(t, paras[t]) for t in picked]
            order = sorted(range(len(blocks)), key=lambda j: (j * 2654435761) % 1000)
            # greedily fill the window in shuffled order; the rest OVERFLOWS (dropped) —
            # the realistic overload limit. Gold can fall outside the window.
            used, sel, kept_gold = 0, [], 0
            for j in order:
                b = blocks[j]
                bt = len(tok(b, add_special_tokens=False)["input_ids"])
                if used + bt > maxctx:
                    continue
                used += bt; sel.append(b)
                if b in gold_blocks:
                    kept_gold += 1
            gold_survived = kept_gold == len(gold_blocks)
            ctx = "\n\n".join(sel)
        gold_kept += gold_survived
        user = (f"Context:\n{ctx}\n\nQuestion: {qd['q']}\nAnswer with only the short answer."
                if ctx else f"Question: {qd['q']}\nAnswer with only the short answer.")
        prompt = tok.apply_chat_template([{"role": "user", "content": user}],
                                         tokenize=False, add_generation_prompt=True)
        ids = tok(prompt, return_tensors="pt", truncation=True, max_length=maxctx + 600).to(model.device)
        try:
            out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False)
            pred = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        except torch.cuda.OutOfMemoryError:
            pred = ""; oom += 1; torch.cuda.empty_cache()
        e, f = _answer_hit(pred, qd["a"])
        em += e; f1 += f
        ntok = ids["input_ids"].shape[1]
        print(f"  [{'OK' if e else 'X '}{'' if gold_survived else ' (gold lost)'}] "
              f"{qd['q'][:50]}  -> {pred[:40]!r}  ({ntok} tok)")
    k = len(questions)
    tag = "cold" if load < 0 else f"load={load}"
    extra = "" if load < 0 else f"  | gold-in-window {gold_kept/k*100:.0f}%  oom {oom}"
    print(f"\nMonolith {model_id} ({tag}): EM {em/k*100:.0f}%  F1 {f1/k*100:.0f}%  (N={k}){extra}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["smoke", "ada", "mono"])
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--topk", type=int, default=4)
    ap.add_argument("--load", type=int, default=-1, help="mono: off-topic distractors (-1=cold)")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--maxctx", type=int, default=6000, help="mono: GPU-safe context-token window")
    ap.add_argument("--reservoir", type=int, default=0, help="extra off-topic filler questions")
    ap.add_argument("--offload", action="store_true", help="mono: CPU/disk offload (run, don't OOM)")
    a = ap.parse_args()
    if a.mode == "smoke":
        cmd_smoke(a.n, a.topk)
    elif a.mode == "ada":
        cmd_ada(a.n, a.topk, a.max_new_tokens, a.reservoir)
    else:
        cmd_mono(a.n, a.load, a.model, a.bits, a.max_new_tokens, a.maxctx, a.reservoir, a.offload)
