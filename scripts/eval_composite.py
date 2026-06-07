"""ADA — composite-task eval: math answer AND fluent Brazilian-Portuguese explanation.

This is the task ADA is actually for: success needs BOTH logic (the right number, M2's
strength) AND language (a PT-BR explanation, M1's strength). Neither specialist alone
should win — M1 is fluent PT but weak math; M2 nails math but answers in English.

Score per item = correct_number AND output_is_portuguese.

    python scripts/eval_composite.py --weights models/pm-int --n 60
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import torch

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ada.adapters import TranslationAdapter  # noqa: E402
from ada.config import ADAConfig  # noqa: E402
from ada.data import load_records  # noqa: E402
from ada.orchestrator import PM  # noqa: E402

INSTR = "\n\nResponda em português brasileiro, explicando o raciocínio passo a passo."

# Distinctive function words (no overlap) for a robust PT-vs-EN discriminator.
PT_W = {"que", "não", "são", "então", "portanto", "uma", "com", "para", "resposta",
        "temos", "cada", "mais", "ele", "ela", "isso", "como", "é", "pois", "dois",
        "três", "número", "logo", "está", "também", "quantia"}
EN_W = {"the", "is", "of", "and", "we", "so", "thus", "number", "each", "more",
        "has", "have", "then", "therefore", "answer", "total", "step", "first", "let"}


def gold(s):
    m = re.search(r"####\s*([-\d,]+)", s)
    return m.group(1).replace(",", "").strip() if m else None


def pred(s):
    n = re.findall(r"-?\d[\d,]*", s)
    return n[-1].replace(",", "") if n else None


def is_pt(s: str) -> bool:
    w = re.findall(r"[a-záàâãéêíóôõúç]+", s.lower())
    if not w:
        return False
    return sum(x in PT_W for x in w) > sum(x in EN_W for x in w)


def main() -> None:
    ap = argparse.ArgumentParser(description="ADA composite eval")
    ap.add_argument("--m1", default="models/m1-merged")
    ap.add_argument("--m2", default="Qwen/Qwen2.5-Math-1.5B-Instruct")
    ap.add_argument("--weights", default="models/pm-int")
    ap.add_argument("--tm2", default="models/adapters/tm2.pt")
    ap.add_argument("--data", default="data/m2_logic_eval.jsonl")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    args = ap.parse_args()

    from ada.specialists import M1LanguageSpecialist, M2LogicSpecialist

    cfg = ADAConfig.default()
    d, k, dev = cfg.shared.shared_dim, cfg.shared.k_tokens, cfg.runtime.device
    rows = [r for r in load_records([args.data], args.n) if gold(r["output"])]
    print(f"  composite eval problems: {len(rows)}")

    m1 = M1LanguageSpecialist(args.m1, dev)
    m2 = M2LogicSpecialist(args.m2, dev)
    tm1 = TranslationAdapter(m1.hidden_size, d, k,
                             specialist_input_dim=m1.hidden_size).to(dev)
    tm1.load_state_dict(torch.load(f"{args.weights}/tm1.pt", map_location=dev)); tm1.eval()
    tm2 = TranslationAdapter(m2.hidden_size, d, k).to(dev)
    tm2.load_state_dict(torch.load(args.tm2, map_location=dev)); tm2.eval()
    pm = PM(d, k, cfg.pm.hidden, cfg.pm.num_routes, cfg.pm.dropout).to(dev)
    pm.load_state_dict(torch.load(f"{args.weights}/pm.pt", map_location=dev)); pm.eval()
    mnt = args.max_new_tokens

    def m2_gen(q):
        t = m2.tokenizer.apply_chat_template([{"role": "user", "content": q}],
                                             tokenize=False, add_generation_prompt=True)
        ids = m2.tokenizer(t, return_tensors="pt").to(dev)
        with torch.no_grad():
            o = m2.model.generate(**ids, max_new_tokens=mnt, do_sample=False)
        return m2.tokenizer.decode(o[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)

    @torch.no_grad()
    def ada(q):
        sol = m2_gen(q)
        h2, a2 = m2.encode([sol]); m2t = tm2.encode(h2.float(), a2)
        h1, a1 = m1.encode([q]); q1 = tm1.encode(h1.float(), a1)
        soft = tm1.decode(pm.synthesize(q1, m2t)).to(torch.bfloat16)
        return m1.generate_with_prefix(soft, m1.build_prompt(q), max_new_tokens=mnt)

    syss = {
        "M1-alone": lambda q: m1.generate(m1.build_prompt(q), max_new_tokens=mnt),
        "M2-alone": m2_gen,
        "ADA (M1+M2)": ada,
    }
    score = {s: {"correct": 0, "pt": 0, "both": 0} for s in syss}
    for r in rows:
        q = r["input"] + INSTR
        g = gold(r["output"])
        for s, fn in syss.items():
            out = fn(q)
            c, p = (pred(out) == g), is_pt(out)
            score[s]["correct"] += c
            score[s]["pt"] += p
            score[s]["both"] += (c and p)

    n = len(rows)
    print("\n  === composite task (correct math + PT-BR explanation) ===")
    print(f"    {'system':14s} {'correct':>8s} {'pt-br':>8s} {'BOTH':>8s}")
    for s, v in syss.items():
        z = score[s]
        print(f"    {s:14s} {z['correct']/n:>7.1%} {z['pt']/n:>8.1%} {z['both']/n:>8.1%}")
    best_base = max(score["M1-alone"]["both"], score["M2-alone"]["both"]) / n
    ada_both = score["ADA (M1+M2)"]["both"] / n
    print(f"\n  ADA composite {ada_both:.1%} vs best baseline {best_base:.1%}  "
          f"({'ADA WINS the composite task' if ada_both > best_base else 'no composite win'})")


if __name__ == "__main__":
    main()
