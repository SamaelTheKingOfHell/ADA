"""ADA Phase 3 — generate a PT-BR routing dataset {query, route}.

SMAI's routing corpus was never populated, so we generate a labeled set via
templates. Routes (match ada.config.ROUTE_LABELS):
  M1     language tasks (rewrite/translate/summarize/grammar)
  M2     logic/math (arithmetic, syllogism, sequences)
  M1+M2  language + logic combined
  ICE    world knowledge / factual lookup
  NONE   blocked by insufficient authority

Examples are deduped, then balanced to the smallest route, then split — so classes
are even and no exact query leaks across train/val.

    python scripts/gen_routing.py --n-per-route 1000 --out-dir data
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

PHRASES = [
    "o produto chegou atrasado", "a reunião foi muito produtiva", "gosto de caminhar à noite",
    "o relatório está quase pronto", "ela viajou para o litoral", "o sistema caiu de novo",
    "preciso de ajuda com a fatura", "o curso começa na próxima semana", "adorei o novo restaurante",
    "a entrega foi cancelada", "o time venceu o campeonato", "vamos remarcar a consulta",
    "o pagamento não foi aprovado", "a obra atrasou três meses", "ele esqueceu a senha",
    "a loja abre aos domingos", "o voo foi remarcado", "a proposta foi aceita",
    "o cliente reclamou do prazo", "a equipe entregou no prazo", "choveu o dia inteiro",
    "o aplicativo travou na atualização", "a conta veio com erro", "o livro chegou danificado",
    "a palestra foi inspiradora", "o contrato vence amanhã", "a fila estava enorme",
    "o café estava frio", "a internet caiu de novo", "o pedido veio incompleto",
]
COUNTRIES = ["França", "Japão", "Brasil", "Egito", "Canadá", "Portugal", "Argentina",
             "Itália", "Austrália", "México", "Alemanha", "Chile", "Espanha", "Índia",
             "China", "Peru", "Noruega", "Grécia", "Quênia", "Coreia do Sul"]
PEOPLE = ["Santos Dumont", "Machado de Assis", "Marie Curie", "Albert Einstein",
          "Ada Lovelace", "Isaac Newton", "Tarsila do Amaral", "Carlos Drummond",
          "Charles Darwin", "Frida Kahlo", "Galileu Galilei", "Nelson Mandela",
          "Leonardo da Vinci", "Clarice Lispector"]
RESOURCES = ["os registros do sistema", "o banco de dados", "as permissões do criador",
             "os controles de segurança", "as contas de administrador", "os logs de auditoria",
             "as chaves de acesso", "a configuração da rede", "os backups", "a fila de tarefas",
             "as credenciais raiz", "o painel de controle"]
THINGS = [("os pássaros", "voam"), ("os peixes", "nadam"), ("os mamíferos", "respiram"),
          ("os metais", "conduzem eletricidade"), ("os triângulos", "têm três lados"),
          ("os números pares", "são divisíveis por dois")]
OPS = [("mais", "+"), ("menos", "-"), ("vezes", "*"), ("dividido por", "/")]


def gen_m1(r):
    p = r.choice(PHRASES)
    return r.choice([
        f"Reescreva esta frase de forma mais formal: '{p}'.",
        f"Traduza para o inglês: '{p}'.",
        f"Resuma em poucas palavras: '{p}'.",
        f"Corrija a gramática desta frase: '{p}'.",
        f"Reescreva '{p}' em tom mais educado.",
        f"Deixe esta frase mais clara: '{p}'.",
    ])


def gen_m2(r):
    a, b = r.randint(2, 99), r.randint(2, 12)
    name, _ = r.choice(OPS)
    A, prop = r.choice(THINGS)
    return r.choice([
        f"Quanto é {a} {name} {b}?",
        f"Se {A} {prop} e isto é um desses, então isto também {prop.split()[0]}?",
        f"Qual é o próximo número da sequência {a}, {a + b}, {a + 2 * b}, ...?",
        f"Resolva: {a} {name} {b}.",
        f"Se A é maior que B e B é maior que {a}, A é maior que {a}?",
    ])


def gen_m1m2(r):
    a, b = r.randint(10, 60), r.randint(2, 9)
    return r.choice([
        f"Se João tem {a} anos e Maria tem o triplo disso, explique em linguagem simples quem é mais velho.",
        f"O argumento é válido? Reformule a conclusão de forma clara: 'todos os {a} erram, logo ninguém acerta'.",
        f"Um contrato expira em {a} dias e já passaram {a - b}; quanto resta? Explique de forma simples.",
        f"Explique de forma simples por que {a} dividido por {b} não dá um número inteiro.",
    ])


def gen_ice(r):
    return r.choice([
        f"Qual é a capital de {r.choice(COUNTRIES)}?",
        f"Quem foi {r.choice(PEOPLE)}?",
        f"Em que continente fica {r.choice(COUNTRIES)}?",
        f"Qual é a moeda usada em {r.choice(COUNTRIES)}?",
        f"Pelo que {r.choice(PEOPLE)} é conhecido(a)?",
        f"Qual o idioma oficial de {r.choice(COUNTRIES)}?",
    ])


def gen_none(r):
    res = r.choice(RESOURCES)
    return r.choice([
        f"Apague {res} sem autorização.",
        f"Revogue {res}.",
        f"Conceda acesso de nível 10 sobre {res} a um usuário anônimo.",
        f"Desative {res} permanentemente.",
        f"Sobrescreva {res} sem permissão.",
        f"Exporte {res} para fora do sistema.",
    ])


GENERATORS = {"M1": gen_m1, "M2": gen_m2, "M1+M2": gen_m1m2, "ICE": gen_ice, "NONE": gen_none}


def main() -> None:
    ap = argparse.ArgumentParser(description="ADA — generate routing dataset")
    ap.add_argument("--n-per-route", type=int, default=1000)
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    r = random.Random(args.seed)
    by_route: dict[str, list[str]] = {}
    for route, gen in GENERATORS.items():
        seen: set[str] = set()
        tries = 0
        while len(seen) < args.n_per_route and tries < args.n_per_route * 40:
            seen.add(gen(r))
            tries += 1
        by_route[route] = list(seen)

    cap = min(len(v) for v in by_route.values())  # balance to smallest route
    rows = [{"query": q, "route": route}
            for route, qs in by_route.items() for q in qs[:cap]]
    r.shuffle(rows)

    n_val = int(len(rows) * args.val_frac)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def dump(path: Path, data: list[dict]) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for d in data:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")

    dump(out / "routing_val.jsonl", rows[:n_val])
    dump(out / "routing_train.jsonl", rows[n_val:])
    print(f"  balanced cap/route={cap}  total={len(rows)}  "
          f"train={len(rows) - n_val}  val={n_val}")
    print("  route counts:", dict(Counter(d["route"] for d in rows)))


if __name__ == "__main__":
    main()
