"""ADA Phase 3 (routing) — supervised routing head for the PM.

    query → M1 → TM1 (frozen) → shared tokens → PM.route → CE vs labeled route.

Reuses the SMAI routing dataset (8,640 labeled queries: M1 / M2 / M1+M2 / ICE / NONE).
Query shared-tokens are pre-encoded once (M1 + TM1 frozen), then the PM router trains
on the cached features — fast and memory-light. Gate: routing accuracy ≥ 85%.

    python scripts/train_pm_routing.py --m1 models/m1-ptbr --tm1 models/adapters/tm1.pt \
        --train "D:/.../SMAI/data/routing_train.jsonl" \
        --val "D:/.../SMAI/data/routing_val.jsonl" --output models/pm
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

try:  # Windows consoles default to cp1252; our output (incl. PT-BR) is UTF-8
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ada.adapters import TranslationAdapter  # noqa: E402
from ada.config import ADAConfig, ROUTE_LABELS  # noqa: E402
from ada.orchestrator import PM  # noqa: E402

ROUTE_TO_IDX = {r: i for i, r in enumerate(ROUTE_LABELS)}


def load_routing(path: str) -> tuple[list[str], list[int]]:
    queries, labels = [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        route = rec.get("route")
        if route in ROUTE_TO_IDX and rec.get("query"):
            queries.append(rec["query"])
            labels.append(ROUTE_TO_IDX[route])
    return queries, labels


@torch.no_grad()
def encode_features(queries: list[str], m1, tm1, batch_size: int) -> torch.Tensor:
    feats = []
    for i in range(0, len(queries), batch_size):
        h, mask = m1.encode(queries[i:i + batch_size])
        feats.append(tm1.encode(h.float(), mask).cpu())
    return torch.cat(feats, dim=0)  # (N, K, D)


def main() -> None:
    ap = argparse.ArgumentParser(description="ADA Phase 3 — PM routing")
    ap.add_argument("--m1", default="Qwen/Qwen3-4B")
    ap.add_argument("--tm1", required=True, help="trained tm1.pt")
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--output", default="models/pm")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--encode-batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    args = ap.parse_args()

    from ada.specialists import M1LanguageSpecialist

    cfg = ADAConfig.default()
    d, k, device = cfg.shared.shared_dim, cfg.shared.k_tokens, cfg.runtime.device

    m1 = M1LanguageSpecialist(args.m1, device)
    tm1 = TranslationAdapter(m1.hidden_size, d, k,
                             specialist_input_dim=m1.hidden_size).to(device)
    tm1.load_state_dict(torch.load(args.tm1, map_location=device))
    tm1.eval()
    for p in tm1.parameters():
        p.requires_grad_(False)

    tr_q, tr_y = load_routing(args.train)
    va_q, va_y = load_routing(args.val)
    print(f"  routing train={len(tr_q)} val={len(va_q)}")
    tr_x = encode_features(tr_q, m1, tm1, args.encode_batch).to(device)
    va_x = encode_features(va_q, m1, tm1, args.encode_batch).to(device)
    tr_y = torch.tensor(tr_y, device=device)
    va_y = torch.tensor(va_y, device=device)

    pm = PM(d, k, cfg.pm.hidden, cfg.pm.num_routes, cfg.pm.dropout).to(device)
    opt = torch.optim.AdamW(pm.parameters(), lr=args.lr, weight_decay=0.01)

    best = 0.0
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        pm.train()
        perm = torch.randperm(tr_x.size(0), device=device)
        for i in range(0, tr_x.size(0), args.batch_size):
            idx = perm[i:i + args.batch_size]
            loss = F.cross_entropy(pm.route(tr_x[idx]), tr_y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

        pm.eval()
        with torch.no_grad():
            acc = (pm.route(va_x).argmax(-1) == va_y).float().mean().item()
        if acc > best:
            best = acc
            torch.save(pm.state_dict(), out / "pm.pt")
        if epoch % 5 == 0 or epoch == 1:
            print(f"  epoch {epoch:3d}  val_route_acc={acc:.3f}"
                  f"{'  *BEST*' if acc == best else ''}")

    gate = best >= 0.85
    print(f"\n  Best routing acc={best:.3f}  gate(≥0.85): "
          f"{'PASS' if gate else 'FAIL'}  → {out}/pm.pt")


if __name__ == "__main__":
    main()
