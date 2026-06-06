"""ADA — command-line entry point.

    python -m ada.cli health                 # check Imperial Memory Fabric (no models)
    python -m ada.cli run "<query>" [--weights DIR]
    python -m ada.cli eval data.jsonl [--weights DIR] [--verbose]

``health`` needs only httpx + the running daemons; ``run``/``eval`` load the models.
"""

from __future__ import annotations

import argparse
import json
import sys

try:  # Windows consoles default to cp1252; ADA output (incl. PT-BR) is UTF-8
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from ada.config import ADAConfig


def _cfg(args: argparse.Namespace) -> ADAConfig:
    return ADAConfig.load(args.config) if args.config else ADAConfig.default()


def cmd_health(args: argparse.Namespace) -> None:
    from ada.ice import MemoryFabric

    mf = MemoryFabric(_cfg(args).ice)
    try:
        print(json.dumps(mf.health(), indent=2))
    finally:
        mf.close()


def cmd_run(args: argparse.Namespace) -> None:
    from ada.pipeline import ADAPipeline

    pipe = ADAPipeline.from_config(_cfg(args), weights_dir=args.weights)
    print(json.dumps(pipe.run(args.query), ensure_ascii=False, indent=2))


def cmd_eval(args: argparse.Namespace) -> None:
    from ada.eval import evaluate
    from ada.pipeline import ADAPipeline

    pipe = ADAPipeline.from_config(_cfg(args), weights_dir=args.weights)
    print(json.dumps(evaluate(pipe, args.dataset, verbose=args.verbose), indent=2))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="ada", description="ADA CLI")
    p.add_argument("--config", help="path to an ADAConfig JSON (optional)")
    sub = p.add_subparsers(dest="cmd", required=True)

    h = sub.add_parser("health", help="check the Imperial Memory Fabric")
    h.set_defaults(func=cmd_health)

    r = sub.add_parser("run", help="run one query end-to-end")
    r.add_argument("query")
    r.add_argument("--weights", help="dir with trained tm1.pt/tm2.pt/pm.pt")
    r.set_defaults(func=cmd_run)

    e = sub.add_parser("eval", help="evaluate on a jsonl dataset")
    e.add_argument("dataset")
    e.add_argument("--weights")
    e.add_argument("--verbose", action="store_true")
    e.set_defaults(func=cmd_eval)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
