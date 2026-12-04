"""ADA — upload optional fine-tuned specialists, adapters, and PM checkpoints to HF Hub.

By default the Space runs with public base models (`Qwen/Qwen3-4B` and
`Qwen/Qwen2.5-Math-1.5B-Instruct`). Use this script when you also want to host
local fine-tuned weights (`models/m1-merged`, `models/pm-int`, `models/adapters`)
in a Hugging Face model repository and wire it via `ADA_HF_REPO`.

    hf auth login
    python scripts/push_hf.py --repo XSamaelX/Ada --visibility private
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from huggingface_hub import HfApi  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPO = "XSamaelX/Ada"

FOLDERS = {
    "models/m1-merged": "models/m1-merged",
    "models/pm-int": "models/pm-int",
    "models/adapters": "models/adapters",
    "ada/skills/recipes": "recipes",
    "ada/executive/strategies": "strategies",
}
FILES = {
    "ada.json": "ada.json",
    "LICENSE": "LICENSE",
}

MODEL_CARD = """---
license: other
---
# ADA Weights & Adapters

Checkpoint bundle for ADA's modular cognitive architecture:
- `models/m1-merged`: Qwen3-4B PT-BR LoRA SFT merged language specialist
- `models/adapters`: cross-modal `TM1` / `TM2` sequence adapters
- `models/pm-int`: orchestrator `PM` checkpoint

`M2` (`Qwen/Qwen2.5-Math-1.5B-Instruct`) loads directly from upstream.
See `LICENSE` (`ADA Revenue-Share License v1.0`).
"""


def main() -> None:
    ap = argparse.ArgumentParser(description="Upload ADA model weights to HF Hub")
    ap.add_argument("--repo", default=os.environ.get("ADA_HF_REPO", DEFAULT_REPO),
                    help=f"Target HF model repository (default: {DEFAULT_REPO})")
    ap.add_argument("--visibility", choices=["public", "private"], default="private",
                    help="Model repo visibility (default: private)")
    ap.add_argument("--include-memory", action="store_true",
                    help="Also upload local memory/ files (disabled by default)")
    args = ap.parse_args()

    if not args.repo or "/" not in args.repo:
        raise SystemExit(f"Pass --repo <namespace>/<name> (default: {DEFAULT_REPO}).")

    api = HfApi()
    me = api.whoami()["name"]
    print(f"Authenticated as {me}")
    api.create_repo(
        args.repo,
        repo_type="model",
        private=(args.visibility == "private"),
        exist_ok=True,
    )

    api.upload_file(path_or_fileobj=MODEL_CARD.encode("utf-8"),
                    path_in_repo="README.md", repo_id=args.repo, repo_type="model")

    files = dict(FILES)
    if args.include_memory:
        for mf in (
            "memory/ada_beliefs.json",
            "memory/ada_beliefs.emb.json",
            "memory/ada_episodes.jsonl",
            "memory/ada_passages.jsonl",
        ):
            files[mf] = mf

    for local, remote in files.items():
        p = ROOT / local
        if p.exists():
            api.upload_file(path_or_fileobj=str(p), path_in_repo=remote,
                            repo_id=args.repo, repo_type="model")
            print(f"  file {local} -> {remote}")

    for local, remote in FOLDERS.items():
        p = ROOT / local
        if not p.exists():
            print(f"  skip {local} (missing)")
            continue
        print(f"  folder {local} -> {remote} ...")
        api.upload_folder(folder_path=str(p), path_in_repo=remote,
                          repo_id=args.repo, repo_type="model",
                          commit_message=f"upload {remote}")

    print(f"Done: https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()
