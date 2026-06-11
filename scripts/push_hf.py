"""ADA — push her to the PRIVATE HuggingFace repo XSamaelX/Ada.

CONFIDENTIAL: the repo MUST be private (Imperial Trade Secret). This script
hard-fails if it ever finds the repo public. Uploads weights + recipes +
a memory snapshot so a Space can boot a whole ADA; code ships in the Space
repo, not here.

    python scripts/push_hf.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

os.environ.pop("HF_TOKEN", None)   # a stale env token overrides the stored login

from huggingface_hub import HfApi  # noqa: E402

REPO = "XSamaelX/Ada"
ROOT = Path(__file__).resolve().parent.parent

FOLDERS = {                       # local dir -> path in repo
    "models/m1-merged": "models/m1-merged",
    "models/pm-int": "models/pm-int",
    "models/adapters": "models/adapters",
    "ada/skills/recipes": "recipes",
    "ada/executive/strategies": "strategies",
}
FILES = {
    "ada.json": "ada.json",
    "memory/ada_beliefs.json": "memory/ada_beliefs.json",
    "memory/ada_beliefs.emb.json": "memory/ada_beliefs.emb.json",
    "memory/ada_episodes.jsonl": "memory/ada_episodes.jsonl",
    "memory/ada_passages.jsonl": "memory/ada_passages.jsonl",
}

README = """---
license: other
license_name: imperial-trade-secret
license_link: LICENSE
---
# ADA — CONFIDENTIAL (Imperial Trade Secret)

Private storage for ADA's frozen core and mind snapshot. Do not mirror,
fork, or make public. M1 = merged Qwen3-4B (PT-BR SFT); PM/adapters are
proprietary. M2 (Qwen/Qwen2.5-Math-1.5B-Instruct) and the reranker
(nvidia/llama-nemotron-rerank-vl-1b-v2) load from their public repos.

Runtime/code lives in the private Space of the same name.
"""


def main() -> None:
    api = HfApi()
    me = api.whoami()["name"]
    print(f"authed as {me}")
    api.create_repo(REPO, repo_type="model", private=True, exist_ok=True)
    info = api.repo_info(REPO, repo_type="model")
    assert info.private, "CONFIDENTIALITY VIOLATION: repo is public — aborting"
    print(f"repo {REPO} ok (private)")

    api.upload_file(path_or_fileobj=README.encode("utf-8"),
                    path_in_repo="README.md", repo_id=REPO)
    for local, remote in FILES.items():
        p = ROOT / local
        if p.exists():
            api.upload_file(path_or_fileobj=str(p), path_in_repo=remote, repo_id=REPO)
            print(f"  file {local} -> {remote}")
    for local, remote in FOLDERS.items():
        p = ROOT / local
        if not p.exists():
            print(f"  skip {local} (missing)")
            continue
        print(f"  folder {local} -> {remote} …")
        api.upload_folder(folder_path=str(p), path_in_repo=remote, repo_id=REPO,
                          commit_message=f"upload {remote}")
    print("DONE — ADA is on the hub (private)")


if __name__ == "__main__":
    main()
