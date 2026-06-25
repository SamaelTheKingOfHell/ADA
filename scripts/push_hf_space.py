"""ADA — build the PRIVATE HF Space (spaces/XSamaelX/Ada) and leave it PAUSED.

The Space is her cloud body: console UI + LAMINUS bridge, weights pulled from
the private model repo at boot. Created paused — zero compute until the
Commander presses start (and optionally attaches a GPU).

    python scripts/push_hf_space.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

os.environ.pop("HF_TOKEN", None)   # stale env token overrides the stored login

from huggingface_hub import HfApi, get_token  # noqa: E402

SPACE = "XSamaelX/Ada"
ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    api = HfApi()
    print(f"authed as {api.whoami()['name']}")
    # Gradio SDK so the Space can use ZeroGPU (per-call GPU lease). create_repo's
    # space_sdk only applies on first creation; the README front-matter (sdk:
    # gradio, app_file: app.py) is the authority on every push.
    api.create_repo(SPACE, repo_type="space", space_sdk="gradio",
                    private=True, exist_ok=True)
    info = api.repo_info(SPACE, repo_type="space")
    assert info.private, "CONFIDENTIALITY VIOLATION: space is public — aborting"

    # space scaffolding at the repo root (Gradio SDK runs app.py)
    for name in ("app.py", "requirements.txt", "README.md"):
        api.upload_file(path_or_fileobj=str(ROOT / "space" / name),
                        path_in_repo=name, repo_id=SPACE, repo_type="space")
    # retire the old Docker-SDK scaffolding if it lingers from a prior push
    for stale in ("Dockerfile", "boot.py"):
        try:
            api.delete_file(stale, repo_id=SPACE, repo_type="space")
        except Exception:
            pass
    # her code (the trade secret rides in the PRIVATE space repo)
    for folder in ("ada", "dashboard"):
        api.upload_folder(folder_path=str(ROOT / folder), path_in_repo=folder,
                          repo_id=SPACE, repo_type="space",
                          ignore_patterns=["**/__pycache__/**", "*.pyc"])
    api.upload_file(path_or_fileobj=str(ROOT / "ada.json"),
                    path_in_repo="ada.json", repo_id=SPACE, repo_type="space")
    print("code uploaded")

    # secrets: weights pull + bridge credentials
    api.add_space_secret(SPACE, "HF_TOKEN", get_token())
    sa = (ROOT / "secrets" / "laminus-bridge-sa.json")
    if sa.exists():
        api.add_space_secret(SPACE, "LAMINUS_SA_JSON",
                             sa.read_text(encoding="utf-8"))
        print("secrets set (HF_TOKEN, LAMINUS_SA_JSON)")
    else:
        print("secrets set (HF_TOKEN only — no SA key found)")

    api.pause_space(SPACE)
    print(f"DONE — https://huggingface.co/spaces/{SPACE} is PRIVATE and PAUSED "
          f"(zero compute until you start it)")


if __name__ == "__main__":
    main()
