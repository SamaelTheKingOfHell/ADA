"""ADA — create/update and configure a Hugging Face Gradio + ZeroGPU Space.

Uploads the standalone demo (`space/app.py`, `space/requirements.txt`,
`space/README.md`), core `ada/` package, `ada.json`, `LICENSE`, and
`TECHNICAL_REPORT.md` to a Hugging Face Space configured for ZeroGPU.

Examples:
    hf auth login
    python scripts/push_hf_space.py
    python scripts/push_hf_space.py --space XSamaelX/Ada --model-repo XSamaelX/Ada --pass-hf-token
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

from huggingface_hub import (  # noqa: E402
    CommitOperationAdd,
    CommitOperationDelete,
    HfApi,
    get_token,
)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SPACE = "XSamaelX/Ada"


def main() -> None:
    ap = argparse.ArgumentParser(description="Push ADA demo to a Hugging Face ZeroGPU Space")
    ap.add_argument("--space", default=os.environ.get("ADA_SPACE_ID", DEFAULT_SPACE),
                    help=f"Target Space id (default: {DEFAULT_SPACE})")
    ap.add_argument("--visibility", choices=["public", "private"], default="public",
                    help="Space visibility (default: public)")
    ap.add_argument("--hardware", default="zero-a10g",
                    help="Space hardware flavor (default: zero-a10g)")
    ap.add_argument("--model-repo", default=os.environ.get("ADA_HF_REPO", ""),
                    help="Optional HF model repo (e.g. XSamaelX/Ada) holding custom weights")
    ap.add_argument("--pass-hf-token", action="store_true",
                    help="Store active HF token as Space secret HF_TOKEN (needed only for private model repos)")
    ap.add_argument("--pause", action="store_true",
                    help="Pause Space after upload instead of leaving it active")
    args = ap.parse_args()

    if not args.space or "/" not in args.space:
        raise SystemExit(f"Pass --space <namespace>/<name> (default: {DEFAULT_SPACE}).")

    api = HfApi()
    try:
        who = api.whoami()
    except Exception as exc:
        raise SystemExit(
            f"Not logged in to Hugging Face ({exc}). Run `hf auth login` first."
        ) from exc
    print(f"Authenticated as {who['name']}")

    is_private = args.visibility == "private"
    api.create_repo(
        args.space,
        repo_type="space",
        space_sdk="gradio",
        space_hardware=args.hardware,
        private=is_private,
        exist_ok=True,
    )
    api.update_repo_settings(args.space, private=is_private, repo_type="space")

    # Recommended for Gradio 6 spaces with multi-GB model downloads on cold boot.
    api.add_space_variable(args.space, "GRADIO_SSR_MODE", "false")
    if args.model_repo:
        api.add_space_variable(args.space, "ADA_HF_REPO", args.model_repo)

    if args.pass_hf_token:
        tok = get_token()
        if not tok:
            raise SystemExit("--pass-hf-token requested, but no HF token is available.")
        api.add_space_secret(args.space, "HF_TOKEN", tok)

    ops: list[CommitOperationAdd | CommitOperationDelete] = []
    for src, dst in (
        ("space/app.py", "app.py"),
        ("space/requirements.txt", "requirements.txt"),
        ("space/README.md", "README.md"),
        ("space/TESTING.md", "TESTING.md"),
        ("ada.json", "ada.json"),
        ("LICENSE", "LICENSE"),
        ("TECHNICAL_REPORT.md", "TECHNICAL_REPORT.md"),
    ):
        p = ROOT / src
        if p.exists():
            ops.append(CommitOperationAdd(path_in_repo=dst, path_or_fileobj=str(p)))

    ada_dir = ROOT / "ada"
    for p in sorted(ada_dir.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts or p.suffix == ".pyc":
            continue
        dst = f"ada/{p.relative_to(ada_dir).as_posix()}"
        ops.append(CommitOperationAdd(path_in_repo=dst, path_or_fileobj=str(p)))

    existing = set(api.list_repo_files(args.space, repo_type="space"))
    for stale in ("Dockerfile", "boot.py"):
        if stale in existing:
            ops.append(CommitOperationDelete(path_in_repo=stale))
    for path_in_repo in sorted(existing):
        if path_in_repo.startswith("dashboard/"):
            ops.append(CommitOperationDelete(path_in_repo=path_in_repo))

    commit_info = api.create_commit(
        repo_id=args.space,
        repo_type="space",
        operations=ops,
        commit_message="Deploy ADA Gradio + ZeroGPU Space",
    )
    print(f"Committed Space snapshot: {commit_info.commit_url}")

    rt = api.get_space_runtime(args.space)
    if args.pause:
        api.pause_space(args.space)
        print(f"Uploaded and paused: https://huggingface.co/spaces/{args.space}")
    else:
        current_hw = rt.requested_hardware or rt.hardware
        if current_hw != args.hardware:
            api.request_space_hardware(args.space, hardware=args.hardware)
            print(f"Requested Space hardware: {args.hardware}")
        if rt.stage == "PAUSED":
            api.restart_space(args.space)
            print("Restarted previously paused Space")
        print(f"Uploaded and building: https://huggingface.co/spaces/{args.space}")
        print(f"Next: hf spaces logs {args.space} --build --follow")
        print(f"Test: uv run --project \"{ROOT}\" --python 3.12 --with \"gradio==6.33.0\" --with \"fastapi<0.140\" --with spaces --with gradio_client --with pyyaml --with numpy --with httpx python \"{ROOT / 'scripts' / 'test_space.py'}\" --space {args.space}")


if __name__ == "__main__":
    main()
