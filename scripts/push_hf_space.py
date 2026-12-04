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

from huggingface_hub import HfApi, get_token  # noqa: E402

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
            api.upload_file(path_or_fileobj=str(p), path_in_repo=dst,
                            repo_id=args.space, repo_type="space")

    api.upload_folder(
        folder_path=str(ROOT / "ada"),
        path_in_repo="ada",
        repo_id=args.space,
        repo_type="space",
        ignore_patterns=["**/__pycache__/**", "*.pyc"],
    )

    for stale in ("Dockerfile", "boot.py"):
        try:
            api.delete_file(stale, repo_id=args.space, repo_type="space")
        except Exception:
            pass

    # Recommended for Gradio 6 spaces with multi-GB model downloads on cold boot.
    api.add_space_variable(args.space, "GRADIO_SSR_MODE", "false")
    if args.model_repo:
        api.add_space_variable(args.space, "ADA_HF_REPO", args.model_repo)

    if args.pass_hf_token:
        tok = get_token()
        if not tok:
            raise SystemExit("--pass-hf-token requested, but no HF token is available.")
        api.add_space_secret(args.space, "HF_TOKEN", tok)

    if args.pause:
        api.pause_space(args.space)
        print(f"Uploaded and paused: https://huggingface.co/spaces/{args.space}")
    else:
        print(f"Uploaded and building: https://huggingface.co/spaces/{args.space}")
        print(f"Next: hf spaces logs {args.space} --build --follow")
        print(f"Test: python scripts/test_space.py --space {args.space}")


if __name__ == "__main__":
    main()
