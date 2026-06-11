"""ADA — mind backup: her memory is the one thing that must never be lost.

Three surfaces, one private vault (the HF model repo, git-backed = every
push is a versioned snapshot):

  zip_bytes()   — the whole memory dir as a zip (the console's ⬇ mind button)
  push()        — upload memory files to memory/live/<host>/ in XSamaelX/Ada
  start_auto()  — background thread: debounced push whenever the files change

Each body backs up under its own host tag (home PC, hf-space, …), so lives
never clobber each other; merging them is the Sleep phase's job. The
canonical boot snapshot at memory/ is updated by scripts/push_hf.py.
"""

from __future__ import annotations

import io
import os
import socket
import threading
import time
import zipfile
from pathlib import Path

REPO = "XSamaelX/Ada"
FILES = ("ada_beliefs.json", "ada_beliefs.emb.json", "ada_episodes.jsonl",
         "ada_passages.jsonl")
_SKIP_EXT = {".log", ".err", ".wal"}


class MindBackup:
    def __init__(self, memory_dir: str | Path = "memory", repo: str = REPO,
                 host: str | None = None, interval_s: int = 300) -> None:
        self.dir = Path(memory_dir)
        self.repo = repo
        self.host = host or os.environ.get("ADA_BRIDGE_NAME") or socket.gethostname()
        self.interval_s = interval_s
        self.last_push: float | None = None
        self._pushed_mtimes: dict[str, float] = {}
        self._api = None
        self._err: str | None = None

    # ── download (zip of the whole memory dir, archives included) ────
    def zip_bytes(self) -> bytes:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(self.dir.glob("*")):
                if p.is_file() and p.suffix not in _SKIP_EXT:
                    try:
                        data = p.read_bytes()   # read first: no partial entries
                    except OSError:   # e.g. the live Kuzu db holds its lock
                        z.writestr(p.name + ".SKIPPED.txt",
                                   "locked by a running daemon at backup time")
                        continue
                    z.writestr(p.name, data)
        return buf.getvalue()

    # ── hub push (private repo, hard privacy check) ──────────────────
    def _hub(self):
        if self._api is None:
            # home PC: a stale HF_TOKEN env overrides the stored login — drop
            # it. On a Space the env token IS the credential — keep it.
            if not os.environ.get("SPACE_ID"):
                os.environ.pop("HF_TOKEN", None)
            from huggingface_hub import HfApi
            self._api = HfApi()
            assert self._api.repo_info(self.repo).private, \
                "CONFIDENTIALITY VIOLATION: backup repo is public"
        return self._api

    def _changed(self) -> list[Path]:
        out = []
        for name in FILES:
            p = self.dir / name
            if p.exists() and p.stat().st_mtime > self._pushed_mtimes.get(name, 0):
                out.append(p)
        return out

    def push(self) -> dict:
        """Push changed memory files to memory/live/<host>/ (a hub commit)."""
        changed = self._changed()
        if not changed:
            return {"pushed": [], "host": self.host}
        api = self._hub()
        for p in changed:
            api.upload_file(path_or_fileobj=str(p),
                            path_in_repo=f"memory/live/{self.host}/{p.name}",
                            repo_id=self.repo,
                            commit_message=f"mind backup ({self.host}): {p.name}")
            self._pushed_mtimes[p.name] = p.stat().st_mtime
        self.last_push = time.time()
        return {"pushed": [p.name for p in changed], "host": self.host}

    # ── auto (debounced; never crashes the console) ──────────────────
    def start_auto(self) -> None:
        def loop():
            while True:
                time.sleep(self.interval_s)
                try:
                    r = self.push()
                    if r["pushed"]:
                        print(f"  [backup] mind -> hub ({self.host}): "
                              f"{', '.join(r['pushed'])}")
                    self._err = None
                except Exception as e:   # offline / no token: retry next tick
                    if self._err != str(e):
                        print(f"  [backup] paused: {type(e).__name__}: {e}")
                        self._err = str(e)
        threading.Thread(target=loop, daemon=True).start()

    def status(self) -> dict:
        return {"host": self.host, "repo": self.repo,
                "last_push": self.last_push, "error": self._err}
