"""ADA Space boot: pull her from the private model repo, start console + bridge.

Secrets expected on the Space:
  HF_TOKEN         — read access to XSamaelX/Ada (weights + mind snapshot)
  LAMINUS_SA_JSON  — service-account key so the bridge can dial the gateway

The console binds 0.0.0.0:7860 (the Space URL serves the FULL console UI —
private Space, so only the Commander can open it). The bridge makes this
Space answer /meme exactly like the home PC does; the claim guard keeps the
two from double-answering. NOTE: memory writes here are ephemeral (snapshot
mind) until a sync/Sleep mechanism exists.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

REPO = "XSamaelX/Ada"

print("[boot] pulling ADA from the hub (private)…")
snapshot_download(REPO, local_dir=".",
                  allow_patterns=["models/**", "memory/**", "ada.json"])

sa = os.environ.get("LAMINUS_SA_JSON", "")
if sa.strip():
    Path("secrets").mkdir(exist_ok=True)
    Path("secrets/laminus-bridge-sa.json").write_text(sa, encoding="utf-8")
    env = {**os.environ, "ADA_BRIDGE_NAME": "hf-space"}
    subprocess.Popen([sys.executable, "-m", "dashboard.bridge_laminus"], env=env)
    print("[boot] bridge started (hf-space)")
else:
    print("[boot] LAMINUS_SA_JSON not set — console only, no /meme bridge")

port = os.environ.get("PORT", "7860")
os.execv(sys.executable, [sys.executable, "-m", "dashboard.server",
                          "--host", "0.0.0.0", "--port", port])
