"""ADA Space entrypoint — Gradio SDK + ZeroGPU.

Why this exists: ZeroGPU only runs on ``sdk: gradio`` Spaces and leases a GPU
per ``@spaces.GPU`` call (no resident VRAM). This module is the *only* place
that knows about ZeroGPU. It:

  1. pulls ADA from the private hub + resumes her cloud life (was boot.py)
  2. starts the LAMINUS bridge (unchanged)
  3. serves the SAME /api/* contract the Palace proxies to — so the dashboard,
     the proxy, the token, and ada-view.js never change
  4. routes GPU-bound calls (chat / think / hear) through module-level
     @gpu() functions that lease the GPU for the call, releasing it after

The local body never imports this file — dashboard/server.py still runs there
exactly as before. ADA's brain (dashboard/brain.py) is untouched.

Secrets expected on the Space:
  HF_TOKEN         — read access to XSamaelX/Ada (weights + mind snapshot)
  LAMINUS_SA_JSON  — service-account key so the bridge can dial the gateway
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

# ── 1. pull her body from the private hub ────────────────────────────
REPO = "XSamaelX/Ada"
print("[boot] pulling ADA from the hub (private)…")
snapshot_download(REPO, local_dir=".",
                  allow_patterns=["models/**", "memory/**", "ada.json"])

# resume THIS body's last life (auto-backup pushes to memory/live/hf-space/)
_live = Path("memory/live/hf-space")
if _live.is_dir():
    import shutil
    for f in _live.glob("*"):
        shutil.copy2(f, Path("memory") / f.name)
    print(f"[boot] resumed previous cloud life ({len(list(_live.glob('*')))} files)")

# ── 2. LAMINUS bridge (unchanged from boot.py) ───────────────────────
_sa = os.environ.get("LAMINUS_SA_JSON", "")
if _sa.strip():
    Path("secrets").mkdir(exist_ok=True)
    Path("secrets/laminus-bridge-sa.json").write_text(_sa, encoding="utf-8")
    subprocess.Popen([sys.executable, "-m", "dashboard.bridge_laminus"],
                     env={**os.environ, "ADA_BRIDGE_NAME": "hf-space"})
    print("[boot] bridge started (hf-space)")
else:
    print("[boot] LAMINUS_SA_JSON not set — console only, no /meme bridge")

# ── 3. build ADA's brain (same wrapper the local console uses) ────────
import gradio as gr  # noqa: E402
from fastapi import FastAPI, Request, Response  # noqa: E402

from ada.zerogpu import gpu  # noqa: E402
from ada.ice.backup import MindBackup  # noqa: E402
from dashboard.brain import Brain  # noqa: E402

BRAIN = Brain("ada.json", "models/pm-int")
BACKUP = MindBackup()
if os.environ.get("ADA_AUTO_BACKUP", "1") != "0":
    BACKUP.start_auto()

# ── GPU-bound calls: module-level so ZeroGPU never has to pickle a
#    Brain holding torch models. The lease moves the pipeline onto the
#    leased GPU for the call and releases it after. ─────────────────────
@gpu(duration=120)
def _chat(text: str, max_new_tokens: int) -> dict:
    with BRAIN._ensure().p.gpu_lease():
        return BRAIN.chat(text, max_new_tokens=max_new_tokens)


@gpu(duration=120)
def _think_start(text: str) -> dict:
    with BRAIN._ensure().p.gpu_lease():
        return BRAIN.think_start(text)


@gpu(duration=120)
def _think_step(tid: str) -> dict:
    with BRAIN._ensure().p.gpu_lease():
        return BRAIN.think_step(tid)


@gpu(duration=60)
def _hear(audio: bytes) -> dict:
    with BRAIN._ensure().p.gpu_lease():
        return BRAIN.hear(audio)


# ── 4. the /api/* contract (mirrors dashboard/server.py exactly) ──────
api = FastAPI()


def _json(obj: dict) -> Response:
    return Response(json.dumps(obj, ensure_ascii=False),
                    media_type="application/json; charset=utf-8")


@api.get("/api/status")
def status():
    return _json(BRAIN.status())


@api.get("/api/memory")
def memory(q: str = ""):
    return _json(BRAIN.memory(q))


@api.get("/api/episodes")
def episodes():
    return _json(BRAIN.episodes())


@api.get("/api/backup")
def backup_zip():
    body = BACKUP.zip_bytes()
    import time
    return Response(body, media_type="application/zip", headers={
        "Content-Disposition": f'attachment; filename="ada-mind-{int(time.time())}.zip"'})


@api.post("/api/hear")
async def hear(request: Request):
    return _json(_hear(await request.body()))


@api.post("/api/teach")
async def teach(request: Request):
    r = await request.json()
    return _json(BRAIN.teach(r.get("text", ""), r.get("kind", "auto"),
                             r.get("subject", "taught"), r.get("asr_confidence")))


@api.post("/api/route")
async def route(request: Request):
    return _json(BRAIN.route((await request.json()).get("text", "")))


@api.post("/api/power")
async def power(request: Request):
    return _json(BRAIN.power(bool((await request.json()).get("on", True))))


@api.post("/api/backup/push")
def backup_push():
    return _json(BACKUP.push())


@api.post("/api/chat")
async def chat(request: Request):
    r = await request.json()
    text = (r.get("text") or "").strip()
    if not text:
        return Response(json.dumps({"error": "empty"}), status_code=400,
                        media_type="application/json")
    return _json(_chat(text, int(r.get("max_new_tokens", 256))))


@api.post("/api/experience")
async def experience(request: Request):
    return _json(BRAIN.set_experience(bool((await request.json()).get("enabled", True))))


@api.post("/api/wipe_experience")
def wipe_experience():
    return _json(BRAIN.wipe_experience())


@api.post("/api/think/start")
async def think_start(request: Request):
    return _json(_think_start((await request.json()).get("text", "")))


@api.post("/api/think/step")
async def think_step(request: Request):
    return _json(_think_step((await request.json()).get("tid", "")))


@api.post("/api/think/edit")
async def think_edit(request: Request):
    r = await request.json()
    return _json(BRAIN.think_edit(r.get("tid", ""), r.get("index", 0), r.get("output", "")))


# ── 5. minimal Gradio app so the Space qualifies as sdk: gradio ───────
with gr.Blocks(title="ADA") as demo:
    gr.Markdown("### ADA — private console\nThe Commander's dashboard talks to "
                "`/api/*`. This page is just the ZeroGPU host.")
    _inp = gr.Textbox(label="Quick chat")
    _out = gr.Textbox(label="Answer")
    _inp.submit(lambda t: _chat(t, 256).get("answer", ""), _inp, _out)

app = gr.mount_gradio_app(api, demo, path="/")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "7860")))
