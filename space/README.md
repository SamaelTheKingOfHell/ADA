---
title: Ada
emoji: 🧠
colorFrom: purple
colorTo: indigo
sdk: gradio
app_file: app.py
pinned: false
---

# ADA — CONFIDENTIAL (Imperial Trade Secret)

Private Space. **Keep paused unless turned on** — that is the whole point:
zero compute until the Commander wakes her.

- Space URL = the full ADA console (private; only you can open it)
- the bridge makes this Space answer https://laminus-secret-gateway-260606.web.app/meme
  exactly like the home PC; an atomic claim keeps both from double-answering
- weights + mind snapshot pull from the private model repo `XSamaelX/Ada`
- hardware: **ZeroGPU** — the GPU is leased per `/api/chat` (and think/hear)
  call and released after; M1+M2 stay resident on CPU between calls. No
  always-on GPU, no idle compute. Cold calls pay container-wake + lease, so the
  Palace gives GPU routes a 90s proxy budget (`ADA_INFER_TIMEOUT_MS`).
- memory written here is ephemeral (snapshot mind) until Sleep/sync exists
