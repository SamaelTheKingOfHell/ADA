# dashboard/ — ADA Console

Standalone local dashboard for ADA (chat · brain trace · teach-like-a-child). Talks only
to ADA's isolated components. See [README.md](README.md).

| File | Role |
|------|------|
| `server.py` | Stdlib HTTP server: lightweight `/api/live`, rich status, and asynchronous `/api/power` wake support. |
| `brain.py` | Introspective wrapper with wake phases, placement/VRAM status, route traces, manual thinking, and no-GPU memory operations. |
| `index.html` | Single-page console: chat (+ voice), live brain panel, belief browser (layer/confidence/conflict badges), Experience tab (autobiography, sandbox, wipe), teach mode, 🧭 manual thinking stepper. |
| `bridge_laminus.py` | LAMINUS reverse bridge: outbound-only RTDB listener (no inbound port) forwarding /meme requests to the local console and writing responses + presence back. Only conversation + a minimal trace transit the cloud. Needs `secrets/laminus-bridge-sa.json` (gitignored). |
| `README.md` | How to run + compartmentalization. |

**Run:** `scripts/start_runtime.ps1` → http://127.0.0.1:8700
(selects CUDA Python and starts private ICE first).
**Remote:** `scripts/start_bridge.ps1` → https://laminus-secret-gateway-260606.web.app/meme
(Google-authed, Commander-only).
