# dashboard/ — ADA Console

Standalone local dashboard for ADA (chat · brain trace · teach-like-a-child). Talks only
to ADA's isolated components. See [README.md](README.md).

| File | Role |
|------|------|
| `server.py` | Stdlib HTTP server: UI + JSON API (`/api/status`, `/api/chat`, `/api/teach`, `/api/memory`, `/api/episodes`, `/api/experience`, `/api/wipe_experience`, `/api/think/{start,step,edit}`, `/api/route` probe, `/api/power` on/off). Lazy-loads the brain. |
| `brain.py` | Introspective wrapper over ADA's pipeline — route scores, ICE recall + confidence, M2 solution + copied span, observe loop; manual-thinking sessions; instant teach/memory (no GPU). |
| `index.html` | Single-page console: chat (+ voice), live brain panel, belief browser (layer/confidence/conflict badges), Experience tab (autobiography, sandbox, wipe), teach mode, 🧭 manual thinking stepper. |
| `bridge_laminus.py` | LAMINUS reverse bridge: outbound-only RTDB listener (no inbound port) forwarding /meme requests to the local console and writing responses + presence back. Only conversation + a minimal trace transit the cloud. Needs `secrets/laminus-bridge-sa.json` (gitignored). |
| `README.md` | How to run + compartmentalization. |

**Run:** `python -m dashboard.server --port 8700` → http://127.0.0.1:8700
(needs ICE up: `scripts/start_ice.ps1`).
**Remote:** `scripts/start_bridge.ps1` → https://laminus-secret-gateway-260606.web.app/meme
(Google-authed, Commander-only).
