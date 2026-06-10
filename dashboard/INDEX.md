# dashboard/ — ADA Console

Standalone local dashboard for ADA (chat · brain trace · teach-like-a-child). Talks only
to ADA's isolated components. See [README.md](README.md).

| File | Role |
|------|------|
| `server.py` | Stdlib HTTP server: serves the UI + JSON API (`/api/status`, `/api/chat`, `/api/teach`, `/api/memory`). Lazy-loads the brain. |
| `brain.py` | Introspective wrapper over ADA's pipeline — exposes route scores, ICE recall, M2 solution + copied span; instant teach/memory (no GPU). |
| `index.html` | Single-page console: chat (+ voice), live brain panel, crystallized-memory browser, teach mode. |
| `README.md` | How to run + compartmentalization. |

**Run:** `python -m dashboard.server --port 8700` → http://127.0.0.1:8700
(needs ICE up: `scripts/start_ice.ps1`).
