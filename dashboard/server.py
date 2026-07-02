"""ADA Console — standalone local dashboard server (its OWN thing, not the Palace).

A dependency-free stdlib server: serves the single-page console and a small JSON API
over ADA's brain. Teaching + memory + health work instantly (no GPU); chat lazy-loads
the frozen core on first use.

    python -m dashboard.server --port 8700
    # open http://127.0.0.1:8700

COMPARTMENTALIZED: only ADA's isolated components. Never the Empire's shared memory.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

_HERE = Path(__file__).resolve().parent


def build_handler(brain, backup=None):
    index_html = (_HERE / "index.html").read_text(encoding="utf-8")

    class Handler(BaseHTTPRequestHandler):
        def _json(self, code: int, obj: dict) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _html(self, html: str) -> None:
            body = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):  # quiet
            pass

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length", 0))
            return json.loads(self.rfile.read(n) or b"{}")

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                return self._html(index_html)
            if self.path == "/api/live":
                return self._json(200, {"ok": True})
            if self.path == "/api/status":
                return self._json(200, brain.status())
            if self.path.startswith("/api/memory"):
                from urllib.parse import urlparse, parse_qs
                q = parse_qs(urlparse(self.path).query).get("q", [""])[0]
                return self._json(200, brain.memory(q))
            if self.path.startswith("/api/episodes"):
                return self._json(200, brain.episodes())
            if self.path == "/api/backup" and backup:   # ⬇ her whole mind, zipped
                body = backup.zip_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Disposition",
                                 f'attachment; filename="ada-mind-{int(time.time())}.zip"')
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            return self._json(404, {"error": "not found"})

        def do_POST(self):
            try:
                if self.path == "/api/hear":   # M4: raw audio body → transcript+conf
                    n = int(self.headers.get("Content-Length", 0))
                    return self._json(200, brain.hear(self.rfile.read(n)))
                if self.path == "/api/teach":
                    req = self._body()
                    return self._json(200, brain.teach(
                        req.get("text", ""), req.get("kind", "auto"),
                        req.get("subject", "taught"), req.get("asr_confidence")))
                if self.path == "/api/route":   # routing probe — no generation
                    return self._json(200, brain.route(self._body().get("text", "")))
                if self.path == "/api/power":   # wake / sleep the heavy core
                    req = self._body()
                    on = bool(req.get("on", True))
                    if on and not bool(req.get("wait", False)):
                        return self._json(202, {
                            "brain_loaded": False,
                            "power": brain.wake_async(),
                        })
                    return self._json(200, brain.power(on))
                if self.path == "/api/backup/push" and backup:   # mind -> hub now
                    return self._json(200, backup.push())
                if self.path == "/api/chat":
                    req = self._body()
                    text = (req.get("text") or "").strip()
                    if not text:
                        return self._json(400, {"error": "empty"})
                    return self._json(200, brain.chat(
                        text, max_new_tokens=int(req.get("max_new_tokens", 256))))
                if self.path == "/api/experience":   # Layer-2 sandbox toggle (A/B)
                    return self._json(200, brain.set_experience(
                        bool(self._body().get("enabled", True))))
                if self.path == "/api/wipe_experience":
                    return self._json(200, brain.wipe_experience())
                if self.path == "/api/think/start":   # manual thinking mode
                    return self._json(200, brain.think_start(self._body().get("text", "")))
                if self.path == "/api/think/step":
                    return self._json(200, brain.think_step(self._body().get("tid", "")))
                if self.path == "/api/think/edit":
                    req = self._body()
                    return self._json(200, brain.think_edit(
                        req.get("tid", ""), req.get("index", 0), req.get("output", "")))
                return self._json(404, {"error": "not found"})
            except Exception as e:  # never crash the console on a bad request
                return self._json(500, {"error": f"{type(e).__name__}: {e}"})

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="ADA Console")
    ap.add_argument("--config", default="ada.json")
    ap.add_argument("--weights", default="models/pm-int")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8700)
    args = ap.parse_args()

    from ada.ice.backup import MindBackup
    from dashboard.brain import Brain
    brain = Brain(args.config, args.weights)
    backup = MindBackup()
    if os.environ.get("ADA_AUTO_BACKUP", "1") != "0":
        backup.start_auto()   # debounced mind -> hub push (versioned by git)
    st = brain.status()
    print(f"  ADA Console — ICE {st['graphiti_url']} (session={st['session']}), "
          f"{st['memory_items']} memories. Brain lazy-loads on first chat.")
    srv = ThreadingHTTPServer((args.host, args.port), build_handler(brain, backup))
    print(f"  open  http://{args.host}:{args.port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.shutdown()


if __name__ == "__main__":
    main()
