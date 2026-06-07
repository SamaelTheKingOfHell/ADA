"""ADA chat service — where the Delegator hooks up when ADA is ready.

Loads the full pipeline once, serves a tiny stdlib HTTP API (no extra deps):
    GET  /health          -> {"ready": bool, "quality": "preview"}
    POST /chat {"query"}  -> {"answer", "route", "used_ice"}

COMPARTMENTALIZED: runs from ada.json, which points ICE at ADA's OWN isolated memory
(separate ports + its own DB) and sets use_gateway=false — ADA never reads or writes
the Empire's shared hive mind. See DEPLOY.md.

    python -m ada.serve --config ada.json --weights models/pm-int --port 8600
"""

from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def build_handler(pipeline):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, obj: dict) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):  # quiet
            pass

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"ready": True, "quality": "preview", "service": "ada"})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/chat":
                return self._send(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length", 0))
                req = json.loads(self.rfile.read(n) or b"{}")
                query = (req.get("query") or "").strip()
                if not query:
                    return self._send(400, {"error": "missing 'query'"})
                out = pipeline.run(query, max_new_tokens=req.get("max_new_tokens", 320))
                self._send(200, out)
            except Exception as e:  # never crash the server on a bad request
                self._send(500, {"error": f"{type(e).__name__}: {e}"})

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="ADA chat service")
    ap.add_argument("--config", default="ada.json")
    ap.add_argument("--weights", default="models/pm-int")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8600)
    args = ap.parse_args()

    from ada.config import ADAConfig
    from ada.pipeline import ADAPipeline

    cfg = ADAConfig.load(args.config)
    assert not cfg.ice.use_gateway, "COMPARTMENTALIZATION: ADA must not use the Empire gateway"
    print(f"  loading ADA pipeline (config={args.config}, weights={args.weights}) ...")
    pipe = ADAPipeline.from_config(cfg, weights_dir=args.weights)
    print(f"  ICE -> Letta {cfg.ice.letta_url} / Graphiti {cfg.ice.graphiti_url} "
          f"(isolated, gateway off, session={cfg.ice.session_id})")

    srv = ThreadingHTTPServer((args.host, args.port), build_handler(pipe))
    print(f"  ADA chat service ready on http://{args.host}:{args.port}  (POST /chat)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.shutdown()


if __name__ == "__main__":
    main()
