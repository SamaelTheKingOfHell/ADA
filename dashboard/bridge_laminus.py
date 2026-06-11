"""ADA — LAMINUS reverse bridge: remote access with NO inbound port.

The PC is not on an open network, so the connection is reversed: this daemon
dials OUT to the LAMINUS Secret Gateway's RTDB and listens for requests the
/meme web console (Google-authed, Commander-only) queues there.

    /meme page ──▶ laminus/v1/meme/requests/{id}    (RTDB, rules-locked)
    this bridge ◀── outbound SSE listener
    this bridge ──▶ http://127.0.0.1:8700           (ADA console, localhost)
    this bridge ──▶ laminus/v1/meme/responses/{id}  (Admin SDK)
    /meme page ◀── onValue(responses/{id})

SECRECY: the public page and path are anonymous ("meme") — her NAME is data
this bridge writes to the rules-locked branding node after auth, so no public
asset ever names the system.

What transits the cloud is the conversation itself plus a minimal trace
(skill, confidence, curiosity, distilled lessons) — never her belief dumps,
prompts, or M2 internals. Weights and memory never leave the machine.

    python -m dashboard.bridge_laminus
    # needs secrets/laminus-bridge-sa.json (gitignored service-account key)
"""

from __future__ import annotations

import argparse
import os
import socket
import sys
import threading
import time

import requests as http

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

DB_URL = "https://laminus-secret-gateway-260606-default-rtdb.firebaseio.com"
BASE = "laminus/v1/meme"
HEARTBEAT_S = 30
BRANDING = {"name": "ADA", "prompt": "Fale com a ADA…"}
HOST = os.environ.get("ADA_BRIDGE_NAME") or socket.gethostname()

# the slice of the brain trace the remote console renders — everything else
# (prompts, belief recall dumps, M2 solutions) stays on this machine
_TRACE_KEYS = ("skill", "skill_score", "recall_confidence", "used_m2", "curious")


class Bridge:
    def __init__(self, console: str, cred_path: str) -> None:
        import firebase_admin
        from firebase_admin import credentials, db
        firebase_admin.initialize_app(credentials.Certificate(cred_path),
                                      {"databaseURL": DB_URL})
        self.db = db
        self.console = console.rstrip("/")
        self.seen: set[str] = set()

    # ── request processing ───────────────────────────────────────────
    def _answer(self, kind: str, text: str) -> dict:
        if kind == "status":
            r = http.get(f"{self.console}/api/status", timeout=30).json()
            return {"status": {"beliefs": r["beliefs"]["total"],
                               "episodes": r["episodes"],
                               "brain_loaded": r["brain_loaded"]}}
        if kind == "teach":
            r = http.post(f"{self.console}/api/teach", json={"text": text},
                          timeout=120).json()
            return {"stored": bool(r.get("units"))}
        r = http.post(f"{self.console}/api/chat", json={"text": text},
                      timeout=600).json()
        t = r.get("trace") or {}
        trace = {k: t.get(k) for k in _TRACE_KEYS}
        obs = t.get("observed") or {}
        trace["observed"] = {"distilled": obs.get("distilled") or [],
                             "feedback": obs.get("feedback")}
        return {"answer": r.get("answer", ""), "trace": trace}

    def _claim(self, rid: str) -> bool:
        """Atomically claim a queued request — when this PC's bridge and the HF
        Space's bridge are BOTH online, exactly one answers. (A bridge that dies
        mid-claim orphans the request; the page just shows it unanswered.)"""
        won = {"ok": False}

        def tx(cur):
            if cur == "queued":
                won["ok"] = True
                return f"claimed:{HOST}"
            won["ok"] = False
            return cur          # someone else's — leave untouched (None aborts)

        try:
            self.db.reference(f"{BASE}/requests/{rid}/status").transaction(tx)
        except Exception:
            return False
        return won["ok"]

    def _process(self, rid: str, req: dict) -> None:
        if rid in self.seen or not isinstance(req, dict):
            return
        self.seen.add(rid)
        if req.get("status") != "queued" or not self._claim(rid):
            return
        kind = req.get("kind", "chat")
        text = (req.get("text") or "").strip()
        print(f"  ◀ {kind}: {text[:80]}")
        try:
            resp = self._answer(kind, text)
        except Exception as e:
            resp = {"error": f"{type(e).__name__}: {e}"}
        resp["respondedAt"] = int(time.time() * 1000)
        self.db.reference(f"{BASE}/responses/{rid}").set(resp)
        self.db.reference(f"{BASE}/requests/{rid}").delete()
        print(f"  ▶ answered {rid}" + (" (error)" if "error" in resp else ""))

    def _on_event(self, event) -> None:
        try:
            if event.path == "/":                      # initial snapshot
                for rid, req in (event.data or {}).items():
                    self._process(rid, req)
            else:                                      # one new child
                rid = event.path.strip("/").split("/")[0]
                if "/" not in event.path.strip("/"):   # whole-request puts only
                    self._process(rid, event.data)
        except Exception as e:                          # never kill the listener
            print(f"  ! listener error: {type(e).__name__}: {e}")

    # ── presence heartbeat (the /meme page's 'bridge online' dot) ────
    def _heartbeat(self) -> None:
        ref = self.db.reference(f"{BASE}/presence")
        while True:
            try:
                ref.set({"state": "online", "ts": int(time.time() * 1000)})
            except Exception:
                pass
            time.sleep(HEARTBEAT_S)

    def run(self) -> None:
        self.db.reference(f"{BASE}/branding").set(BRANDING)   # identity post-auth only
        threading.Thread(target=self._heartbeat, daemon=True).start()
        print(f"  ADA bridge — outbound to {DB_URL}/{BASE}, console {self.console}")
        self.db.reference(f"{BASE}/requests").listen(self._on_event)


def main() -> None:
    ap = argparse.ArgumentParser(description="ADA LAMINUS reverse bridge")
    ap.add_argument("--console", default="http://127.0.0.1:8700")
    ap.add_argument("--cred", default="secrets/laminus-bridge-sa.json")
    args = ap.parse_args()
    Bridge(args.console, args.cred).run()


if __name__ == "__main__":
    main()
