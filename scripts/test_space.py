"""ADA — end-to-end Hugging Face Space validation and smoke-test harness.

Follows the Hugging Face Spaces verification ladder:
  1. Static checks (`--local-check`): README frontmatter, requirements.txt
     platform constraints, syntax, and ZeroGPU import-order / device guards.
  2. Local Gradio + gradio_client smoke (`--local-check --with-ui-smoke`):
     boots `space/app.py` with `ADA_SPACE_NO_MODELS=1` (no 11 GB weight pull)
     and exercises every exposed Gradio endpoint over HTTP.
  3. Live Space verification (`--space <ns>/<name>`): inspects runtime stage,
     prints `view_api()`, tests CPU teaching/overload tabs, and runs live
     `@spaces.GPU` inference + System-2 deliberation.

Examples:
    python scripts/test_space.py --local-check --with-ui-smoke
    python scripts/test_space.py --space XSamaelX/Ada
"""

from __future__ import annotations

import argparse
import ast
import os
import py_compile
import re
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parent.parent
SPACE_DIR = ROOT / "space"

ALLOWED_COLORS = {"red", "yellow", "green", "blue", "indigo", "purple", "pink", "gray"}
ALLOWED_PYTHON = {"3.10", "3.10.13", "3.12", "3.12.12"}
ALLOWED_TORCH = {"2.8.0", "2.9.1", "2.10.0", "2.11.0"}
FORBIDDEN_REQS = {"gradio", "spaces", "huggingface_hub", "huggingface-hub"}


def _parse_frontmatter(readme_path: Path) -> dict[str, str]:
    text = readme_path.read_text(encoding="utf-8")
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n", text, re.DOTALL)
    if not m:
        raise AssertionError(f"{readme_path} missing YAML frontmatter")
    raw = m.group(1)
    try:
        import yaml
        data = yaml.safe_load(raw)
        if not isinstance(data, dict):
            raise AssertionError("YAML frontmatter did not parse to a mapping")
        return {str(k): str(v) for k, v in data.items()}
    except ImportError:
        out: dict[str, str] = {}
        for ln in raw.splitlines():
            ln = ln.strip()
            if not ln or ln.startswith("#") or ":" not in ln:
                continue
            k, v = ln.split(":", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
        return out


def validate_static() -> None:
    readme = SPACE_DIR / "README.md"
    reqs = SPACE_DIR / "requirements.txt"
    app = SPACE_DIR / "app.py"

    for p in (readme, reqs, app):
        if not p.exists():
            raise AssertionError(f"Missing required Space file: {p}")

    fm = _parse_frontmatter(readme)
    for key in ("title", "emoji", "colorFrom", "colorTo", "sdk", "sdk_version",
                "app_file", "short_description", "python_version"):
        if not fm.get(key):
            raise AssertionError(f"space/README.md missing frontmatter key '{key}'")
    if "hardware" in fm:
        raise AssertionError("space/README.md must not set 'hardware:' (silently ignored on Hub)")
    if fm["sdk"] != "gradio":
        raise AssertionError(f"Expected sdk=gradio, got {fm['sdk']!r}")
    if fm["app_file"] != "app.py":
        raise AssertionError(f"Expected app_file=app.py, got {fm['app_file']!r}")
    if fm["colorFrom"] not in ALLOWED_COLORS or fm["colorTo"] not in ALLOWED_COLORS:
        raise AssertionError("Invalid colorFrom/colorTo in space/README.md")
    if len(fm["short_description"]) > 60:
        raise AssertionError(
            f"short_description exceeds 60 chars ({len(fm['short_description'])})"
        )
    if fm["python_version"] not in ALLOWED_PYTHON:
        raise AssertionError(
            f"python_version {fm['python_version']!r} not in ZeroGPU supported {sorted(ALLOWED_PYTHON)}"
        )

    for ln in reqs.read_text(encoding="utf-8").splitlines():
        line = ln.split("#", 1)[0].strip()
        if not line:
            continue
        pkg = re.split(r"[=<>!~\[\s]", line, maxsplit=1)[0].lower()
        if pkg in FORBIDDEN_REQS:
            raise AssertionError(
                f"space/requirements.txt must not list platform-managed package {pkg!r}"
            )
        if pkg == "torch" and "==" in line:
            ver = line.split("==", 1)[1].strip()
            if ver not in ALLOWED_TORCH:
                raise AssertionError(
                    f"torch=={ver} is outside ZeroGPU supported versions {sorted(ALLOWED_TORCH)}"
                )

    py_compile.compile(str(app), doraise=True)
    src = app.read_text(encoding="utf-8")
    tree = ast.parse(src)
    spaces_line = None
    cuda_touch_lines: list[tuple[str, int]] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "spaces" and spaces_line is None:
                    spaces_line = node.lineno
                if alias.name.split(".")[0] in ("torch", "transformers", "accelerate"):
                    cuda_touch_lines.append((alias.name, node.lineno))
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".")[0]
            if top == "spaces" and spaces_line is None:
                spaces_line = node.lineno
            if top in ("torch", "transformers", "accelerate"):
                cuda_touch_lines.append((node.module, node.lineno))

    if spaces_line is None:
        raise AssertionError("space/app.py must import 'spaces' at module top level")
    for mod, ln in cuda_touch_lines:
        if ln < spaces_line:
            raise AssertionError(
                f"space/app.py imports {mod} (line {ln}) before spaces (line {spaces_line})"
            )
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == "device_map":
                    val = ast.literal_eval(kw.value) if isinstance(kw.value, (ast.Constant, ast.Dict)) else None
                    if val == "auto" or (isinstance(val, dict) and 0 in val.values()):
                        raise AssertionError(
                            f"space/app.py line {node.lineno}: ZeroGPU-unsafe device_map={val!r}"
                        )
            if isinstance(node.func, ast.Attribute) and node.func.attr == "to" and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and arg0.value == 0 and isinstance(arg0.value, int):
                    raise AssertionError(f"space/app.py line {node.lineno}: ZeroGPU-unsafe .to(0)")

    print("[OK] Static Space checks passed (frontmatter, requirements, ZeroGPU import order)")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _df_rows(val: Any) -> list[Any]:
    if isinstance(val, dict):
        return list(val.get("data") or [])
    return list(val or [])


def _exercise_client(client, run_gpu: bool) -> None:
    print("  API endpoints:")
    client.view_api()

    # 1) Teach a custom formula + verify recall
    status_msg, beliefs_table, _episodes = client.predict(
        "The STAR operator is defined as: A STAR B = (A * B) + A.",
        "procedure",
        "math",
        api_name="/teach_memory",
    )
    assert "Stored" in status_msg or "verified" in status_msg.lower(), f"unexpected teach status: {status_msg}"
    assert any("STAR" in str(row) for row in _df_rows(beliefs_table)), (
        f"taught STAR formula missing from beliefs table: {beliefs_table}"
    )
    print("  [OK] /teach_memory stored verbatim procedure")

    # 2) Search memory
    search_beliefs, _ = client.predict("STAR", api_name="/search_memory")
    assert any("STAR" in str(row) for row in _df_rows(search_beliefs)), (
        f"search failed to return STAR belief: {search_beliefs}"
    )
    print("  [OK] /search_memory returned taught belief")

    # 3) Preset contradiction / study load
    preset_status, preset_beliefs, _ = client.predict(
        "Invented Math Operators (STAR / RING)",
        api_name="/load_preset",
    )
    assert any("RING" in str(row) for row in _df_rows(preset_beliefs)), f"preset missing RING: {preset_status}"
    print("  [OK] /load_preset loaded Study-Then-Test rules")

    # 4) Overload simulator
    summary, rows = client.predict(
        "What is the capital of the modular realm?",
        "The capital of the modular realm is Aurora.\nThe STAR operator is defined as A STAR B = (A * B) + A.",
        200,
        4,
        6000,
        api_name="/overload_demo",
    )
    assert "BM25" in summary and len(_df_rows(rows)) >= 2, f"unexpected overload output: {summary}"
    print("  [OK] /overload_demo measured selective retrieval vs prompt stuffing")

    # 5) Toggle / wipe experience
    exp_msg = client.predict(False, api_name="/toggle_experience")
    assert "disabled" in exp_msg.lower(), f"unexpected toggle output: {exp_msg}"
    wipe_msg, _, _ = client.predict(api_name="/wipe_experience")
    assert "archived" in wipe_msg.lower() or "experience" in wipe_msg.lower(), f"unexpected wipe output: {wipe_msg}"
    print("  [OK] /toggle_experience + /wipe_experience")

    # 6) GPU tabs (honest disabled check locally; real math + grounding check on live Space)
    ans, route_md, _recall_md, logic_md = client.predict("What is 47 plus 58?", 192, api_name="/ask")
    delib_ans, trace_md, critic_md = client.predict(
        "What port does the unknown secret server run on?",
        api_name="/deliberate",
    )
    if run_gpu:
        assert "105" in ans or "105" in logic_md, f"expected 105 in math response, got: {ans!r}"
        assert "math" in route_md.lower(), f"expected math route, got: {route_md!r}"
        print("  [OK] /ask executed live @spaces.GPU routing + copy-assembly")
        assert delib_ans and trace_md and critic_md
        print("  [OK] /deliberate executed System-2 loop + grounding critic")
    else:
        assert "ADA_SPACE_NO_MODELS=1" in ans, f"expected honest no-model guard, got: {ans!r}"
        assert "ADA_SPACE_NO_MODELS=1" in delib_ans, f"expected honest deliberate guard, got: {delib_ans!r}"
        print("  [OK] /ask and /deliberate respect ADA_SPACE_NO_MODELS=1 honestly")


def _read_log(log_file) -> str:
    log_file.flush()
    log_file.seek(0)
    return log_file.read().decode("utf-8", errors="replace")


def _stop_process_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        proc.terminate()
    try:
        proc.wait(timeout=5)
    except Exception:
        proc.kill()


def run_local_ui_smoke(timeout_s: int) -> None:
    from gradio_client import Client
    import httpx

    port = _free_port()
    url = f"http://127.0.0.1:{port}"
    env = {
        **os.environ,
        "ADA_SPACE_NO_MODELS": "1",
        "GRADIO_SERVER_NAME": "127.0.0.1",
        "GRADIO_SERVER_PORT": str(port),
        "PYTHONUNBUFFERED": "1",
    }
    with tempfile.TemporaryFile(mode="w+b") as log_file:
        proc = subprocess.Popen(
            [sys.executable, str(SPACE_DIR / "app.py")],
            cwd=str(SPACE_DIR),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.time() + timeout_s
            ready = False
            while time.time() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"Local Space exited early ({proc.returncode}):\n{_read_log(log_file)}"
                    )
                try:
                    r = httpx.get(url, timeout=2.0)
                    if r.status_code == 200:
                        ready = True
                        break
                except Exception:
                    time.sleep(0.5)
            if not ready:
                _stop_process_tree(proc)
                raise RuntimeError(
                    f"Local Space did not listen on {url} within {timeout_s}s:\n{_read_log(log_file)}"
                )

            print(f"[OK] Local Space listening at {url}", flush=True)
            client = Client(url, httpx_kwargs={"timeout": 60})
            _exercise_client(client, run_gpu=False)
            print("[OK] Local Gradio UI smoke test passed", flush=True)
        finally:
            _stop_process_tree(proc)


def run_live_space(space_id: str, skip_gpu: bool) -> None:
    from gradio_client import Client
    from huggingface_hub import HfApi

    api = HfApi()
    info = api.space_info(space_id, expand=["runtime"])
    runtime = getattr(info, "runtime", None)
    stage = getattr(runtime, "stage", "UNKNOWN")
    hardware = getattr(runtime, "hardware", None)
    print(f"Space {space_id}: stage={stage} hardware={hardware}")
    if stage != "RUNNING":
        raw = getattr(runtime, "raw", None) or {}
        err_msg = str(raw.get("errorMessage") or "").strip()
        tail = "\n".join(err_msg.splitlines()[-25:]) if err_msg else ""
        details = f"\nContainer error tail:\n{tail}" if tail else ""
        raise SystemExit(
            f"Space {space_id} is not RUNNING (stage={stage}). "
            f"Check logs: hf spaces logs {space_id} --follow{details}"
        )

    tok = os.environ.get("HF_TOKEN")
    try:
        client = Client(space_id, token=tok, httpx_kwargs={"timeout": 300})
    except Exception as exc:
        rt_now = api.get_space_runtime(space_id)
        err_msg = str((getattr(rt_now, "raw", None) or {}).get("errorMessage") or "").strip()
        tail = "\n".join(err_msg.splitlines()[-25:]) if err_msg else ""
        raise SystemExit(
            f"Failed connecting Gradio Client to {space_id} (stage now={rt_now.stage}): {exc}"
            + (f"\nContainer error tail:\n{tail}" if tail else "")
        ) from exc
    _exercise_client(client, run_gpu=not skip_gpu)
    print(f"[OK] Live Space verification passed for {space_id}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate and smoke-test ADA Hugging Face Space")
    ap.add_argument("--local-check", action="store_true",
                    help="Run static Space checks locally")
    ap.add_argument("--with-ui-smoke", action="store_true",
                    help="Launch space/app.py locally with ADA_SPACE_NO_MODELS=1 and test Gradio API")
    ap.add_argument("--timeout", type=int, default=90,
                    help="Local UI startup timeout in seconds")
    ap.add_argument("--space", default=None,
                    help="Live Hugging Face Space id to test (e.g. XSamaelX/Ada)")
    ap.add_argument("--skip-gpu", action="store_true",
                    help="Skip @spaces.GPU endpoint calls when testing live Space")
    args = ap.parse_args()

    if not args.local_check and not args.space:
        args.local_check = True

    if args.local_check:
        validate_static()
        if args.with_ui_smoke:
            run_local_ui_smoke(args.timeout)

    if args.space:
        run_live_space(args.space, args.skip_gpu)


if __name__ == "__main__":
    main()
