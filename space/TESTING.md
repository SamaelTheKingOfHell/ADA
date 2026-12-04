# Hugging Face Space Setup & Testing Guide

Complete setup for launching, authenticating, deploying, and testing the ADA Gradio + ZeroGPU demo locally and on Hugging Face Spaces.

---

## 1. Prerequisites & Hugging Face Login

Install the Hugging Face CLI (`hf`) and Python test dependencies:

```bash
# Install the official hf CLI (or via uv: uv tool install "huggingface_hub>=0.30")
pip install -U "huggingface_hub>=0.30" gradio gradio_client spaces

# Verify CLI installation
hf --version

# Authenticate interactively (prints a browser URL + one-time code)
hf auth login

# Confirm login and check account capabilities (isPro / ZeroGPU quota)
hf auth whoami
```

> **Note on free accounts:** Hugging Face free personal accounts in good standing can host up to **2 ZeroGPU (`zero-a10g`) Spaces**. `cpu-basic` and dedicated GPUs require a paid plan or community grant. Always specify `--hardware zero-a10g` when creating the Space.

---

## 2. Create and Deploy the Space

### Option A — Automated one-command script (recommended)

```bash
# 1. Authenticate (`hf` CLI)
hf auth login
hf auth whoami

# 2. Create and deploy the public Gradio + ZeroGPU Space (defaults to XSamaelX/Ada)
# Use `uv run --with "huggingface_hub>=0.30"` if huggingface_hub is not in global Python:
uv run --python 3.12 --with "huggingface_hub>=0.30" python scripts/push_hf_space.py
```

What this configures automatically:
1. Creates the Space with `--space-sdk gradio` and `--hardware zero-a10g`.
2. Uploads `space/app.py` (`app.py`), `space/requirements.txt` (`requirements.txt`), `space/README.md` (`README.md`), `space/TESTING.md` (`TESTING.md`), `ada/`, `ada.json`, `LICENSE`, and `TECHNICAL_REPORT.md`.
3. Sets Space variable `GRADIO_SSR_MODE=false` (prevents SSR health-check timeouts on multi-GB cold downloads alongside `startup_duration_timeout: 1h`).

### Option B — Using `hf` CLI directly

```bash
hf repos create XSamaelX/Ada --type space --space-sdk gradio --flavor zero-a10g --env GRADIO_SSR_MODE=false --public --exist-ok

# From a clean staging directory containing space/* + ada/ + ada.json + LICENSE:
hf upload XSamaelX/Ada . --repo-type space --exclude "**/__pycache__/**"
```

### Optional — Use Your Own Fine-Tuned Weights (`ADA_HF_REPO`)

By default, the Space loads public upstream weights (`Qwen/Qwen3-4B` + `Qwen/Qwen2.5-Math-1.5B-Instruct`). To use fine-tuned PT-BR `m1-merged`, aligned `TM1`/`TM2` adapters, and `PM` checkpoints instead:

```bash
# 1. Push local weights to the Hub model repository
uv run --python 3.12 --with "huggingface_hub>=0.30" python scripts/push_hf.py --repo XSamaelX/Ada --visibility private

# 2. Wire the model repo into the Space (pass --pass-hf-token if the model repo is private)
uv run --python 3.12 --with "huggingface_hub>=0.30" python scripts/push_hf_space.py --space XSamaelX/Ada --model-repo XSamaelX/Ada --pass-hf-token
```

---

## 3. Monitor Build and Runtime Logs

```bash
# Check Space runtime stage and hardware state
hf spaces info XSamaelX/Ada --expand runtime

# Stream build logs (find the first error if build fails)
hf spaces logs XSamaelX/Ada --build --follow

# Stream runtime logs (verify model loading completes without CPU fallback warnings)
hf spaces logs XSamaelX/Ada --follow
```

---

## 4. End-to-End Testing Suite

### 4.1 Static & Local CPU Smoke Verification (No GPU Required)

Validates YAML frontmatter (`sdk_version`, `short_description <= 60`, allowed colors, `python_version`), `requirements.txt` constraints (no pinned `gradio`/`spaces`/`huggingface_hub`), ZeroGPU import order (`spaces` before `torch`/`transformers`), syntax compilation, and live local Gradio + `gradio_client` endpoints (`/teach`, `/search_memory`, `/overload_demo`, `/toggle_experience`, `/wipe_experience`):

```bash
# Fast static + UI smoke test (skips 11 GB model weights via ADA_SPACE_NO_MODELS=1)
python scripts/test_space.py --local-check --with-ui-smoke
```

Using `uv` cleanly in an isolated environment without modifying system Python:

```bash
uv run --python 3.12 --with "gradio==6.33.0" --with "fastapi<0.140" --with spaces --with gradio_client --with pyyaml --with numpy --with httpx python scripts/test_space.py --local-check --with-ui-smoke
```

### 4.2 Full Local GPU Execution (CUDA Host)

```bash
# Runs the real M1 + M2 models locally through Gradio
python space/app.py
```

### 4.3 Live Hugging Face Space Verification (`gradio_client`)

Once `hf spaces info XSamaelX/Ada --expand runtime` shows `RUNNING`, verify all endpoints against the hosted Space (including `@spaces.GPU` inference, manual teaching, System-2 deliberation + grounding critic, and overload simulation):

```bash
uv run --python 3.12 --with "gradio==6.33.0" --with "fastapi<0.140" --with spaces --with gradio_client --with pyyaml --with numpy --with httpx python scripts/test_space.py --space XSamaelX/Ada
```

If the Space is private, pass `HF_TOKEN` in the environment (`gradio_client.Client(..., token=os.environ.get("HF_TOKEN"))`).

---

## 5. Manual Browser Walkthrough Checklist

1. **Ask & Brain Trace (`@spaces.GPU`):**
   - Click the math example `"What is 47 plus 58?"` → confirm `math_explained` route selected, $M_2$ solved, and exact span `105` copied.
   - Click `"Reescreva esta frase de forma mais formal: e ai, tudo certo?"` → confirm `language` route selected with `M2 used: False`.
2. **Manual Teaching (`ICE` / Study-Then-Test):**
   - Load the **Invented Math Operators** preset (`A STAR B = (A * B) + A`) and click **Teach ADA**.
   - Return to **Ask & Trace** or **System-2 Deliberation** and ask `"Compute 4 STAR 3."` → verify ADA recalls the verbatim procedure and computes `16`.
   - Load the **Contradiction Drill** preset → verify both rival claims remain stored with reduced confidence and mutual `contradicts` links.
3. **System-2 Grounding Critic:**
   - Ask a factual question not in memory (e.g., `"What port does the custom gateway run on?"`) → verify empty recall triggers honest abstention rather than fabricated numbers.
4. **Context-Overload Simulator:**
   - Vary distractor load `0 → 50 → 200 → 600` → observe `BM25 top-4` prompt tokens staying bounded while full prompt stuffing overflows the `6,000`-token window.
