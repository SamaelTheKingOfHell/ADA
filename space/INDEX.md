# Folder Index: space

Hugging Face Spaces deployment and interactive demo package (`Gradio` + `ZeroGPU`).

| File | Description |
|---|---|
| `app.py` | Gradio + `@spaces.GPU` ZeroGPU entrypoint exposing Ask & Trace, Manual Teaching (`ICE`), System-2 Deliberation & Grounding Critic, and Context-Overload Simulator tabs. |
| `README.md` | Hugging Face Space YAML frontmatter (`sdk: gradio`, `sdk_version: 6.33.0`, `python_version: "3.12"`, `startup_duration_timeout: 1h`) and Space overview. |
| `requirements.txt` | Space runtime dependencies (`transformers`, `accelerate`, `sentencepiece`, `tokenizers`, `safetensors`, `numpy`, `httpx`, `fastembed`; `gradio`/`spaces`/`huggingface_hub`/`torch` left platform-managed). |
| `TESTING.md` | Complete local and live Hugging Face Space setup, authentication, deployment, log monitoring, and automated verification guide. |
| `INDEX.md` | Folder index for `space/`. |
