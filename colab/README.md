# Optional Google Colab Pro T4 Backend (`qwen3-vl:8b` + Bearer-Token FastAPI Proxy)

This folder provides an **optional, on-demand** backend for running `qwen3-vl:8b` on a **Colab Pro T4 (16 GB VRAM)** runtime behind a Bearer-token-authenticated FastAPI proxy—so you can swap it into `local-skydive\.env` without exposing raw Ollama port `11434`.

## Important ToS & Compute-Unit Warnings
- **Short interactive sessions only:** Google Colab's Terms of Service disallow 24/7 web service hosting, public APIs, and unattended remote proxies—even on Colab Pro. Only start this runtime while actively running interactive `local-skydive` tests, and **shut it down immediately when finished**.
- **Never expose raw Ollama (`11434`):** Always route through the FastAPI proxy with a strong random Bearer token (verified via constant-time `hmac.compare_digest`). Only `/health`, `/v1/models`, and `/v1/chat/completions` are exposed.
- **Zero idle burn:** Colab Pro charges Compute Units while the GPU runtime stays connected. Always run the final **Shutdown & Unassign Runtime** cell AND verify **0 active runtimes** in Colab (`Runtime -> Disconnect and delete runtime`).

## Quick Start
1. Open [qwen3_vl_8b_proxy.ipynb](qwen3_vl_8b_proxy.ipynb) in Google Colab.
2. Select **Runtime -> Change runtime type -> T4 GPU** (L4 also works if available).
3. *(Optional, recommended)* Add a Colab Secret named `LOCAL_SKYDIVE_TOKEN` (any strong 32+ char token). If omitted, Cell 4 generates a fresh random token per session.
4. Run Cells 1 through 5 in order:
   - Cell 1 verifies GPU VRAM (`nvidia-smi`).
   - Cell 2 installs Ollama + FastAPI + `uvicorn` + `httpx`.
   - Cell 3 starts Ollama bound strictly to `127.0.0.1:11434` and pulls `qwen3-vl:8b` (~6.2 GB).
   - Cell 4 starts the Bearer-token FastAPI proxy on `127.0.0.1:8000`.
   - Cell 5 prints a local health check and documents how to attach your short-lived tunnel URL if desired.
5. Update `d:\Documents\Projects\MySystem\local-skydive\.env`:
   ```ini
   MODEL_BASE_URL=https://YOUR-SESSION-URL/v1
   MODEL_NAME=qwen3-vl:8b
   API_KEY=<the-exact-bearer-token-printed-by-cell-4>
   ```
6. Run `local-skydive` in `--dry-run` first!
7. **When done:** Run Cell 6 (`runtime.unassign()`), then double-check **Runtime -> Manage sessions** in Colab shows no lingering GPU sessions.

## Reverting to Local or Cloud Free Tier
Just comment out the Colab block in `.env` and uncomment **Gemini**, **NVIDIA NIM**, or **Local Ollama (`qwen3-vl:2b`)**. No code changes needed.
