# Optional Google Colab Pro T4 Backend (`qwen3-vl:8b`)

You have **two** ways to run `qwen3-vl:8b` on your **Colab Pro T4 (16 GB VRAM)** runtime:

## Option A (Recommended): Zero-Tunnel Colab MCP Proxy (`mcp_openai_proxy.py`)
Talks directly to Google's official Colab MCP endpoint (`https://colaboratory.googleapis.com/mcp`) using your short-lived `gcloud` Application Default Credentials (ADC) OAuth2 token — **no ngrok, no Cloudflare tunnel, no public ports, no API keys stored on disk**.

1. Configure `.env` (gitignored):
   ```ini
   MODEL_BASE_URL=http://127.0.0.1:8787/v1
   MODEL_NAME=qwen3-vl:8b
   API_KEY=colab-mcp
   COLAB_QUOTA_PROJECT=<your-gcp-project-id>
   MODEL_TIMEOUT_SEC=120
   ```
   *(If you already ran `gcloud auth application-default set-quota-project <project-id>`, `COLAB_QUOTA_PROJECT` is auto-detected.)*
2. **Terminal 1** — Provision T4, pull `qwen3-vl:8b` on Colab-local `127.0.0.1:11434`, and start the loopback proxy:
   ```powershell
   .\.venv\Scripts\python.exe colab\mcp_openai_proxy.py --setup --serve
   ```
3. **Terminal 2** — Run `local-skydive` normally:
   ```powershell
   .\run.ps1 --task "Highlight the Edit menu" --guide --max-steps 3
   ```
4. **When done (stops Compute Unit burn immediately):**
   ```powershell
   .\.venv\Scripts\python.exe colab\mcp_openai_proxy.py --shutdown --yes
   ```
   *(Check anytime with `.\.venv\Scripts\python.exe colab\mcp_openai_proxy.py --list`.)*

> **Privacy note:** While the proxy runs, screenshots travel over HTTPS to your own private Colab Pro VM via your `gcloud` OAuth2 token. Keep testing on non-sensitive screens and shut the runtime down immediately when finished.

---

## Option B: Interactive Notebook (`qwen3_vl_8b_proxy.ipynb`)
For running/testing directly inside the Colab browser UI with a Bearer-token-authenticated FastAPI proxy bound strictly to `127.0.0.1:8000` (no built-in public tunnel):

1. Open [qwen3_vl_8b_proxy.ipynb](qwen3_vl_8b_proxy.ipynb) in Google Colab (**Runtime -> T4 GPU**).
2. *(Optional)* Add a Colab Secret named `LOCAL_SKYDIVE_TOKEN` (otherwise Cell 4 creates a random ephemeral token).
3. Run Cells 1–5 in order (Cell 5 self-tests `401` without token vs `200` with token).
4. **When done:** Run **Cell 6** (`runtime.unassign()`) and confirm **0 active runtimes** under **Runtime -> Manage sessions**.

## ToS Reminder
- Use Colab Pro **only** for short, interactive dev/test sessions (never 24/7 API hosting).
- Always run `--shutdown --yes` (Option A) or Cell 6 (Option B) so Compute Units aren't burned idly.
- For **100% offline unlimited $0 runs**, switch `.env` to local Ollama (`qwen3-vl:2b`) — fits a 4 GB GTX 1650 VRAM with Phase 2 UI Automation tags.
