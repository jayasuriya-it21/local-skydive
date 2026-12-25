# local-skydive

A modular, safe, backend-swappable **Windows 11 desktop computer-use agent** built in 4 clean layers. The local Windows client is decoupled from the AI model via a single OpenAI-compatible `.env` contract (`MODEL_BASE_URL`, `MODEL_NAME`, `API_KEY`).

## Architecture

| Module | Role |
|---|---|
| `config.py` | Loads & validates `.env` settings, backend locality check, and secret masking |
| `capture.py` | Per-monitor DPI-aware `mss.MSS()` capture + exact pixel-center coordinate scaling (`CoordinateMapper`) |
| `ui_tree.py` | Windows UI Automation interactive control extractor + numbered Set-of-Mark (SoM) badges |
| `brain.py` | OpenAI-compatible VLM client enforcing strict Pydantic JSON actions (`click_id`, `click_xy`, `double_click`, `type_text`, `hotkey`, `scroll`, `wait`, `done`) |
| `safety.py` | Global double-`Esc` kill switch (debounced), 4-corner mouse failsafe, sensitive-window pause, risky-action/UI-label `[y/N]` gate |
| `overlay.py` | Frameless click-through PySide6 HUD running in an isolated subprocess (`WS_EX_LAYERED \| WS_EX_TRANSPARENT \| WS_EX_NOACTIVATE`, `WDA_EXCLUDEFROMCAPTURE`) |
| `skydive_bar.py` | Clean-room Skydive-style floating top command bar (collapsible icon, live text steering, `Local (2B)` / `Colab (8B)` / `.env` switcher, manual Colab start/stop, inline Approve/Deny, `WDA_EXCLUDEFROMCAPTURE`) |
| `launch-bar.ps1` | Launches `skydive_bar.py` via `pythonw.exe` (pass `--console` for debug output) |
| `voice.py` | Optional lazy-loaded CPU `int8` voice steering (`Silero VAD` + `faster-whisper` `tiny.en`) |
| `main.py` | `Observe -> Plan -> Act` loop with `--dry-run` (default), `--guide`, `--execute`, `--test-overlay`, and `--voice` |
| `run.ps1` | Convenience launcher invoking `.venv\Scripts\python.exe main.py` |
| `colab/` | Optional Colab Pro T4 notebook (`qwen3-vl:8b` behind Bearer-token FastAPI proxy on `127.0.0.1:8000`) |
| `sandbox/` | Hardened Windows Sandbox config (`local-skydive.wsb`) for isolated autonomous testing |

## Quick Start

### Floating Top Bar (Recommended — Skydive-Style)
```powershell
.\launch-bar.ps1
```
- Click the top-left icon to collapse/expand, drag to reposition, and pick **Guide** / **Auto** / **Dry**.
- Switch seamlessly between **Local (2B)** (Ollama `qwen3-vl:2b`), **Colab (8B)** (zero-tunnel MCP proxy), or **.env** without editing `.env`.
- When **Colab (8B)** is selected, click **Start Colab** only when needed and **Stop Colab** immediately afterward to stop Compute Unit burn.
- While running, press Enter in the top bar to **steer live**, or approve/deny risky actions inline.

### CLI Usage
```powershell
# 1. Copy template and add your API key (`.env` is gitignored)
Copy-Item .env.example .env

# 2. Check DPI, monitor geometry, and masked backend config (no API call)
.\run.ps1 --info

# 3. Visually verify click-through boxes on the active window (no API call)
Start-Sleep -Seconds 2; .\run.ps1 --test-overlay --seconds 6

# 4. Safe preview (default dry-run — zero mouse/keyboard input)
.\run.ps1 --task "Open the Edit menu" --max-steps 3

# 5. Skydive Guide-Only overlay (highlights & narrates without touching mouse/keyboard)
.\run.ps1 --task "Open the Edit menu" --guide --max-steps 5
```

## Switching Backends (`.env`)

Uncomment any single preset in `.env` — no code changes required:

| Backend | `MODEL_BASE_URL` | `MODEL_NAME` | Notes |
|---|---|---|---|
| **Gemini API** (default) | `https://generativelanguage.googleapis.com/v1beta/openai/` | `gemini-2.5-flash` | Fast & accurate for calibration; free tier may review inputs — stay on non-sensitive screens |
| **NVIDIA NIM** | `https://integrate.api.nvidia.com/v1` | *(active NIM VLM slug)* | Free prototyping RPM-capped tier |
| **Local Ollama** | `http://127.0.0.1:11434/v1` | `qwen3-vl:2b` | 100% offline/private ($0, zero ToS risk), fits 4 GB GTX 1650 VRAM with UI Automation tags (`API_KEY=ollama`) |
| **OpenRouter** | `https://openrouter.ai/api/v1` | `openrouter/free` | Multi-model fallback; capped daily free quota |
| **Colab Pro T4 (MCP)** | `http://127.0.0.1:8787/v1` | `qwen3-vl:8b` | Zero-tunnel official Colab MCP proxy (`colab/mcp_openai_proxy.py`); see [colab/README.md](colab/README.md) |

## CLI Reference

| Flag | Purpose |
|---|---|
| `--dry-run` | Default. Terminal + JSONL preview only (no input, no overlay) |
| `--guide` | Guide-Only overlay highlights + narration (no mouse/keyboard input) |
| `--execute` | Auto-Control mode: flashes target on overlay, then acts (enforces `[y/N]` gate on risky actions) |
| `--voice` | Enable optional live CPU voice steering (`"stop"` aborts immediately) |
| `--test-overlay` | Zero-API alignment test drawing live click-through boxes for `--seconds N` |
| `--show-ui-tree` | Print foreground UI controls with both `phys` and `scaled` coordinates and exit |
| `--no-ui-tree` | Disable UI Automation tags (raw `click_xy` fallback) |
| `--no-overlay` | Disable overlay HUD during `--execute` |
| `--save-screenshots` | Save step JPEGs into gitignored `logs/` for calibration |
| `--max-steps N` | Override `MAX_STEPS` from `.env` |
| `--info` | Print DPI, monitor bounds, and masked backend config |

## Safety Rules

- **Dry-run by default** (`--execute` is explicit opt-in).
- **Double-press `Esc`**, **move cursor to any screen corner**, or **move the mouse >80 px during `--execute`** (`MOUSE_TAKEOVER_PX`) to restore manual control immediately.
- **Fail-closed `[y/N]` gate** before terminal commands, file deletion, risky button labels (`Send`, `Delete`, `Pay`, `Submit`), send shortcuts (`Ctrl+Enter`, `Alt+S`), and sensitive windows (password managers, login/2FA, checkout/banking, UAC, `Administrator:`).
- **Screenshot privacy:** `WDA_EXCLUDEFROMCAPTURE` hides the overlay from captures; remote backends prompt before capturing sensitive-looking windows; `SAVE_SCREENSHOTS=false` by default.
- Never commit `.env` or `logs/`.

## Optional Voice Steering (`--voice`)

Only install if you want live mic steering (keeps `.venv` and GPU VRAM untouched otherwise):

```powershell
uv pip install --python .venv\Scripts\python.exe -r requirements-voice.txt
.\run.ps1 --task "Browse the settings panel" --guide --voice
```

Say `"stop"`, `"abort"`, or `"cancel"` to interrupt immediately, or speak adjustments like `"click the second tab instead"`.

## Running Tests & Sandbox

```powershell
# Automated regression tests (Phases 1–4, zero live input)
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

For isolated autonomous `--execute` tests in Windows 11 Pro Sandbox, see [sandbox/README.md](sandbox/README.md).
