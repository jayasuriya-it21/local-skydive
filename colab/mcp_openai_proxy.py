"""Local OpenAI-compatible proxy that routes `local-skydive` straight to Google Colab Pro via MCP.

Why this exists:
- NO ngrok, NO Cloudflare tunnel, NO public ports, NO API keys committed to disk.
- Talks directly to `https://colaboratory.googleapis.com/mcp` using your short-lived
  `gcloud` Application Default Credentials (ADC) OAuth2 token.
- Keeps Ollama (`qwen3-vl:8b`) bound strictly to `127.0.0.1:11434` inside the Colab T4 VM,
  and exposes a loopback-only `http://127.0.0.1:8787/v1` endpoint to `local-skydive\.env`.

Quick start:
  1. Ensure `.env` has:
       MODEL_BASE_URL=http://127.0.0.1:8787/v1
       MODEL_NAME=qwen3-vl:8b
       API_KEY=colab-mcp
  2. Start/provision the T4 runtime + serve local proxy:
       .\.venv\Scripts\python.exe colab\mcp_openai_proxy.py --setup --serve
  3. Run local-skydive in another terminal:
       .\run.ps1 --task "Highlight the Edit menu" --guide --max-steps 3
  4. ALWAYS shut down the Colab runtime when finished to stop Compute Unit burn:
       .\.venv\Scripts\python.exe colab\mcp_openai_proxy.py --shutdown --yes
"""

from __future__ import annotations

import argparse
import base64
import http.client
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"
DEFAULT_MCP_URL = "https://colaboratory.googleapis.com/mcp"
DEFAULT_GCLOUD_PATHS = (
    r"C:\Program Files (x86)\Google\Cloud SDK\google-cloud-sdk\bin\gcloud.cmd",
    r"C:\Program Files\Google\Cloud SDK\google-cloud-sdk\bin\gcloud.cmd",
)
TOKEN_TTL_SECONDS = 2700  # 45 min (OAuth2 tokens expire at 60 min)
MAX_BODY_BYTES = 8 * 1024 * 1024
OK_MARKER = "<<<SKY_OK>>>"
ERR_MARKER = "<<<SKY_ERR:"


def _load_dotenv_simple(env_path: Path) -> None:
    """Minimal stdlib `.env` loader (does not override already-set env vars)."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _find_gcloud_cmd() -> str:
    override = os.environ.get("GCLOUD_CMD", "").strip()
    if override:
        return override
    for candidate in ("gcloud.cmd", "gcloud"):
        found = shutil.which(candidate)
        if found:
            return found
    for path in DEFAULT_GCLOUD_PATHS:
        if Path(path).exists():
            return path
    raise RuntimeError(
        "Could not find `gcloud`. Install Google Cloud SDK or set GCLOUD_CMD in `.env`."
    )


def _discover_quota_project() -> str:
    """Resolve `x-goog-user-project` from env or local gcloud ADC (never hardcoded)."""
    env_proj = os.environ.get("COLAB_QUOTA_PROJECT", "").strip()
    if env_proj:
        return env_proj

    adc_candidates = []
    if os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
        adc_candidates.append(Path(os.environ["GOOGLE_APPLICATION_CREDENTIALS"]))
    if os.environ.get("APPDATA"):
        adc_candidates.append(
            Path(os.environ["APPDATA"]) / "gcloud" / "application_default_credentials.json"
        )
    adc_candidates.append(Path.home() / ".config" / "gcloud" / "application_default_credentials.json")

    for adc_path in adc_candidates:
        if adc_path.exists():
            try:
                data = json.loads(adc_path.read_text(encoding="utf-8"))
                proj = str(data.get("quota_project_id", "")).strip()
                if proj:
                    return proj
            except Exception:
                continue

    raise RuntimeError(
        "Could not determine COLAB_QUOTA_PROJECT. Set COLAB_QUOTA_PROJECT=<your-gcp-project-id> "
        "in `.env` or run `gcloud auth application-default set-quota-project <project-id>`."
    )


def extract_tool_payload(rpc_response: dict[str, Any]) -> dict[str, Any]:
    """Unwrap an MCP `tools/call` JSON-RPC response into a Python dict."""
    if "error" in rpc_response:
        err = rpc_response["error"]
        raise RuntimeError(f"Colab MCP RPC error: {err}")

    result = rpc_response.get("result") or {}
    if result.get("isError"):
        parts = [
            str(item.get("text", ""))
            for item in (result.get("content") or [])
            if isinstance(item, dict)
        ]
        raise RuntimeError("Colab MCP tool error: " + (" ".join(parts).strip() or str(result)))

    structured = result.get("structuredContent")
    if isinstance(structured, dict):
        return structured

    content = result.get("content") or []
    for item in content:
        if isinstance(item, dict) and item.get("type") == "text":
            text = str(item.get("text", "")).strip()
            if not text:
                return {}
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                return {"text": text}
    return {}


class ColabMCPClient:
    """Thin stdlib client for `https://colaboratory.googleapis.com/mcp` using gcloud ADC."""

    def __init__(self, *, mcp_url: str = DEFAULT_MCP_URL) -> None:
        self.mcp_url = mcp_url
        self.gcloud_cmd = _find_gcloud_cmd()
        self.quota_project = _discover_quota_project()
        self._lock = threading.Lock()
        self._token: str | None = None
        self._token_at = 0.0
        self._session_id: str | None = None
        self._initialized = False
        self._req_id = 0

    def _get_token(self, *, force_refresh: bool = False) -> str:
        if (
            not force_refresh
            and self._token
            and (time.time() - self._token_at) < TOKEN_TTL_SECONDS
        ):
            return self._token
        out = subprocess.check_output(
            [self.gcloud_cmd, "auth", "application-default", "print-access-token"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if not out:
            raise RuntimeError(
                "Failed to fetch OAuth2 token from `gcloud auth application-default print-access-token`."
            )
        self._token = out
        self._token_at = time.time()
        return out

    def _next_id(self) -> int:
        self._req_id += 1
        return self._req_id

    def _post_rpc(
        self,
        payload: dict[str, Any],
        *,
        timeout: float = 180.0,
        retry_auth: bool = True,
        retries_left: int = 2,
    ) -> dict[str, Any]:
        token = self._get_token(force_refresh=not retry_auth)
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "x-goog-user-project": self.quota_project,
        }
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id

        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(self.mcp_url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                sid = resp.headers.get("Mcp-Session-Id")
                if sid:
                    self._session_id = sid
                raw = resp.read().decode("utf-8", errors="replace").strip()
                ctype = resp.headers.get("Content-Type", "")
        except urllib.error.HTTPError as exc:
            if exc.code == 401 and retry_auth:
                return self._post_rpc(
                    payload,
                    timeout=timeout,
                    retry_auth=False,
                    retries_left=retries_left,
                )
            detail = exc.read().decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Colab MCP HTTP {exc.code}: {detail[:400]}") from exc
        except (http.client.IncompleteRead, http.client.RemoteDisconnected, urllib.error.URLError) as exc:
            if retries_left > 0 and self._is_idempotent_rpc(payload):
                time.sleep(1.5)
                return self._post_rpc(
                    payload,
                    timeout=timeout,
                    retry_auth=retry_auth,
                    retries_left=retries_left - 1,
                )
            raise RuntimeError(f"Colab MCP connection interrupted: {exc}") from exc

        if not raw:
            return {}
        if "text/event-stream" in ctype:
            last_obj: dict[str, Any] = {}
            for line in raw.splitlines():
                if line.startswith("data:"):
                    chunk = line[5:].strip()
                    if chunk:
                        parsed = json.loads(chunk)
                        if isinstance(parsed, dict):
                            last_obj = parsed
            return last_obj
        return json.loads(raw)

    @staticmethod
    def _is_idempotent_rpc(payload: dict[str, Any]) -> bool:
        """Return True for RPC calls safe to retry (including fixed-executionId execute_code)."""
        if payload.get("method") != "tools/call":
            return False
        params = payload.get("params") or {}
        tool = params.get("name")
        if tool in {"list_runtimes", "get_subscription", "list_runtime_specs"}:
            return True
        if tool == "execute_code":
            args = params.get("arguments") or {}
            # Colab MCP reattaches instead of re-running when both session & executionId match.
            return bool(args.get("session") and args.get("executionId"))
        return False

    def ensure_initialized(self) -> None:
        if self._initialized:
            return
        self._post_rpc(
            {
                "jsonrpc": "2.0",
                "id": self._next_id(),
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "local-skydive-colab-proxy", "version": "1.0.0"},
                },
            },
            timeout=30.0,
        )
        self._post_rpc(
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            timeout=15.0,
        )
        self._initialized = True

    def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        timeout: float = 300.0,
    ) -> dict[str, Any]:
        with self._lock:
            self.ensure_initialized()
            resp = self._post_rpc(
                {
                    "jsonrpc": "2.0",
                    "id": self._next_id(),
                    "method": "tools/call",
                    "params": {"name": tool_name, "arguments": arguments or {}},
                },
                timeout=timeout,
            )
        return extract_tool_payload(resp)

    def list_runtimes(self) -> list[dict[str, Any]]:
        data = self.call_tool("list_runtimes", {}, timeout=30.0)
        runtimes = data.get("runtimes")
        return runtimes if isinstance(runtimes, list) else []

    def get_subscription(self) -> str:
        data = self.call_tool("get_subscription", {}, timeout=30.0)
        return str(data.get("tier", "UNKNOWN"))

    def create_runtime(
        self,
        *,
        accelerator: str = "T4",
        shape: str = "SHAPE_STANDARD",
    ) -> dict[str, Any]:
        return self.call_tool(
            "create_runtime",
            {
                "requestId": str(uuid.uuid4()),
                "runtime": {
                    "runtimeSpec": {
                        "variant": "VARIANT_GPU",
                        "accelerator": accelerator.upper(),
                        "shape": shape,
                    }
                },
            },
            timeout=300.0,
        )

    def delete_runtime(self, runtime_name: str) -> dict[str, Any]:
        return self.call_tool(
            "delete_runtime",
            {"name": runtime_name, "allowMissing": True},
            timeout=60.0,
        )

    def execute_code(
        self,
        code: str,
        *,
        runtime: str | None = None,
        session: str | None = None,
        timeout: float = 300.0,
    ) -> dict[str, Any]:
        if bool(runtime) == bool(session):
            raise ValueError("Specify exactly one of `runtime` or `session`.")
        args: dict[str, Any] = {"code": code}
        if session:
            args["session"] = session
            args["executionId"] = str(uuid.uuid4())
        else:
            args["runtime"] = runtime
        return self.call_tool("execute_code", args, timeout=timeout)


def build_setup_install_ollama_code() -> str:
    """Step 1/4: Print GPU info and install Ollama only if not already present."""
    return """
import subprocess

def sh(cmd):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)

sh("nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv")
if subprocess.run("command -v ollama", shell=True, stdout=subprocess.DEVNULL).returncode != 0:
    sh("apt-get -qq update && apt-get -qq install -y zstd pciutils >/dev/null")
    sh("curl -fsSL https://ollama.com/install.sh | sh")
else:
    print("Ollama already installed.")
print("STEP1_OK")
"""


def build_setup_start_ollama_code() -> str:
    """Step 2/4: Start Ollama bound strictly to 127.0.0.1:11434 if not already listening."""
    return """
import os, subprocess, time, urllib.request

def ollama_up():
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=2):
            return True
    except Exception:
        return False

if not ollama_up():
    env = os.environ.copy()
    env["OLLAMA_HOST"] = "127.0.0.1:11434"
    env["OLLAMA_NUM_PARALLEL"] = "1"
    env["OLLAMA_MAX_LOADED_MODELS"] = "1"
    env["OLLAMA_KEEP_ALIVE"] = "30m"
    log = open("/tmp/ollama_skydive.log", "a")
    subprocess.Popen(["ollama", "serve"], env=env, stdout=log, stderr=log, start_new_session=True)
    for _ in range(30):
        if ollama_up():
            break
        time.sleep(1)
    else:
        raise RuntimeError("Ollama failed to start; check /tmp/ollama_skydive.log")
else:
    print("Ollama already running on 127.0.0.1:11434.")
print("STEP2_OK")
"""


def build_setup_pull_model_code(model_name: str) -> str:
    """Step 3/4: Pull `model_name` only if not already cached in Ollama."""
    return f"""
import json, subprocess, urllib.request

model_name = {model_name!r}
present = False
try:
    with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=5) as resp:
        tags = json.loads(resp.read().decode("utf-8"))
        names = [m.get("name", "") for m in tags.get("models", [])]
        present = any(n == model_name or (":" not in model_name and n.startswith(model_name + ":")) for n in names)
except Exception:
    present = False

if not present:
    print(f"+ ollama pull {{model_name}}", flush=True)
    subprocess.run(["ollama", "pull", model_name], check=True)
else:
    print(f"Model already pulled: {{model_name}}")

subprocess.run(["ollama", "list"], check=True)
print("STEP3_OK")
"""


def build_setup_warmup_code(model_name: str) -> str:
    """Step 4/4: Send a 1-token warmup request so weights stay hot in GPU VRAM."""
    return f"""
import json, urllib.request

model_name = {model_name!r}
warm_req = urllib.request.Request(
    "http://127.0.0.1:11434/v1/chat/completions",
    data=json.dumps({{
        "model": model_name,
        "messages": [{{"role": "user", "content": "ok"}}],
        "max_tokens": 1,
    }}).encode("utf-8"),
    headers={{"Content-Type": "application/json"}},
    method="POST",
)
try:
    with urllib.request.urlopen(warm_req, timeout=180):
        print("Warmup OK: model hot in GPU VRAM.")
except Exception as exc:
    print("Warmup skipped:", exc)
print("COLAB_READY:", model_name)
"""


def build_remote_setup_code(model_name: str) -> str:
    """Compatibility wrapper joining all 4 setup steps into one script."""
    return "\n".join(
        [
            build_setup_install_ollama_code(),
            build_setup_start_ollama_code(),
            build_setup_pull_model_code(model_name),
            build_setup_warmup_code(model_name),
        ]
    )


def build_remote_forward_code(
    method: str,
    path: str,
    body_bytes: bytes | None = None,
    timeout_sec: float = 120.0,
) -> str:
    """Build safe base64-wrapped Python forwarding one request to Colab-local Ollama."""
    encoded = base64.b64encode(body_bytes or b"").decode("ascii")
    return f"""
import base64, urllib.error, urllib.request
url = "http://127.0.0.1:11434" + {path!r}
data = base64.b64decode({encoded!r}) if {body_bytes is not None!r} else None
headers = {{"Content-Type": "application/json"}} if data is not None else {{}}
req = urllib.request.Request(url, data=data, headers=headers, method={method!r})
try:
    with urllib.request.urlopen(req, timeout={timeout_sec!r}) as resp:
        out = resp.read().decode("utf-8", errors="replace")
        print({OK_MARKER!r} + out)
except urllib.error.HTTPError as e:
    err = e.read().decode("utf-8", errors="replace")
    print({ERR_MARKER!r} + str(e.code) + ">>>" + err)
except Exception as exc:
    print({ERR_MARKER!r} + "502>>>" + repr(exc))
"""


def parse_remote_marker(stdout: str) -> tuple[int, str]:
    """Extract `(http_status, body)` from marked `execute_code` stdout."""
    if OK_MARKER in stdout:
        _, _, payload = stdout.partition(OK_MARKER)
        return 200, payload.strip()
    if ERR_MARKER in stdout:
        _, _, rest = stdout.partition(ERR_MARKER)
        code_str, sep, body = rest.partition(">>>")
        if sep:
            try:
                return int(code_str.strip()), body.strip()
            except ValueError:
                pass
        return 502, rest.strip()
    return 502, json.dumps({"error": f"Unexpected Colab output: {stdout[:400]}"})


def _pick_or_create_runtime(
    client: ColabMCPClient,
    *,
    preferred_name: str,
    accelerator: str,
    allow_create: bool,
) -> dict[str, Any]:
    runtimes = client.list_runtimes()
    if preferred_name:
        for rt in runtimes:
            if rt.get("name") == preferred_name:
                return rt
    for rt in runtimes:
        spec = rt.get("runtimeSpec") or {}
        if spec.get("variant") == "VARIANT_GPU":
            return rt
    if not allow_create:
        raise RuntimeError(
            "No active Colab GPU runtime found. Run with `--setup` first to provision a T4 runtime."
        )
    print(f"[colab] Creating Colab Pro GPU runtime ({accelerator} SHAPE_STANDARD)...")
    created = client.create_runtime(accelerator=accelerator, shape="SHAPE_STANDARD")
    print(f"[colab] Created runtime: {created.get('name')}")
    return created


def _ensure_session_and_ollama(
    client: ColabMCPClient,
    runtime_name: str,
    model_name: str,
    *,
    run_setup: bool,
) -> str:
    if run_setup:
        print(f"[colab 1/4] Checking GPU & installing Ollama on {runtime_name}...", flush=True)
        res1 = client.execute_code(
            build_setup_install_ollama_code(),
            runtime=runtime_name,
            timeout=180.0,
        )
        if res1.get("executionError"):
            raise RuntimeError(f"Colab setup step 1 error: {res1['executionError']}")
        print(str(res1.get("stdout", "")).strip(), flush=True)
        session_name = str(res1.get("session", ""))
        if not session_name:
            raise RuntimeError("Colab `execute_code` did not return a session name.")

        steps = (
            ("2/4", "Starting Ollama on 127.0.0.1:11434...", build_setup_start_ollama_code(), 60.0),
            ("3/4", f"Ensuring model {model_name} is pulled...", build_setup_pull_model_code(model_name), 240.0),
            ("4/4", f"Warming up {model_name} into GPU VRAM...", build_setup_warmup_code(model_name), 240.0),
        )
        for label, desc, code, timeout_sec in steps:
            print(f"[colab {label}] {desc}", flush=True)
            res = client.execute_code(code, session=session_name, timeout=timeout_sec)
            if res.get("executionError"):
                raise RuntimeError(f"Colab setup step {label} error: {res['executionError']}")
            out = str(res.get("stdout", "")).strip()
            if out:
                print(out, flush=True)
        return session_name

    # Reuse runtime cleanly by checking Ollama tags in a new session.
    check_code = (
        "import urllib.request; "
        "urllib.request.urlopen('http://127.0.0.1:11434/api/tags', timeout=3); "
        "print('OLLAMA_ALIVE')"
    )
    res = client.execute_code(check_code, runtime=runtime_name, timeout=30.0)
    if res.get("executionError") or "OLLAMA_ALIVE" not in str(res.get("stdout", "")):
        return _ensure_session_and_ollama(client, runtime_name, model_name, run_setup=True)
    session_name = str(res.get("session", ""))
    print(f"[colab] Reusing active Ollama session: {session_name}")
    return session_name


def make_handler(client: ColabMCPClient, session_name: str, runtime_name: str, model_name: str):
    class _ProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: object) -> None:
            print(f"[proxy] {fmt % args}", flush=True)

        def _send_json(self, status: int, body_text: str) -> None:
            raw = body_text.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send_json(
                    200,
                    json.dumps(
                        {
                            "status": "ok",
                            "runtime": runtime_name,
                            "model": model_name,
                            "mode": "colab-mcp",
                        }
                    ),
                )
                return
            if self.path.rstrip("/") == "/v1/models":
                res = client.execute_code(
                    build_remote_forward_code("GET", "/v1/models", timeout_sec=30.0),
                    session=session_name,
                    timeout=60.0,
                )
                status, body = parse_remote_marker(str(res.get("stdout", "")))
                self._send_json(status, body)
                return
            self._send_json(404, json.dumps({"error": f"Unsupported path: {self.path}"}))

        def do_POST(self) -> None:  # noqa: N802
            if self.path.rstrip("/") != "/v1/chat/completions":
                self._send_json(404, json.dumps({"error": f"Unsupported path: {self.path}"}))
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, json.dumps({"error": "Invalid Content-Length"}))
                return
            if length <= 0 or length > MAX_BODY_BYTES:
                self._send_json(413, json.dumps({"error": "Payload size out of bounds"}))
                return
            body = self.rfile.read(length)
            t0 = time.perf_counter()
            try:
                res = client.execute_code(
                    build_remote_forward_code(
                        "POST",
                        "/v1/chat/completions",
                        body_bytes=body,
                        timeout_sec=180.0,
                    ),
                    session=session_name,
                    timeout=240.0,
                )
                if res.get("executionError"):
                    self._send_json(
                        502,
                        json.dumps({"error": f"Colab executionError: {res['executionError']}"}),
                    )
                    return
                status, resp_body = parse_remote_marker(str(res.get("stdout", "")))
                elapsed = round((time.perf_counter() - t0) * 1000)
                print(f"[proxy] /v1/chat/completions -> HTTP {status} ({elapsed} ms)", flush=True)
                self._send_json(status, resp_body)
            except Exception as exc:
                self._send_json(502, json.dumps({"error": str(exc)}))

    return _ProxyHandler


def main(argv: list[str] | None = None) -> int:
    _load_dotenv_simple(DEFAULT_ENV_PATH)

    parser = argparse.ArgumentParser(
        prog="colab-mcp-proxy",
        description="Local OpenAI-compatible bridge from local-skydive to Colab Pro via MCP (zero tunnels).",
    )
    parser.add_argument("--list", action="store_true", help="List active Colab runtimes and exit.")
    parser.add_argument(
        "--setup",
        action="store_true",
        help="Ensure a Colab GPU runtime exists, install Ollama, and pull COLAB_MODEL_NAME.",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Start loopback OpenAI-compatible proxy on http://127.0.0.1:<port>/v1.",
    )
    parser.add_argument(
        "--shutdown",
        action="store_true",
        help="Delete active Colab runtime(s) immediately to stop Compute Unit burn.",
    )
    parser.add_argument("--yes", action="store_true", help="Skip confirmation prompt on --shutdown.")
    parser.add_argument("--runtime", default=os.environ.get("COLAB_RUNTIME_NAME", "").strip())
    parser.add_argument("--accelerator", default=os.environ.get("COLAB_ACCELERATOR", "T4").strip())
    parser.add_argument("--model", default=os.environ.get("COLAB_MODEL_NAME", "qwen3-vl:8b").strip())
    parser.add_argument("--port", type=int, default=int(os.environ.get("COLAB_PROXY_PORT", "8787")))
    args = parser.parse_args(argv)

    if not any((args.list, args.setup, args.serve, args.shutdown)):
        args.serve = True

    client = ColabMCPClient(mcp_url=os.environ.get("COLAB_MCP_URL", DEFAULT_MCP_URL))

    if args.list:
        tier = client.get_subscription()
        runtimes = client.list_runtimes()
        print(f"Colab tier: {tier}")
        print(f"Quota project: {client.quota_project}")
        if not runtimes:
            print("Active runtimes: 0")
        else:
            for rt in runtimes:
                print(" -", rt.get("name"), rt.get("runtimeSpec"))
        return 0

    if args.shutdown:
        runtimes = client.list_runtimes()
        targets = (
            [rt for rt in runtimes if rt.get("name") == args.runtime]
            if args.runtime
            else runtimes
        )
        if not targets:
            print("No matching active Colab runtimes to shut down.")
            return 0
        for rt in targets:
            name = str(rt.get("name"))
            if not args.yes:
                ans = input(f"Delete Colab runtime {name} ({rt.get('runtimeSpec')})? [y/N]: ").strip().lower()
                if ans not in {"y", "yes"}:
                    print(f"Skipped {name}.")
                    continue
            client.delete_runtime(name)
            print(f"Deleted {name}.")
        return 0

    rt = _pick_or_create_runtime(
        client,
        preferred_name=args.runtime,
        accelerator=args.accelerator,
        allow_create=bool(args.setup),
    )
    runtime_name = str(rt["name"])
    session_name = _ensure_session_and_ollama(
        client,
        runtime_name,
        args.model,
        run_setup=bool(args.setup),
    )

    if not args.serve:
        print(f"\nSetup complete on {runtime_name}.")
        print("Start the proxy with:")
        print(f"  .\\.venv\\Scripts\\python.exe colab\\mcp_openai_proxy.py --serve")
        print("Remember to run `--shutdown --yes` when finished to save Colab Compute Units!")
        return 0

    host = "127.0.0.1"
    server = ThreadingHTTPServer(
        (host, args.port),
        make_handler(client, session_name, runtime_name, args.model),
    )
    print("=" * 68)
    print(f"Colab MCP OpenAI Proxy READY on http://{host}:{args.port}/v1")
    print(f"Runtime : {runtime_name} ({args.accelerator})")
    print(f"Model   : {args.model} (kept on Colab VM 127.0.0.1:11434 — ZERO public tunnels)")
    print("Set in .env:")
    print(f"  MODEL_BASE_URL=http://{host}:{args.port}/v1")
    print(f"  MODEL_NAME={args.model}")
    print("  API_KEY=colab-mcp")
    print("STOP CU BURN when done: python colab\\mcp_openai_proxy.py --shutdown --yes")
    print("=" * 68, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nProxy stopped locally.")
        print(
            "NOTE: Colab runtime is still running! Run this to stop Compute Unit burn:\n"
            "  .\\.venv\\Scripts\\python.exe colab\\mcp_openai_proxy.py --shutdown --yes"
        )
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
