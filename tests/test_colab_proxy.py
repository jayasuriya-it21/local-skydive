"""Automated unit tests for the zero-tunnel Colab MCP OpenAI proxy (no network/GCP calls)."""

from __future__ import annotations

import ast
import http.client
import io
import json
import sys
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

PROJECT_DIR = Path(__file__).resolve().parent.parent
COLAB_DIR = PROJECT_DIR / "colab"
if str(COLAB_DIR) not in sys.path:
    sys.path.insert(0, str(COLAB_DIR))

import mcp_openai_proxy as proxy  # noqa: E402


class TestColabMCPProxyHelpers(unittest.TestCase):
    def test_extract_tool_payload_structured_and_text_json(self) -> None:
        resp_struct = {"result": {"structuredContent": {"tier": "SUBSCRIPTION_TIER_PRO"}}}
        self.assertEqual(proxy.extract_tool_payload(resp_struct), {"tier": "SUBSCRIPTION_TIER_PRO"})

        resp_text = {"result": {"content": [{"type": "text", "text": '{"runtimes": []}'}]}}
        self.assertEqual(proxy.extract_tool_payload(resp_text), {"runtimes": []})

        with self.assertRaises(RuntimeError):
            proxy.extract_tool_payload({"error": {"code": -32000, "message": "boom"}})

        with self.assertRaises(RuntimeError):
            proxy.extract_tool_payload(
                {"result": {"isError": True, "content": [{"type": "text", "text": "bad"}]}}
            )

    def test_parse_remote_marker(self) -> None:
        code, body = proxy.parse_remote_marker('noise\n<<<SKY_OK>>>{"id":"1"}')
        self.assertEqual(code, 200)
        self.assertEqual(body, '{"id":"1"}')

        code2, body2 = proxy.parse_remote_marker('<<<SKY_ERR:404>>>{"error":"missing"}')
        self.assertEqual(code2, 404)
        self.assertEqual(body2, '{"error":"missing"}')

        code3, _ = proxy.parse_remote_marker("no marker at all")
        self.assertEqual(code3, 502)

    def test_remote_code_builders_parse_as_valid_python(self) -> None:
        for src in (
            proxy.build_setup_install_ollama_code(),
            proxy.build_setup_start_ollama_code(),
            proxy.build_setup_pull_model_code("qwen3-vl:8b"),
            proxy.build_setup_warmup_code("qwen3-vl:8b"),
            proxy.build_remote_setup_code("qwen3-vl:8b"),
        ):
            ast.parse(src)
        fwd_src = proxy.build_remote_forward_code("POST", "/v1/chat/completions", b'{"hi":1}')
        ast.parse(fwd_src)
        self.assertIn("127.0.0.1:11434", fwd_src)

    def test_post_rpc_retries_incomplete_read_with_same_execution_id(self) -> None:
        client = proxy.ColabMCPClient.__new__(proxy.ColabMCPClient)
        client.mcp_url = "https://example.invalid/mcp"
        client.quota_project = "test-proj"
        client._token = "tok"
        client._token_at = 1e18
        client._session_id = "sid-1"
        client._initialized = True
        client._req_id = 0

        seen_execution_ids: list[str] = []

        class _FakeResp:
            headers = {"Content-Type": "application/json", "Mcp-Session-Id": "sid-1"}

            def __enter__(self) -> _FakeResp:
                return self

            def __exit__(self, *_: object) -> None:
                return None

            def read(self) -> bytes:
                return json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"structuredContent": {"ok": True}}}).encode("utf-8")

        def _fake_urlopen(req: urllib.request.Request, timeout: float = 0) -> _FakeResp:
            del timeout
            body = json.loads(req.data.decode("utf-8"))  # type: ignore[union-attr]
            seen_execution_ids.append(body["params"]["arguments"]["executionId"])
            if len(seen_execution_ids) == 1:
                raise http.client.IncompleteRead(b"partial")
            return _FakeResp()

        payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "execute_code",
                "arguments": {
                    "session": "runtimes/r-1/sessions/s-1",
                    "executionId": "exec-fixed-123",
                    "code": "print(1)",
                },
            },
        }
        with patch.object(urllib.request, "urlopen", side_effect=_fake_urlopen), patch.object(proxy.time, "sleep"):
            result = client._post_rpc(payload)

        self.assertEqual(seen_execution_ids, ["exec-fixed-123", "exec-fixed-123"])
        self.assertEqual(proxy.extract_tool_payload(result), {"ok": True})

    def test_no_hardcoded_personal_identifiers(self) -> None:
        src = (COLAB_DIR / "mcp_openai_proxy.py").read_text(encoding="utf-8")
        self.assertNotIn("project-98e52229", src)
        self.assertNotIn("suriya2042", src)
        self.assertNotIn("gho_", src)
        self.assertNotIn("AIza", src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
