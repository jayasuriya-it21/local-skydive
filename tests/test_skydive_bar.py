"""Automated tests for Skydive floating top bar, mouse-takeover, and stdin IPC."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import brain  # noqa: E402
import capture  # noqa: E402
import config  # noqa: E402
import main as agent_main  # noqa: E402
import safety  # noqa: E402
import skydive_bar  # noqa: E402


class TestSkydiveBarHelpers(unittest.TestCase):
    def test_build_backend_env_presets(self) -> None:
        base = {"EXISTING": "1", "MODEL_NAME": "orig"}
        local_env = skydive_bar.build_backend_env("local", base)
        self.assertEqual(local_env["MODEL_BASE_URL"], "http://127.0.0.1:11434/v1")
        self.assertEqual(local_env["MODEL_NAME"], "qwen3-vl:2b")
        self.assertEqual(local_env["API_KEY"], "ollama")
        self.assertEqual(local_env["EXISTING"], "1")
        self.assertEqual(base["MODEL_NAME"], "orig")

        colab_env = skydive_bar.build_backend_env("colab", base)
        self.assertEqual(colab_env["MODEL_BASE_URL"], "http://127.0.0.1:8787/v1")
        self.assertEqual(colab_env["MODEL_NAME"], "qwen3-vl:8b")

        dot_env = skydive_bar.build_backend_env("env", base)
        self.assertEqual(dot_env["MODEL_NAME"], "orig")

        with self.assertRaises(ValueError):
            skydive_bar.build_backend_env("unknown", base)

    def test_parse_skydive_event(self) -> None:
        line = skydive_bar.EVENT_PREFIX + '{"event":"plan","step":1,"brief":"click_id(2)"}'
        self.assertEqual(
            skydive_bar.parse_skydive_event(line),
            {"event": "plan", "step": 1, "brief": "click_id(2)"},
        )
        self.assertIsNone(skydive_bar.parse_skydive_event("normal log line"))
        self.assertIsNone(skydive_bar.parse_skydive_event(skydive_bar.EVENT_PREFIX + "{bad"))

    def test_clamp_bar_position(self) -> None:
        self.assertEqual(
            skydive_bar.clamp_bar_position(-50, -10, 780, 48, 1920, 1080),
            (8, 8),
        )
        self.assertEqual(
            skydive_bar.clamp_bar_position(1800, 1200, 780, 48, 1920, 1080),
            (1132, 1024),
        )


class TestMouseTakeoverAndStdinIPC(unittest.TestCase):
    def test_cursor_moved_beyond(self) -> None:
        self.assertFalse(safety.cursor_moved_beyond((100, 100), (140, 130), 80))  # 50 px
        self.assertTrue(safety.cursor_moved_beyond((100, 100), (160, 180), 80))   # 100 px
        self.assertFalse(safety.cursor_moved_beyond((100, 100), (180, 100), 80))  # exact threshold
        self.assertFalse(safety.cursor_moved_beyond((0, 0), (500, 500), 0))       # disabled

    def test_stdin_steering_and_inline_confirm_routing(self) -> None:
        bridge = agent_main.StdinSteeringBridge()
        bridge.handle_line('{"cmd":"steer","text":"click View instead"}')
        bridge.handle_line('{"cmd":"confirm","approved":true}')
        bridge.handle_line("not json")

        self.assertEqual(bridge.drain_instructions(), ["click View instead"])
        self.assertEqual(bridge.drain_instructions(), [])
        self.assertTrue(bridge.wait_for_confirm(timeout_sec=1.0))

        bridge.handle_line('{"cmd":"stop"}')
        self.assertTrue(bridge.has_stop())
        self.assertFalse(bridge.wait_for_confirm(timeout_sec=0.2))

    def test_run_agent_emits_ipc_events_and_consumes_stdin_steering(self) -> None:
        received_notes: list[object] = []

        class _FakeBrain:
            def __init__(self) -> None:
                self.n = 0

            def plan(self, **kwargs: object) -> brain.AgentAction:
                self.n += 1
                received_notes.append(kwargs.get("steering_notes"))
                if self.n == 1:
                    return brain.AgentAction(action="wait", wait_seconds=0.1, reason="Pause")
                return brain.AgentAction(action="done", summary="All set", reason="Done")

        bridge = agent_main.StdinSteeringBridge()
        bridge.handle_line('{"cmd":"steer","text":"focus the second tab"}')

        out = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            cfg = config.AgentConfig(
                model_base_url="http://127.0.0.1:11434/v1",
                model_name="mock",
                api_key="ollama",
                action_delay_sec=0.0,
                log_dir=Path(tmp),
                use_ui_automation=False,
            )
            capturer = capture.ScreenCapturer(monitor_index=1, max_width=1280)
            with redirect_stdout(out):
                rc = agent_main.run_agent(
                    cfg,
                    capturer,
                    _FakeBrain(),
                    task="IPC test",
                    live_execute=False,
                    max_steps=3,
                    save_screenshots=False,
                    ipc_bridge=bridge,
                )
        self.assertEqual(rc, 0)
        self.assertEqual(received_notes[0], ["focus the second tab"])
        events = [
            ev
            for line in out.getvalue().splitlines()
            if (ev := skydive_bar.parse_skydive_event(line)) is not None
        ]
        self.assertTrue(any(e["event"] == "start" for e in events))
        self.assertTrue(any(e["event"] == "done" for e in events))


class TestLiveSkydiveBarWindow(unittest.TestCase):
    def test_bar_self_test_applies_capture_exclusion(self) -> None:
        if sys.platform != "win32":
            self.skipTest("Windows-only Win32 test")
        res = subprocess.run(
            [sys.executable, str(PROJECT_DIR / "skydive_bar.py"), "--self-test"],
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        payload = json.loads(res.stdout.strip().splitlines()[-1])
        self.assertGreater(payload["hwnd"], 0)
        self.assertTrue(payload["exclude_from_capture"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
