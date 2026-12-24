"""Automated Phase 1 regression tests for local-skydive (zero live mouse/keyboard movement)."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from openai import BadRequestError  # noqa: E402
from PIL import Image  # noqa: E402

import brain  # noqa: E402
import capture  # noqa: E402
import config  # noqa: E402
import main as agent_main  # noqa: E402
import safety  # noqa: E402


class TestConfig(unittest.TestCase):
    def test_is_local_url_and_mask(self) -> None:
        self.assertTrue(config.is_local_url("http://127.0.0.1:11434/v1"))
        self.assertTrue(config.is_local_url("http://localhost:8080/v1"))
        self.assertTrue(config.is_local_url("http://[::1]:11434/v1"))
        self.assertFalse(
            config.is_local_url("https://generativelanguage.googleapis.com/v1beta/openai/")
        )
        self.assertFalse(config.is_local_url("https://integrate.api.nvidia.com/v1"))
        self.assertEqual(config.mask_secret(""), "<unset>")
        self.assertEqual(config.mask_secret("REPLACE_WITH_GEMINI_API_KEY"), "<placeholder>")
        self.assertEqual(config.mask_secret("abcd1234wxyz"), "abcd...wxyz")

    def test_env_example_rejected_as_placeholder(self) -> None:
        saved = {k: os.environ.pop(k, None) for k in ("MODEL_BASE_URL", "MODEL_NAME", "API_KEY")}
        try:
            cfg = config.load_config(PROJECT_DIR / ".env.example")
            self.assertEqual(cfg.model_name, "gemini-2.5-flash")
            self.assertFalse(cfg.is_local_backend)
            with self.assertRaises(ValueError) as ctx:
                cfg.validate_for_model_call()
            self.assertIn("placeholder", str(ctx.exception))
        finally:
            for k, v in saved.items():
                if v is not None:
                    os.environ[k] = v


class TestCaptureAndDpi(unittest.TestCase):
    def test_dpi_awareness_idempotent(self) -> None:
        status1 = capture.enable_dpi_awareness()
        status2 = capture.enable_dpi_awareness()
        self.assertIn(
            status1,
            {"per_monitor_v1_ok", "per_monitor_v2_ok", "already_set", "legacy_system_ok"},
        )
        self.assertEqual(status1, status2)

    def test_compute_scaled_size(self) -> None:
        self.assertEqual(capture.compute_scaled_size(1920, 1080, 1280), (1280, 720))
        self.assertEqual(capture.compute_scaled_size(800, 600, 1280), (800, 600))
        self.assertEqual(capture.compute_scaled_size(2560, 1440, 1280), (1280, 720))

    def test_coordinate_round_trip_1080p(self) -> None:
        mapper = capture.CoordinateMapper(
            origin_x=0,
            origin_y=0,
            phys_width=1920,
            phys_height=1080,
            scaled_width=1280,
            scaled_height=720,
        )
        self.assertEqual(mapper.to_physical(0, 0), (0, 0))
        self.assertEqual(mapper.to_physical(1279, 719), (1919, 1079))
        self.assertEqual(mapper.to_physical(640, 360), (960, 540))

        max_err = 0
        for sx in range(0, 1280, 17):
            for sy in range(0, 720, 19):
                px, py = mapper.to_physical(sx, sy)
                rx, ry = mapper.to_scaled(px, py)
                max_err = max(max_err, abs(rx - sx), abs(ry - sy))
        self.assertEqual(max_err, 0, "Scaled -> Physical -> Scaled should recover exact pixel at 1.5x")

        with self.assertRaises(ValueError):
            mapper.to_physical(1280, 0, clamp=False)
        self.assertEqual(mapper.to_physical(5000, -50, clamp=True), (1919, 0))

    def test_coordinate_multi_monitor_negative_origin(self) -> None:
        mapper = capture.CoordinateMapper(
            origin_x=-1920,
            origin_y=-100,
            phys_width=1920,
            phys_height=1080,
            scaled_width=1280,
            scaled_height=720,
        )
        self.assertEqual(mapper.to_physical(0, 0), (-1920, -100))
        self.assertEqual(mapper.to_physical(1279, 719), (-1, 979))
        self.assertEqual(mapper.to_scaled(-1920, -100), (0, 0))
        self.assertEqual(mapper.to_scaled(-1, 979), (1279, 719))

    def test_live_screen_capture_metadata(self) -> None:
        capturer = capture.ScreenCapturer(monitor_index=1, max_width=1280, jpeg_quality=80)
        info = capturer.describe_display()
        self.assertGreater(info["physical_width"], 0)
        self.assertGreater(info["physical_height"], 0)

        frame = capturer.capture()
        self.assertTrue(frame.image_bytes.startswith(b"\xff\xd8\xff"), "Expected JPEG header")
        img = Image.open(io.BytesIO(frame.image_bytes))
        self.assertEqual(img.size, (frame.mapper.scaled_width, frame.mapper.scaled_height))
        self.assertTrue(frame.data_url.startswith("data:image/jpeg;base64,"))


class TestBrainSchemaAndClient(unittest.TestCase):
    def test_valid_actions_and_think_strip(self) -> None:
        raw = (
            "<think>Need to open the address bar.</think>\n"
            "```json\n"
            '{"action": "hotkey", "keys": ["Ctrl", "L"], "reason": "Focus browser URL bar"}\n'
            "```"
        )
        act = brain.parse_and_validate_action(raw, image_width=1280, image_height=720)
        self.assertEqual(act.action, "hotkey")
        self.assertEqual(act.keys, ["ctrl", "l"])

        act2 = brain.parse_and_validate_action(
            '{"action": "click_id", "element_id": 4, "reason": "Click Search"}',
            image_width=1280,
            image_height=720,
        )
        self.assertEqual(act2.element_id, 4)

    def test_rejects_extra_keys_and_oob_coords(self) -> None:
        with self.assertRaises(brain.ActionValidationError):
            brain.parse_and_validate_action(
                '{"action": "click_xy", "x": 100, "y": 100, "extra": true, "reason": "bad"}',
                image_width=1280,
                image_height=720,
            )
        with self.assertRaises(brain.ActionValidationError):
            brain.parse_and_validate_action(
                '{"action": "click_xy", "x": 1280, "y": 100, "reason": "out of bounds"}',
                image_width=1280,
                image_height=720,
            )
        with self.assertRaises(brain.ActionValidationError):
            brain.parse_and_validate_action(
                '{"action": "scroll", "scroll_amount": 0, "reason": "zero"}',
                image_width=1280,
                image_height=720,
            )

    def test_brain_retry_and_response_format_fallback(self) -> None:
        calls: list[dict[str, object]] = []

        class _FakeCompletions:
            def __init__(self) -> None:
                self.n = 0

            def create(self, **kwargs: object) -> object:
                calls.append(dict(kwargs))
                self.n += 1
                if self.n == 1:
                    raise BadRequestError(
                        message="response_format not supported",
                        response=SimpleNamespace(request=SimpleNamespace(), status_code=400, headers={}),
                        body={"error": "response_format"},
                    )
                if self.n == 2:
                    text = "not json at all"
                else:
                    text = '{"action": "wait", "wait_seconds": 0.5, "reason": "Let UI settle"}'
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=text))]
                )

        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
        cfg = config.AgentConfig(
            model_base_url="http://127.0.0.1:11434/v1",
            model_name="qwen3-vl:2b",
            api_key="ollama",
        )
        b = brain.VisionBrain(cfg, client=fake_client)
        dummy_frame = capture.CaptureFrame(
            image_bytes=b"\xff\xd8\xff\xd9",
            mime_type="image/jpeg",
            mapper=capture.CoordinateMapper(0, 0, 1920, 1080, 1280, 720),
            timestamp=0.0,
        )
        action = b.plan("Wait briefly", dummy_frame, [])
        self.assertEqual(action.action, "wait")
        self.assertIn("response_format", calls[0])
        self.assertNotIn("response_format", calls[1])
        self.assertEqual(len(calls), 3)


class TestSafety(unittest.TestCase):
    def test_kill_switch_double_esc_and_debounce(self) -> None:
        ks = safety.KillSwitch(window_sec=0.5)
        self.assertFalse(ks.record_escape(1.0))
        self.assertFalse(ks.triggered)
        self.assertFalse(ks.record_escape(1.8))
        self.assertFalse(ks.triggered)
        self.assertTrue(ks.record_escape(2.1))
        self.assertTrue(ks.triggered)

        ks.reset()
        ks._on_press(safety.keyboard.Key.esc)
        ks._on_press(safety.keyboard.Key.esc)
        ks._on_press(safety.keyboard.Key.esc)
        self.assertFalse(ks.triggered)
        ks._on_release(safety.keyboard.Key.esc)
        ks._on_press(safety.keyboard.Key.esc)
        self.assertTrue(ks.triggered)

    def test_point_in_corner(self) -> None:
        self.assertTrue(safety.point_in_corner(0, 0, 0, 0, 1920, 1080, 4))
        self.assertTrue(safety.point_in_corner(1919, 0, 0, 0, 1920, 1080, 4))
        self.assertTrue(safety.point_in_corner(3, 1077, 0, 0, 1920, 1080, 4))
        self.assertTrue(safety.point_in_corner(1916, 1078, 0, 0, 1920, 1080, 4))
        self.assertFalse(safety.point_in_corner(960, 540, 0, 0, 1920, 1080, 4))
        self.assertFalse(safety.point_in_corner(10, 0, 0, 0, 1920, 1080, 4))
        self.assertTrue(safety.point_in_corner(-1920, 0, -1920, 0, 3840, 1080, 4))

    def test_risky_action_and_sensitive_window_gates(self) -> None:
        r1 = safety.assess_risk(
            brain.AgentAction(action="hotkey", keys=["win", "r"], reason="Open Run"),
            "Desktop",
        )
        self.assertTrue(r1.is_risky)

        r2 = safety.assess_risk(
            brain.AgentAction(action="type_text", text="Remove-Item -Recurse C:\\temp", reason="Clean"),
            "Notepad",
        )
        self.assertTrue(r2.is_risky)

        r3 = safety.assess_risk(
            brain.AgentAction(action="type_text", text="echo hi", reason="Print message"),
            "Administrator: Windows PowerShell",
        )
        self.assertTrue(r3.is_risky)
        self.assertTrue(r3.sensitive_window)

        r4 = safety.assess_risk(
            brain.AgentAction(action="click_xy", x=100, y=100, reason="Continue"),
            "Checkout - Stripe Payment",
        )
        self.assertTrue(r4.is_risky)
        self.assertTrue(r4.sensitive_window)

        r5 = safety.assess_risk(
            brain.AgentAction(action="click_xy", x=500, y=500, reason="Click send email button"),
            "Inbox - Mail",
        )
        self.assertTrue(r5.is_risky)

        r_ok = safety.assess_risk(
            brain.AgentAction(
                action="type_text",
                text="Please format the weekly summary nicely",
                reason="Draft notes",
            ),
            "Untitled - Notepad",
        )
        self.assertFalse(r_ok.is_risky)
        self.assertFalse(r_ok.sensitive_window)

    def test_confirm_action_fail_closed(self) -> None:
        risk = safety.RiskAssessment(reasons=["Test risk"])
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertFalse(safety.confirm_action(risk, "test", input_fn=lambda _: ""))
            self.assertFalse(safety.confirm_action(risk, "test", input_fn=lambda _: "n"))
            self.assertFalse(safety.confirm_action(risk, "test", input_fn=lambda _: "maybe"))
            self.assertTrue(safety.confirm_action(risk, "test", input_fn=lambda _: "y"))
            self.assertTrue(safety.confirm_action(risk, "test", input_fn=lambda _: "YES"))

            def _eof(_: str) -> str:
                raise EOFError()

            self.assertFalse(safety.confirm_action(risk, "test", input_fn=_eof))


class TestMainDryRunLoop(unittest.TestCase):
    def test_cli_info_and_dry_run_never_executes(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = agent_main.main(["--info"])
        self.assertEqual(rc, 0)
        self.assertIn("local-skydive Environment Check", buf.getvalue())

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
            steps = iter(
                [
                    brain.AgentAction(
                        action="click_xy", x=640, y=360, reason="Open center item"
                    ),
                    brain.AgentAction(
                        action="click_id", element_id=2, reason="Try UI ID"
                    ),
                    brain.AgentAction(
                        action="done", summary="Dry run verified", reason="Finished"
                    ),
                ]
            )
            fake_brain = SimpleNamespace(plan=lambda **_: next(steps))

            with patch.object(
                agent_main,
                "execute_action",
                side_effect=AssertionError("Must NOT execute in dry-run!"),
            ):
                with redirect_stdout(io.StringIO()):
                    rc = agent_main.run_agent(
                        cfg,
                        capturer,
                        fake_brain,
                        task="Smoke test dry run",
                        live_execute=False,
                        max_steps=5,
                        save_screenshots=False,
                        use_ui_tree=False,
                    )
            self.assertEqual(rc, 0)
            logs = list(Path(tmp).glob("run_*.jsonl"))
            self.assertEqual(len(logs), 1)
            events = [json.loads(line) for line in logs[0].read_text(encoding="utf-8").splitlines()]
            self.assertEqual(events[0]["mode"], "dry_run")
            self.assertEqual(events[1]["physical_point"], [960, 540])
            self.assertEqual(events[-1]["event"], "done")


if __name__ == "__main__":
    unittest.main(verbosity=2)
