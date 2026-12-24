"""Automated Phase 3 tests: Win32 click-through flags, capture exclusion, coordinates, and --guide mode."""

from __future__ import annotations

import io
import json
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
import overlay  # noqa: E402
import ui_tree  # noqa: E402


class TestOverlayGeometryAndFlags(unittest.TestCase):
    def test_win32_ex_style_preserves_existing_bits(self) -> None:
        existing = 0x00000100  # WS_EX_WINDOWEDGE
        merged = overlay.build_win32_ex_style(existing)
        self.assertEqual(merged & existing, existing)
        for flag in (
            overlay.WS_EX_LAYERED,
            overlay.WS_EX_TRANSPARENT,
            overlay.WS_EX_NOACTIVATE,
            overlay.WS_EX_TOOLWINDOW,
        ):
            self.assertEqual(merged & flag, flag, f"Missing flag {hex(flag)}")

    def test_physical_to_logical_scaling_and_negative_origin(self) -> None:
        x, y = overlay.physical_to_logical_point(1920, 540, 0, 0, dpr=1.5)
        self.assertAlmostEqual(x, 1280.0)
        self.assertAlmostEqual(y, 360.0)

        rx, ry, rw, rh = overlay.physical_to_logical_rect(
            -1620, 150, -1320, 300, origin_x=-1920, origin_y=0, dpr=1.5
        )
        self.assertAlmostEqual(rx, 200.0)
        self.assertAlmostEqual(ry, 100.0)
        self.assertAlmostEqual(rw, 200.0)
        self.assertAlmostEqual(rh, 100.0)

    def test_clamp_callout_stays_inside_viewport(self) -> None:
        # Near top-left corner -> flips below target
        lx, ly = overlay.clamp_callout_pos(
            target_x=5, target_y=5, target_w=80, target_h=30,
            label_w=200, label_h=26, canvas_w=1280, canvas_h=720,
        )
        self.assertGreaterEqual(lx, 10.0)
        self.assertGreaterEqual(ly, 45.0)

        # Near right edge -> clamps horizontally inside viewport
        lx2, ly2 = overlay.clamp_callout_pos(
            target_x=1220, target_y=300, target_w=50, target_h=30,
            label_w=200, label_h=26, canvas_w=1280, canvas_h=720,
        )
        self.assertLessEqual(lx2 + 200.0, 1280.0 - 10.0)
        self.assertLess(ly2, 300.0)

    def test_ui_element_debug_shows_both_physical_and_scaled(self) -> None:
        mapper = capture.CoordinateMapper(0, 0, 1920, 1080, 1280, 720)
        elem = ui_tree.UIElement(4, "Close", "Button", 1872, 0, 1920, 21)
        dbg = elem.format_debug(mapper)
        self.assertIn("phys=(1896, 10)", dbg)
        self.assertIn("scaled=(1264, 6)", dbg)


class TestLiveWin32OverlayWindow(unittest.TestCase):
    def test_real_pyside6_overlay_applies_click_through_and_capture_exclusion(self) -> None:
        if sys.platform != "win32":
            self.skipTest("Windows-only Win32 test")
        mapper = capture.CoordinateMapper(0, 0, 1920, 1080, 1280, 720)
        ctrl = overlay.OverlayController(mapper)
        info = ctrl.start(timeout_sec=10.0)
        try:
            self.assertGreater(info.hwnd, 0)
            self.assertTrue(info.click_through_applied, "Click-through WS_EX flags must be applied")
            self.assertTrue(
                info.exclude_from_capture,
                "WDA_EXCLUDEFROMCAPTURE must succeed on Windows 11",
            )
            elem = ui_tree.UIElement(1, "Test", "Button", 200, 200, 320, 240)
            ctrl.show_elements((elem,), status_text="Unit test overlay")
            ctrl.clear(status_text="Cleared")
        finally:
            ctrl.stop(timeout_sec=3.0)


class TestGuideAndModeValidation(unittest.TestCase):
    def test_guide_mode_highlights_without_executing(self) -> None:
        elem = ui_tree.UIElement(
            element_id=1, name="Edit", control_type="MenuItem",
            left=40, top=20, right=90, bottom=52,
        )
        fake_snap = ui_tree.UITreeSnapshot(elements=(elem,), window_title="Notepad")
        guide_calls: list[dict[str, object]] = []

        class _FakeOverlay:
            window_info = None

            def show_guide(self, **kwargs: object) -> None:
                guide_calls.append(kwargs)

            def show_auto(self, **_: object) -> None:
                raise AssertionError("Guide-only mode must not call show_auto")

        steps = iter(
            [
                brain.AgentAction(action="click_id", element_id=1, reason="Open Edit menu"),
                brain.AgentAction(action="done", summary="Guide complete", reason="Done"),
            ]
        )

        class _FakeBrain:
            def plan(self, **_: object) -> brain.AgentAction:
                return next(steps)

        with tempfile.TemporaryDirectory() as tmp:
            cfg = config.AgentConfig(
                model_base_url="http://127.0.0.1:11434/v1",
                model_name="mock",
                api_key="ollama",
                guide_display_sec=0.05,
                action_delay_sec=0.0,
                log_dir=Path(tmp),
                use_ui_automation=True,
            )
            capturer = capture.ScreenCapturer(monitor_index=1, max_width=1280)
            with (
                patch.object(agent_main, "extract_ui_tree", return_value=fake_snap),
                patch.object(agent_main, "get_active_window_title", return_value="Notepad"),
                patch.object(
                    agent_main,
                    "execute_action",
                    side_effect=AssertionError("Guide-only mode must NEVER execute input!"),
                ),
                redirect_stdout(io.StringIO()),
            ):
                rc = agent_main.run_agent(
                    cfg,
                    capturer,
                    _FakeBrain(),
                    task="Guide user to Edit menu",
                    live_execute=False,
                    guide_only=True,
                    max_steps=4,
                    save_screenshots=False,
                    overlay_instance=_FakeOverlay(),  # type: ignore[arg-type]
                )

            self.assertEqual(rc, 0)
            target_calls = [c for c in guide_calls if c.get("target") is not None]
            self.assertEqual(len(target_calls), 1)
            box = target_calls[0]["target"]
            self.assertIsInstance(box, overlay.TargetBox)
            self.assertEqual((box.left, box.top, box.right, box.bottom), (40, 20, 90, 52))
            self.assertEqual(target_calls[0]["detail_text"], "Open Edit menu")

            log_path = next(Path(tmp).glob("run_*.jsonl"))
            events = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(events[0]["mode"], "guide")
            self.assertFalse(any(e["event"] == "executed" for e in events))

    def test_execute_and_guide_mutually_exclusive(self) -> None:
        parser = agent_main.build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(["--task", "x", "--guide", "--execute"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
