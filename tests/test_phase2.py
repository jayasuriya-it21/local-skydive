"""Automated Phase 2 regression tests: UI Automation filtering, SoM badges, and click_id wiring."""

from __future__ import annotations

import io
import json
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

from PIL import Image  # noqa: E402

import brain  # noqa: E402
import capture  # noqa: E402
import config  # noqa: E402
import main as agent_main  # noqa: E402
import safety  # noqa: E402
import ui_tree  # noqa: E402


def _make_blank_frame(width: int = 1280, height: int = 720) -> capture.CaptureFrame:
    img = Image.new("RGB", (width, height), (245, 245, 245))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return capture.CaptureFrame(
        image_bytes=buf.getvalue(),
        mime_type="image/jpeg",
        mapper=capture.CoordinateMapper(0, 0, 1920, 1080, width, height),
        timestamp=0.0,
    )


class TestUITreeFilteringAndNumbering(unittest.TestCase):
    def test_filters_offscreen_disabled_non_interactive_tiny_giant_and_dupes(self) -> None:
        mapper = capture.CoordinateMapper(0, 0, 1920, 1080, 1280, 720)
        raw = [
            # Valid controls (intentionally unsorted)
            ui_tree.RawUIControl("Send", "Button", 900, 300, 1000, 340),
            ui_tree.RawUIControl("Search", "Edit", 100, 80, 420, 120),
            # Duplicate of Search (within 8px center bucket)
            ui_tree.RawUIControl("search", "Edit", 102, 81, 422, 121),
            # Dual-role duplicate (Win11 Notepad exposes both MenuItem and Button for "File")
            ui_tree.RawUIControl("Send", "MenuItem", 900, 300, 1000, 340),
            # Offscreen / disabled / non-interactive / tiny / giant
            ui_tree.RawUIControl("Hidden", "Button", 10, 10, 90, 40, offscreen=True),
            ui_tree.RawUIControl("Disabled", "Button", 10, 10, 90, 40, enabled=False),
            ui_tree.RawUIControl("Container", "Pane", 0, 0, 500, 500),
            ui_tree.RawUIControl("Dot", "Button", 10, 10, 14, 14),
            ui_tree.RawUIControl("FullDoc", "Document", 0, 0, 1920, 1080),
            # Completely outside monitor bounds
            ui_tree.RawUIControl("OtherMon", "Button", 2000, 100, 2100, 140),
            # Partially overlapping right edge -> clipped cleanly
            ui_tree.RawUIControl("EdgeBtn", "Button", 1850, 80, 1980, 120),
        ]
        elems, truncated = ui_tree.filter_and_number_elements(raw, mapper, max_elements=10)
        self.assertFalse(truncated)
        self.assertEqual([e.name for e in elems], ["Search", "EdgeBtn", "Send"])
        self.assertEqual([e.element_id for e in elems], [1, 2, 3])
        # EdgeBtn clipped right edge to 1920
        self.assertEqual(elems[1].right, 1920)
        self.assertEqual(elems[0].center, (260, 100))

    def test_max_elements_sets_truncated_flag(self) -> None:
        mapper = capture.CoordinateMapper(0, 0, 1920, 1080, 1280, 720)
        raw = [
            ui_tree.RawUIControl(f"Btn {i}", "Button", i * 60, 50, i * 60 + 50, 90)
            for i in range(10)
        ]
        elems, truncated = ui_tree.filter_and_number_elements(raw, mapper, max_elements=4)
        self.assertTrue(truncated)
        self.assertEqual(len(elems), 4)
        self.assertEqual([e.element_id for e in elems], [1, 2, 3, 4])


class TestSetOfMarkOverlay(unittest.TestCase):
    def test_draw_som_overlay_modifies_pixels_and_preserves_mapper(self) -> None:
        frame = _make_blank_frame()
        elem = ui_tree.UIElement(
            element_id=1,
            name="Save",
            control_type="Button",
            left=300,
            top=150,
            right=480,
            bottom=210,
        )
        snap = ui_tree.UITreeSnapshot(elements=(elem,), window_title="Notepad")
        annotated = ui_tree.draw_som_overlay(frame, snap)

        self.assertEqual(annotated.mapper, frame.mapper)
        self.assertNotEqual(annotated.image_bytes, frame.image_bytes)
        img_before = Image.open(io.BytesIO(frame.image_bytes))
        img_after = Image.open(io.BytesIO(annotated.image_bytes))
        self.assertEqual(img_before.size, img_after.size)
        # Pixel on top border of button should change color noticeably
        sx, sy = frame.mapper.to_scaled(elem.left, elem.top)
        self.assertNotEqual(img_before.getpixel((sx + 10, sy)), img_after.getpixel((sx + 10, sy)))


class TestClickIdAndLabelRisk(unittest.TestCase):
    def test_click_id_triggers_risk_gate_on_risky_ui_label(self) -> None:
        act = brain.AgentAction(action="click_id", element_id=1, reason="Proceed")
        r_send = safety.assess_risk(act, window_title="Inbox", target_label="Send")
        self.assertTrue(r_send.is_risky)

        r_del = safety.assess_risk(act, window_title="Explorer", target_label="Permanently Delete")
        self.assertTrue(r_del.is_risky)

        r_safe = safety.assess_risk(act, window_title="Notepad", target_label="Format")
        self.assertFalse(r_safe.is_risky)

    def test_dry_run_wires_som_and_resolves_click_id_to_exact_center(self) -> None:
        elem = ui_tree.UIElement(
            element_id=1,
            name="Send",
            control_type="Button",
            left=900,
            top=300,
            right=1000,
            bottom=360,
        )
        fake_snap = ui_tree.UITreeSnapshot(elements=(elem,), window_title="Demo Mail", extraction_ms=12.3)
        captured_prompts: list[str | None] = []

        steps = iter(
            [
                brain.AgentAction(action="click_id", element_id=1, reason="Click the button"),
                brain.AgentAction(action="click_id", element_id=99, reason="Bad ID"),
                brain.AgentAction(action="done", summary="Verified click_id", reason="Done"),
            ]
        )

        class _FakeBrain:
            def plan(self, **kwargs: object) -> brain.AgentAction:
                captured_prompts.append(kwargs.get("ui_elements_text"))  # type: ignore[arg-type]
                return next(steps)

        with tempfile.TemporaryDirectory() as tmp:
            cfg = config.AgentConfig(
                model_base_url="http://127.0.0.1:11434/v1",
                model_name="qwen3-vl:2b",
                api_key="ollama",
                action_delay_sec=0.0,
                log_dir=Path(tmp),
                use_ui_automation=True,
                ui_draw_som_badges=True,
            )
            capturer = capture.ScreenCapturer(monitor_index=1, max_width=1280)

            with (
                patch.object(agent_main, "extract_ui_tree", return_value=fake_snap),
                patch.object(agent_main, "get_active_window_title", return_value="Demo Mail"),
                patch.object(
                    agent_main,
                    "execute_action",
                    side_effect=AssertionError("Must NOT execute in dry-run!"),
                ),
                redirect_stdout(io.StringIO()),
            ):
                rc = agent_main.run_agent(
                    cfg,
                    capturer,
                    _FakeBrain(),
                    task="Test click_id wiring",
                    live_execute=False,
                    max_steps=5,
                    save_screenshots=False,
                )

            self.assertEqual(rc, 0)
            self.assertIsNotNone(captured_prompts[0])
            self.assertIn('[1] "Send" (Button,', captured_prompts[0] or "")

            log_path = next(Path(tmp).glob("run_*.jsonl"))
            events = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
            plan1 = events[1]
            self.assertEqual(plan1["physical_point"], [950, 330])
            self.assertTrue(any("Send" in r for r in plan1["risk_reasons"]))
            self.assertTrue(any(e["event"] == "invalid_element_id" for e in events))

    def test_live_ui_tree_extraction_does_not_crash(self) -> None:
        capturer = capture.ScreenCapturer(monitor_index=1, max_width=1280)
        info = capturer.describe_display()
        mapper = capture.CoordinateMapper(
            origin_x=int(info["origin_x"]),
            origin_y=int(info["origin_y"]),
            phys_width=int(info["physical_width"]),
            phys_height=int(info["physical_height"]),
            scaled_width=int(info["scaled_width"]),
            scaled_height=int(info["scaled_height"]),
        )
        snap = ui_tree.extract_ui_tree(mapper, max_elements=25, timeout_sec=1.5)
        self.assertIsInstance(snap, ui_tree.UITreeSnapshot)
        self.assertLessEqual(len(snap.elements), 25)
        print(
            f"[ui_tree OK] window={snap.window_title!r} | "
            f"elements={len(snap.elements)} | time={snap.extraction_ms} ms | truncated={snap.truncated}"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
