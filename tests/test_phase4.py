"""Automated Phase 4 tests: voice steering queue/stop phrases, .wsb XML isolation, and launcher."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
import threading
import unittest
import xml.etree.ElementTree as ET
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
import voice  # noqa: E402


class TestVoiceSteeringQueue(unittest.TestCase):
    def test_stop_phrase_classification(self) -> None:
        for phrase in (
            "stop",
            "Stop now!",
            "please abort",
            "hey stop agent",
            "emergency stop",
            "cancel task",
            "halt.",
            "quit",
        ):
            self.assertTrue(voice.is_stop_phrase(phrase), f"Expected stop for {phrase!r}")

        for phrase in (
            "click the stop button",
            "open notepad",
            "click the second tab instead",
            "scroll down a bit",
            "",
        ):
            self.assertFalse(voice.is_stop_phrase(phrase), f"Unexpected stop for {phrase!r}")

    def test_queue_fifo_and_immediate_stop_event(self) -> None:
        stop_ev = threading.Event()
        q = voice.VoiceSteeringQueue(stop_event=stop_ev)

        self.assertIsNone(q.push(""))
        self.assertIsNone(q.push("..."))
        q.push("Click the second tab instead")
        q.push("Scroll down")
        self.assertFalse(stop_ev.is_set())
        self.assertFalse(q.has_stop())
        self.assertEqual(
            q.drain_instructions(),
            ["Click the second tab instead", "Scroll down"],
        )
        self.assertEqual(q.drain_instructions(), [])

        cmd = q.push("Stop now!")
        self.assertIsNotNone(cmd)
        self.assertTrue(cmd.is_stop)  # type: ignore[union-attr]
        self.assertTrue(q.has_stop())
        self.assertTrue(stop_ev.is_set())
        self.assertEqual(q.drain_instructions(), [])

    def test_brain_includes_steering_notes_when_provided(self) -> None:
        cfg = config.AgentConfig(
            model_base_url="http://127.0.0.1:11434/v1",
            model_name="mock",
            api_key="ollama",
        )
        b = brain.VisionBrain(cfg, client=object())
        frame = capture.CaptureFrame(
            image_bytes=b"\xff\xd8\xff\xd9",
            mime_type="image/jpeg",
            mapper=capture.CoordinateMapper(0, 0, 1920, 1080, 1280, 720),
            timestamp=0.0,
        )
        msgs_plain = b._build_messages("Open menu", frame, [], "Notepad")
        self.assertNotIn("Live user steering", msgs_plain[1]["content"][0]["text"])

        msgs_steered = b._build_messages(
            "Open menu",
            frame,
            [],
            "Notepad",
            steering_notes=["click the second tab instead"],
        )
        user_text = msgs_steered[1]["content"][0]["text"]
        self.assertIn("Live user steering", user_text)
        self.assertIn("click the second tab instead", user_text)

    def test_run_agent_consumes_voice_steering_and_aborts_on_voice_stop(self) -> None:
        received_notes: list[object] = []

        class _FakeBrain:
            def __init__(self) -> None:
                self.calls = 0

            def plan(self, **kwargs: object) -> brain.AgentAction:
                self.calls += 1
                received_notes.append(kwargs.get("steering_notes"))
                if self.calls == 1:
                    return brain.AgentAction(action="wait", wait_seconds=0.1, reason="Wait")
                return brain.AgentAction(action="done", summary="Done", reason="Done")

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

            vq = voice.VoiceSteeringQueue()
            vq.push("click the second tab instead")
            with redirect_stdout(io.StringIO()):
                rc = agent_main.run_agent(
                    cfg,
                    capturer,
                    _FakeBrain(),
                    task="Test steering",
                    live_execute=False,
                    max_steps=3,
                    save_screenshots=False,
                    voice_instance=vq,
                )
            self.assertEqual(rc, 0)
            self.assertEqual(received_notes[0], ["click the second tab instead"])

            log_path = next(Path(tmp).glob("run_*.jsonl"))
            events = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
            self.assertTrue(any(e["event"] == "voice_steering" for e in events))

        with tempfile.TemporaryDirectory() as tmp2:
            cfg2 = config.AgentConfig(
                model_base_url="http://127.0.0.1:11434/v1",
                model_name="mock",
                api_key="ollama",
                action_delay_sec=0.0,
                log_dir=Path(tmp2),
                use_ui_automation=False,
            )
            vq_stop = voice.VoiceSteeringQueue()
            vq_stop.push("stop now")
            with (
                patch.object(agent_main, "execute_action", side_effect=AssertionError("Must not execute!")),
                redirect_stdout(io.StringIO()),
            ):
                rc2 = agent_main.run_agent(
                    cfg2,
                    capturer,
                    _FakeBrain(),
                    task="Test voice stop",
                    live_execute=False,
                    max_steps=3,
                    save_screenshots=False,
                    voice_instance=vq_stop,
                )
            self.assertEqual(rc2, 130)


class TestSandboxConfigAndLauncher(unittest.TestCase):
    def test_wsb_xml_is_valid_and_isolated(self) -> None:
        wsb_path = PROJECT_DIR / "sandbox" / "local-skydive.wsb"
        self.assertTrue(wsb_path.exists())
        raw = wsb_path.read_text(encoding="utf-8")
        root = ET.fromstring(raw)
        self.assertEqual(root.tag, "Configuration")

        self.assertEqual(root.findtext("AudioInput"), "Disable")
        self.assertEqual(root.findtext("ClipboardRedirection"), "Disable")
        self.assertEqual(root.findtext("PrinterRedirection"), "Disable")
        self.assertEqual(root.findtext("ProtectedClient"), "Enable")

        folders = root.findall("./MappedFolders/MappedFolder")
        self.assertEqual(len(folders), 1, "Only local-skydive may be mapped into Sandbox")
        host_folder = (folders[0].findtext("HostFolder") or "").strip().lower()
        read_only = (folders[0].findtext("ReadOnly") or "").strip().lower()
        self.assertEqual(host_folder, r"d:\documents\projects\mysystem\local-skydive")
        self.assertEqual(read_only, "true")

        for forbidden in (".ssh", "appdata", "chrome", "firefox", "credentials"):
            self.assertNotIn(forbidden, host_folder)

    def test_run_ps1_forwards_info_flag(self) -> None:
        launcher = PROJECT_DIR / "run.ps1"
        self.assertTrue(launcher.exists())
        if sys.platform != "win32":
            self.skipTest("PowerShell launcher test is Windows-only")
        res = subprocess.run(
            ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(launcher), "--info"],
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("local-skydive Environment Check", res.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
