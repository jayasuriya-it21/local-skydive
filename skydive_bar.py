"""Clean-room Skydive-style floating top command bar for local-skydive.

Features:
- Compact, frameless, always-on-top draggable pill anchored at top-center (`y = 14px`).
- Original vector compass/chevron icon that collapses/expands between a 42x42 icon
  and the full command bar (~760x48px), expanding cleanly only for live status or
  inline risky-action `[Approve] / [Deny]` prompts.
- Excluded from screenshots via `SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)`
  so `mss` captures never see the bar, while remaining fully clickable & typable.
- Seamless backend switcher: `Local (2B)` (Ollama), `Colab (8B)` (zero-tunnel MCP proxy),
  or `.env` (passes env overrides to `main.py` without modifying `.env`).
- Manual `Start Colab` / `Stop Colab` button polls `http://127.0.0.1:8787/health` and never
  auto-starts a Colab runtime without an explicit click.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wintypes
import json
import os
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path
from typing import Any

from capture import enable_dpi_awareness
from voice import check_voice_dependencies

PROJECT_ROOT = Path(__file__).resolve().parent
MAIN_SCRIPT = PROJECT_ROOT / "main.py"
COLAB_PROXY_SCRIPT = PROJECT_ROOT / "colab" / "mcp_openai_proxy.py"
EVENT_PREFIX = "__SKYDIVE_EVENT__ "
WDA_EXCLUDEFROMCAPTURE = 0x00000011

BACKEND_PRESETS: dict[str, dict[str, str]] = {
    "local": {
        "MODEL_BASE_URL": "http://127.0.0.1:11434/v1",
        "MODEL_NAME": "qwen3-vl:2b",
        "API_KEY": "ollama",
        "MODEL_TIMEOUT_SEC": "90",
    },
    "colab": {
        "MODEL_BASE_URL": "http://127.0.0.1:8787/v1",
        "MODEL_NAME": "qwen3-vl:8b",
        "API_KEY": "colab-mcp",
        "MODEL_TIMEOUT_SEC": "120",
        "MODEL_MAX_TOKENS": "768",
    },
    "env": {},
}

COLAB_HEALTH_URL = "http://127.0.0.1:8787/health"


def build_backend_env(
    preset: str,
    base_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Return a child process environment with backend overrides (never modifies `.env`)."""
    env = dict(os.environ if base_env is None else base_env)
    key = preset.strip().lower()
    if key not in BACKEND_PRESETS:
        raise ValueError(f"Unknown backend preset {preset!r}; expected one of {sorted(BACKEND_PRESETS)}.")
    env.update(BACKEND_PRESETS[key])
    return env


def parse_skydive_event(line: str) -> dict[str, object] | None:
    """Parse a structured `__SKYDIVE_EVENT__ {...}` line emitted by `main.py`."""
    if not line or not line.startswith(EVENT_PREFIX):
        return None
    raw = line[len(EVENT_PREFIX) :].strip()
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def clamp_bar_position(
    x: int,
    y: int,
    w: int,
    h: int,
    screen_w: int,
    screen_h: int,
    margin: int = 8,
) -> tuple[int, int]:
    """Keep the floating bar cleanly inside visible monitor bounds."""
    max_x = max(margin, screen_w - w - margin)
    max_y = max(margin, screen_h - h - margin)
    return max(margin, min(max_x, int(x))), max(margin, min(max_y, int(y)))


def apply_capture_exclusion(hwnd: int) -> bool:
    """Hide `hwnd` from Windows 11 screen captures while keeping it interactive."""
    if sys.platform != "win32" or not hwnd:
        return False
    try:
        user32 = ctypes.windll.user32
        user32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
        user32.SetWindowDisplayAffinity.restype = wintypes.BOOL
        return bool(user32.SetWindowDisplayAffinity(wintypes.HWND(hwnd), WDA_EXCLUDEFROMCAPTURE))
    except (AttributeError, OSError):
        return False


def _check_colab_health(timeout_sec: float = 0.6) -> bool:
    try:
        with urllib.request.urlopen(COLAB_HEALTH_URL, timeout=timeout_sec) as resp:
            return resp.status == 200
    except Exception:
        return False


def _run_bar_gui(*, self_test: bool = False) -> int:
    enable_dpi_awareness()
    from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, QTimer, Signal
    from PySide6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPen, QPolygonF
    from PySide6.QtWidgets import (
        QApplication,
        QComboBox,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QMessageBox,
        QPushButton,
        QVBoxLayout,
        QWidget,
    )

    app = QApplication(["local-skydive-bar"])
    app.setFont(QFont("Segoe UI", 9))

    BAR_STYLE = """
    #barRoot {
        background-color: rgba(15, 23, 42, 240);
        border: 1px solid rgba(255, 255, 255, 42);
        border-radius: 14px;
    }
    QLineEdit#taskInput {
        background-color: #1E293B;
        color: #F8FAFC;
        border: 1px solid rgba(255, 255, 255, 36);
        border-radius: 8px;
        padding: 5px 10px;
        font-size: 12px;
        selection-background-color: #0EA5E9;
    }
    QLineEdit#taskInput:focus {
        border: 1px solid #0EA5E9;
    }
    QComboBox {
        background-color: #1E293B;
        color: #F8FAFC;
        border: 1px solid rgba(255, 255, 255, 32);
        border-radius: 7px;
        padding: 4px 8px;
        font-size: 11px;
    }
    QComboBox::drop-down {
        border: none;
        width: 16px;
    }
    QComboBox QAbstractItemView {
        background-color: #0F172A;
        color: #F8FAFC;
        border: 1px solid rgba(255, 255, 255, 40);
        selection-background-color: #0EA5E9;
    }
    QPushButton {
        background-color: #1E293B;
        color: #E2E8F0;
        border: 1px solid rgba(255, 255, 255, 32);
        border-radius: 7px;
        padding: 4px 10px;
        font-size: 11px;
        font-weight: 600;
    }
    QPushButton:hover {
        background-color: #334155;
    }
    QPushButton#runBtn {
        background-color: #0EA5E9;
        color: #FFFFFF;
        border: none;
    }
    QPushButton#runBtn:hover {
        background-color: #0284C7;
    }
    QPushButton#runBtn[running="true"] {
        background-color: #EF4444;
    }
    QPushButton#runBtn[running="true"]:hover {
        background-color: #DC2626;
    }
    QPushButton#voiceBtn[active="true"] {
        background-color: #0EA5E9;
        color: #FFFFFF;
        border: none;
    }
    QPushButton#colabBtn[active="true"] {
        background-color: #16A34A;
        color: #FFFFFF;
        border: none;
    }
    QPushButton#approveBtn {
        background-color: #16A34A;
        color: #FFFFFF;
        border: none;
    }
    QPushButton#denyBtn {
        background-color: #EF4444;
        color: #FFFFFF;
        border: none;
    }
    QPushButton#closeBtn {
        background-color: transparent;
        border: none;
        color: #94A3B8;
        font-size: 14px;
        padding: 2px 6px;
    }
    QPushButton#closeBtn:hover {
        color: #F8FAFC;
        background-color: rgba(239, 68, 68, 120);
    }
    QLabel#statusLabel {
        color: #CBD5E1;
        font-size: 11px;
        padding: 0 2px;
    }
    QLabel#riskLabel {
        color: #FCA5A5;
        font-size: 11px;
        font-weight: 600;
    }
    """

    class _SkydiveIconButton(QWidget):
        """Original vector geometric compass/chevron icon with live status dot."""

        clicked = Signal()

        def __init__(self, parent: QWidget | None = None) -> None:
            super().__init__(parent)
            self.setFixedSize(34, 34)
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            self._dot_color = QColor("#22C55E")
            self._press_pos: QPoint | None = None
            self._dragging = False

        def set_dot_color(self, hex_color: str) -> None:
            self._dot_color = QColor(hex_color)
            self.update()

        def mousePressEvent(self, event: QMouseEvent) -> None:
            if event.button() == Qt.MouseButton.LeftButton:
                self._press_pos = event.globalPosition().toPoint()
                self._dragging = False
                win = self.window()
                if isinstance(win, _SkydiveBar):
                    win._begin_drag(self._press_pos)
            event.accept()

        def mouseMoveEvent(self, event: QMouseEvent) -> None:
            if self._press_pos is not None:
                delta = event.globalPosition().toPoint() - self._press_pos
                if delta.manhattanLength() > 4:
                    self._dragging = True
                    win = self.window()
                    if isinstance(win, _SkydiveBar):
                        win._update_drag(event.globalPosition().toPoint())
            event.accept()

        def mouseReleaseEvent(self, event: QMouseEvent) -> None:
            if event.button() == Qt.MouseButton.LeftButton:
                if not self._dragging:
                    self.clicked.emit()
                self._press_pos = None
                self._dragging = False
            event.accept()

        def paintEvent(self, _: object) -> None:
            p = QPainter(self)
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            # Outer slate badge ring
            p.setBrush(QColor("#1E293B"))
            p.setPen(QPen(QColor(255, 255, 255, 48), 1.0))
            p.drawRoundedRect(QRectF(1.5, 1.5, 31.0, 31.0), 9.0, 9.0)

            # Original minimal downward chevron-wing emblem (sky-blue)
            wing = QPolygonF(
                [
                    QPointF(9.0, 12.0),
                    QPointF(17.0, 22.0),
                    QPointF(25.0, 12.0),
                    QPointF(21.5, 12.0),
                    QPointF(17.0, 17.6),
                    QPointF(12.5, 12.0),
                ]
            )
            p.setBrush(QColor("#0EA5E9"))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawPolygon(wing)

            # Live status dot (bottom-right)
            p.setBrush(self._dot_color)
            p.setPen(QPen(QColor("#0F172A"), 1.5))
            p.drawEllipse(QPointF(27.5, 27.5), 4.0, 4.0)
            p.end()

    class _SkydiveBar(QWidget):
        agent_event = Signal(dict)
        agent_exited = Signal(int)
        colab_health_changed = Signal(bool)
        colab_log = Signal(str)

        def __init__(self) -> None:
            super().__init__(None)
            self.setWindowTitle("local-skydive Bar")
            self.setWindowFlags(
                Qt.WindowType.FramelessWindowHint
                | Qt.WindowType.WindowStaysOnTopHint
                | Qt.WindowType.Tool
            )
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
            self.setStyleSheet(BAR_STYLE)

            self._collapsed = False
            self._drag_origin: QPoint | None = None
            self._win_origin: QPoint | None = None
            self._agent_proc: subprocess.Popen[str] | None = None
            self._colab_proc: subprocess.Popen[str] | None = None
            self._colab_owned = False
            self._colab_online = False
            self._voice_on = False
            self._pending_risk = False

            outer = QVBoxLayout(self)
            outer.setContentsMargins(0, 0, 0, 0)

            self._root = QWidget()
            self._root.setObjectName("barRoot")
            outer.addWidget(self._root)

            root_layout = QVBoxLayout(self._root)
            root_layout.setContentsMargins(8, 6, 8, 6)
            root_layout.setSpacing(6)

            # Top row: icon + input + controls
            top_row = QHBoxLayout()
            top_row.setContentsMargins(0, 0, 0, 0)
            top_row.setSpacing(6)

            self._icon = _SkydiveIconButton()
            self._icon.setToolTip("Click to collapse/expand • Drag to move")
            self._icon.clicked.connect(self._toggle_collapse)
            top_row.addWidget(self._icon)

            self._controls_wrap = QWidget()
            c_layout = QHBoxLayout(self._controls_wrap)
            c_layout.setContentsMargins(0, 0, 0, 0)
            c_layout.setSpacing(6)

            self._input = QLineEdit()
            self._input.setObjectName("taskInput")
            self._input.setPlaceholderText("Ask local-skydive to guide or act...")
            self._input.setMinimumWidth(230)
            self._input.returnPressed.connect(self._on_enter)
            c_layout.addWidget(self._input, stretch=1)

            self._mode_combo = QComboBox()
            self._mode_combo.addItem("Guide", "guide")
            self._mode_combo.addItem("Auto", "execute")
            self._mode_combo.addItem("Dry", "dry_run")
            self._mode_combo.setToolTip("Guide = overlay only • Auto = live control • Dry = preview")
            c_layout.addWidget(self._mode_combo)

            self._backend_combo = QComboBox()
            self._backend_combo.addItem("Local (2B)", "local")
            self._backend_combo.addItem("Colab (8B)", "colab")
            self._backend_combo.addItem(".env", "env")
            self._backend_combo.setToolTip("Switch model backend without editing .env")
            self._backend_combo.currentIndexChanged.connect(self._sync_colab_btn_visibility)
            c_layout.addWidget(self._backend_combo)

            self._colab_btn = QPushButton("Start Colab")
            self._colab_btn.setObjectName("colabBtn")
            self._colab_btn.setProperty("active", False)
            self._colab_btn.setToolTip("Start/stop the zero-tunnel Colab Pro T4 MCP proxy")
            self._colab_btn.clicked.connect(self._on_colab_clicked)
            c_layout.addWidget(self._colab_btn)

            self._voice_btn = QPushButton("Voice")
            self._voice_btn.setObjectName("voiceBtn")
            self._voice_btn.setProperty("active", False)
            self._voice_btn.clicked.connect(self._toggle_voice)
            c_layout.addWidget(self._voice_btn)

            self._run_btn = QPushButton("Run")
            self._run_btn.setObjectName("runBtn")
            self._run_btn.setProperty("running", False)
            self._run_btn.setMinimumWidth(52)
            self._run_btn.clicked.connect(self._on_run_or_stop)
            c_layout.addWidget(self._run_btn)

            self._close_btn = QPushButton("×")
            self._close_btn.setObjectName("closeBtn")
            self._close_btn.setToolTip("Close floating bar")
            self._close_btn.clicked.connect(self._on_close_clicked)
            c_layout.addWidget(self._close_btn)

            top_row.addWidget(self._controls_wrap, stretch=1)
            root_layout.addLayout(top_row)

            # Expandable lower status / risk-approval drawer
            self._drawer = QWidget()
            d_layout = QHBoxLayout(self._drawer)
            d_layout.setContentsMargins(4, 0, 4, 2)
            d_layout.setSpacing(8)

            self._status_label = QLabel("")
            self._status_label.setObjectName("statusLabel")
            d_layout.addWidget(self._status_label, stretch=1)

            self._approve_btn = QPushButton("Approve")
            self._approve_btn.setObjectName("approveBtn")
            self._approve_btn.clicked.connect(lambda: self._send_confirm(True))
            self._approve_btn.hide()
            d_layout.addWidget(self._approve_btn)

            self._deny_btn = QPushButton("Deny")
            self._deny_btn.setObjectName("denyBtn")
            self._deny_btn.clicked.connect(lambda: self._send_confirm(False))
            self._deny_btn.hide()
            d_layout.addWidget(self._deny_btn)

            self._drawer.hide()
            root_layout.addWidget(self._drawer)

            # Wire signals
            self.agent_event.connect(self._handle_agent_event)
            self.agent_exited.connect(self._handle_agent_exit)
            self.colab_health_changed.connect(self._update_colab_ui)
            self.colab_log.connect(self._show_status)

            # Refresh voice tooltip cleanly
            missing_voice = check_voice_dependencies()
            if missing_voice:
                self._voice_btn.setToolTip(
                    "Missing voice deps (" + ", ".join(missing_voice) + "); install requirements-voice.txt"
                )
            else:
                self._voice_btn.setToolTip("Toggle local CPU voice steering (--voice)")

            self._sync_colab_btn_visibility()
            self._resize_and_anchor()

            # Lightweight health check timer for Colab proxy
            self._health_timer = QTimer(self)
            self._health_timer.timeout.connect(self._poll_colab_health)
            self._health_timer.start(4000)
            self._poll_colab_health()

        def _begin_drag(self, global_pt: QPoint) -> None:
            self._drag_origin = global_pt
            self._win_origin = self.pos()

        def _update_drag(self, global_pt: QPoint) -> None:
            if self._drag_origin is None or self._win_origin is None:
                return
            screen = app.primaryScreen()
            geo = screen.geometry() if screen is not None else None
            target = self._win_origin + (global_pt - self._drag_origin)
            if geo is not None:
                nx, ny = clamp_bar_position(
                    target.x(), target.y(), self.width(), self.height(), geo.width(), geo.height()
                )
                self.move(geo.x() + nx, geo.y() + ny)
            else:
                self.move(target)

        def mousePressEvent(self, event: QMouseEvent) -> None:
            if event.button() == Qt.MouseButton.LeftButton:
                self._begin_drag(event.globalPosition().toPoint())
            super().mousePressEvent(event)

        def mouseMoveEvent(self, event: QMouseEvent) -> None:
            if event.buttons() & Qt.MouseButton.LeftButton:
                self._update_drag(event.globalPosition().toPoint())
            super().mouseMoveEvent(event)

        def _resize_and_anchor(self, *, recenter: bool = True) -> None:
            if self._collapsed:
                self._controls_wrap.hide()
                self._drawer.hide()
                self.setFixedSize(50, 46)
            else:
                self._controls_wrap.show()
                drawer_h = 30 if self._drawer.isVisible() else 0
                self.setFixedSize(780, 48 + drawer_h)
            if recenter:
                screen = app.primaryScreen()
                if screen is not None:
                    geo = screen.geometry()
                    x = geo.x() + (geo.width() - self.width()) // 2
                    y = geo.y() + 14
                    self.move(x, y)

        def _toggle_collapse(self) -> None:
            self._collapsed = not self._collapsed
            self._resize_and_anchor(recenter=False)
            screen = app.primaryScreen()
            if screen is not None:
                geo = screen.geometry()
                nx, ny = clamp_bar_position(
                    self.x() - geo.x(), self.y() - geo.y(),
                    self.width(), self.height(), geo.width(), geo.height(),
                )
                self.move(geo.x() + nx, geo.y() + ny)

        def _sync_colab_btn_visibility(self) -> None:
            is_colab = self._backend_combo.currentData() == "colab"
            self._colab_btn.setVisible(is_colab)

        def _show_status(self, text: str, *, risky: bool = False) -> None:
            if self._collapsed:
                return
            self._status_label.setObjectName("riskLabel" if risky else "statusLabel")
            self._status_label.setText(text)
            self._status_label.style().unpolish(self._status_label)
            self._status_label.style().polish(self._status_label)
            self._drawer.show()
            self._resize_and_anchor(recenter=False)

        def _hide_risk_buttons(self) -> None:
            self._pending_risk = False
            self._approve_btn.hide()
            self._deny_btn.hide()

        def _is_running(self) -> bool:
            return self._agent_proc is not None and self._agent_proc.poll() is None

        def _set_running_ui(self, running: bool) -> None:
            self._run_btn.setText("Stop" if running else "Run")
            self._run_btn.setProperty("running", running)
            self._run_btn.style().unpolish(self._run_btn)
            self._run_btn.style().polish(self._run_btn)
            if running:
                self._input.setPlaceholderText("Type steering instruction & press Enter...")
                mode = self._mode_combo.currentData()
                self._icon.set_dot_color("#F59E0B" if mode == "execute" else "#0EA5E9")
            else:
                self._input.setPlaceholderText("Ask local-skydive to guide or act...")
                self._icon.set_dot_color("#22C55E")
                self._hide_risk_buttons()

        def _toggle_voice(self) -> None:
            missing = check_voice_dependencies()
            if missing and not self._voice_on:
                self._show_status(
                    f"Install optional voice deps first: uv pip install -r requirements-voice.txt",
                    risky=True,
                )
                return
            self._voice_on = not self._voice_on
            self._voice_btn.setProperty("active", self._voice_on)
            self._voice_btn.style().unpolish(self._voice_btn)
            self._voice_btn.style().polish(self._voice_btn)
            self._show_status("Voice steering ON (CPU int8)." if self._voice_on else "Voice steering OFF.")

        def _on_enter(self) -> None:
            text = self._input.text().strip()
            if not text:
                return
            if self._is_running():
                self._send_ipc({"cmd": "steer", "text": text})
                self._input.clear()
                self._show_status(f"Steered: {text}")
            else:
                self._start_agent(text)

        def _on_run_or_stop(self) -> None:
            if self._is_running():
                self._send_ipc({"cmd": "stop"})
                self._show_status("Stopping...")
            else:
                text = self._input.text().strip()
                if not text:
                    self._input.setFocus()
                    self._show_status("Enter a task first.")
                    return
                self._start_agent(text)

        def _send_ipc(self, payload: dict[str, object]) -> None:
            proc = self._agent_proc
            if proc is None or proc.poll() is not None or proc.stdin is None:
                return
            try:
                proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
                proc.stdin.flush()
            except OSError:
                pass

        def _send_confirm(self, approved: bool) -> None:
            self._send_ipc({"cmd": "confirm", "approved": approved})
            self._hide_risk_buttons()
            self._show_status("Approved — continuing." if approved else "Denied — action skipped.")

        def _start_agent(self, task: str) -> None:
            mode = str(self._mode_combo.currentData())
            preset = str(self._backend_combo.currentData())
            if preset == "colab" and not self._colab_online:
                self._show_status("Colab proxy is offline — click 'Start Colab' first.", risky=True)
                return

            cmd = [sys.executable, str(MAIN_SCRIPT), "--task", task, "--stdin-steering"]
            if mode == "guide":
                cmd.append("--guide")
            elif mode == "execute":
                cmd.append("--execute")
            else:
                cmd.append("--dry-run")
            if self._voice_on:
                cmd.append("--voice")

            env = build_backend_env(preset)
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            proc = subprocess.Popen(
                cmd,
                cwd=str(PROJECT_ROOT),
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=creationflags,
            )
            self._agent_proc = proc
            self._input.clear()
            self._set_running_ui(True)
            self._show_status(f"Starting ({mode}, {preset})...")

            def _reader() -> None:
                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    ev = parse_skydive_event(raw_line.strip())
                    if ev is not None:
                        self.agent_event.emit(ev)
                rc = proc.wait()
                self.agent_exited.emit(rc)

            threading.Thread(target=_reader, daemon=True).start()

        def _handle_agent_event(self, ev: dict[str, Any]) -> None:
            kind = ev.get("event")
            if kind == "step":
                self._show_status(
                    f"Step {ev.get('step')}/{ev.get('max_steps')}: observing {ev.get('window') or 'screen'}..."
                )
            elif kind == "plan":
                self._show_status(
                    f"Step {ev.get('step')} ({ev.get('latency_ms')} ms): {ev.get('brief')} — {ev.get('reason')}",
                    risky=bool(ev.get("risky")),
                )
            elif kind == "risk_prompt":
                reasons = "; ".join(str(r) for r in (ev.get("reasons") or []))
                self._pending_risk = True
                self._approve_btn.show()
                self._deny_btn.show()
                self._icon.set_dot_color("#EF4444")
                self._show_status(f"Approve? {ev.get('description')} [{reasons}]", risky=True)
            elif kind == "executed":
                self._hide_risk_buttons()
                self._show_status(f"Executed: {ev.get('outcome')}")
            elif kind == "guide":
                self._show_status(f"Guide: {ev.get('brief')} — {ev.get('reason')}")
            elif kind == "done":
                self._hide_risk_buttons()
                self._show_status(f"Done: {ev.get('summary')}")
            elif kind == "abort":
                self._hide_risk_buttons()
                self._show_status(f"Stopped: {ev.get('reason')}", risky=True)
            elif kind == "error":
                self._show_status(f"Error: {ev.get('message')}", risky=True)

        def _handle_agent_exit(self, rc: int) -> None:
            self._agent_proc = None
            self._set_running_ui(False)
            if rc not in {0, 130}:
                self._show_status(f"Agent exited with code {rc}.", risky=True)

        def _poll_colab_health(self) -> None:
            def _check() -> None:
                ok = _check_colab_health()
                self.colab_health_changed.emit(ok)

            threading.Thread(target=_check, daemon=True).start()

        def _update_colab_ui(self, online: bool) -> None:
            self._colab_online = online
            self._colab_btn.setText("Stop Colab" if online else "Start Colab")
            self._colab_btn.setProperty("active", online)
            self._colab_btn.style().unpolish(self._colab_btn)
            self._colab_btn.style().polish(self._colab_btn)

        def _on_colab_clicked(self) -> None:
            if self._colab_online or (self._colab_proc is not None and self._colab_proc.poll() is None):
                self._stop_colab()
            else:
                self._start_colab()

        def _start_colab(self) -> None:
            self._colab_btn.setEnabled(False)
            self._colab_btn.setText("Starting...")
            self._show_status("Provisioning Colab Pro T4 (qwen3-vl:8b)...")
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            proc = subprocess.Popen(
                [sys.executable, str(COLAB_PROXY_SCRIPT), "--setup", "--serve"],
                cwd=str(PROJECT_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=creationflags,
            )
            self._colab_proc = proc
            self._colab_owned = True

            def _watch() -> None:
                assert proc.stdout is not None
                for line in proc.stdout:
                    clean = line.strip()
                    if clean.startswith("[colab") or "READY" in clean or "Error" in clean:
                        self.colab_log.emit(clean)
                proc.wait()
                self._poll_colab_health()

            threading.Thread(target=_watch, daemon=True).start()
            QTimer.singleShot(2500, lambda: self._colab_btn.setEnabled(True))

        def _stop_colab(self) -> None:
            if self._colab_proc is not None and self._colab_proc.poll() is None:
                self._colab_proc.terminate()
                self._colab_proc = None
            self._colab_owned = False
            self._show_status("Shutting down Colab runtime to stop CU burn...")

            def _shutdown() -> None:
                creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                subprocess.run(
                    [sys.executable, str(COLAB_PROXY_SCRIPT), "--shutdown", "--yes"],
                    cwd=str(PROJECT_ROOT),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=creationflags,
                )
                self.colab_log.emit("Colab runtime shut down (0 CU burn).")
                self._poll_colab_health()

            threading.Thread(target=_shutdown, daemon=True).start()

        def _on_close_clicked(self) -> None:
            if self._is_running():
                self._send_ipc({"cmd": "stop"})
                if self._agent_proc is not None:
                    self._agent_proc.terminate()
            if self._colab_owned or (self._colab_proc is not None and self._colab_proc.poll() is None):
                ans = QMessageBox.question(
                    self,
                    "Shut down Colab runtime?",
                    "This bar started a Colab Pro GPU runtime.\nShut it down now to stop Compute Unit burn?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.Yes,
                )
                if ans == QMessageBox.StandardButton.Yes:
                    if self._colab_proc is not None and self._colab_proc.poll() is None:
                        self._colab_proc.terminate()
                        self._colab_proc = None
                    self._colab_owned = False
                    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                    try:
                        subprocess.run(
                            [sys.executable, str(COLAB_PROXY_SCRIPT), "--shutdown", "--yes"],
                            cwd=str(PROJECT_ROOT),
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=45,
                            creationflags=creationflags,
                        )
                    except subprocess.TimeoutExpired:
                        pass
            self.close()
            app.quit()

    bar = _SkydiveBar()
    bar.show()
    hwnd = int(bar.winId())
    excluded = apply_capture_exclusion(hwnd)

    if self_test:
        def _finish_self_test() -> None:
            sys.stdout.write(
                json.dumps({"hwnd": hwnd, "exclude_from_capture": excluded}) + "\n"
            )
            sys.stdout.flush()
            bar.close()
            app.quit()

        QTimer.singleShot(250, _finish_self_test)

    return int(app.exec())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="skydive-bar",
        description="Compact Skydive-style floating top bar for local-skydive.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Verify Win32 HWND creation and WDA_EXCLUDEFROMCAPTURE, print JSON, and exit.",
    )
    args = parser.parse_args(argv)
    return _run_bar_gui(self_test=bool(args.self_test))


if __name__ == "__main__":
    raise SystemExit(main())
