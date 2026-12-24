"""Phase 3: Frameless, always-on-top, click-through PySide6 overlay (Skydive HUD).

Win32 guarantees:
- Extended style flags `WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW`
  ensure mouse clicks pass straight through, keyboard focus is never stolen, and the overlay
  stays out of Alt-Tab.
- `SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)` hides the overlay from Windows 11
  screenshots (`mss`) so the agent never sees its own arrows, boxes, or status bar.

Visual design:
- Calm slate-ink status pill anchored cleanly above the Windows taskbar (`bottom - 72px`) so
  high-contrast text stays legible over light and dark desktops alike.
- Distinct semantic accents: sky-blue (`GUIDE`), amber (`AUTO`), emerald (`TEST`), red (`RISK`).
- Always displays `Esc ×2 to stop` during live guided/autonomous runs.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import json
import queue
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from capture import CoordinateMapper, enable_dpi_awareness
from ui_tree import UIElement

OverlayMode = Literal["idle", "guide", "auto", "test"]

# Win32 constants
GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000
CLICK_THROUGH_EX_STYLE = (
    WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW
)

WDA_EXCLUDEFROMCAPTURE = 0x00000011
HWND_TOPMOST = wintypes.HWND(-1)
SWP_NOACTIVATE = 0x0010
SWP_SHOWWINDOW = 0x0040

# Semantic palette tokens (RGBA tuples)
HUD_SURFACE = (15, 23, 42, 230)       # Slate-ink translucent bar
HUD_BORDER = (255, 255, 255, 58)      # Subtle crisp edge
HUD_TEXT = (248, 250, 252, 255)       # High-contrast off-white
HUD_MUTED = (203, 213, 225, 255)      # Secondary hint text
HUD_CHIP_BG = (30, 41, 59, 255)       # Keyboard hint chip

ACCENT_GUIDE = (14, 165, 233)         # Sky blue (Guide-Only)
ACCENT_AUTO = (245, 158, 11)          # Amber (Auto-Control)
ACCENT_RISK = (239, 68, 68)           # Red (Confirmation / Risk)
ACCENT_TEST = (34, 197, 94)           # Emerald (--test-overlay)


def build_win32_ex_style(existing_style: int) -> int:
    """Merge click-through + no-activate + tool-window flags into an existing style."""
    return int(existing_style) | CLICK_THROUGH_EX_STYLE


def physical_to_logical_point(
    px: int,
    py: int,
    origin_x: int,
    origin_y: int,
    dpr: float = 1.0,
) -> tuple[float, float]:
    """Convert a physical desktop pixel into overlay-local Qt logical coordinates."""
    scale = dpr if dpr > 0 else 1.0
    return (px - origin_x) / scale, (py - origin_y) / scale


def physical_to_logical_rect(
    left: int,
    top: int,
    right: int,
    bottom: int,
    origin_x: int,
    origin_y: int,
    dpr: float = 1.0,
) -> tuple[float, float, float, float]:
    """Convert a physical `(left, top, right, bottom)` rect into `(x, y, w, h)` logical units."""
    scale = dpr if dpr > 0 else 1.0
    x = (left - origin_x) / scale
    y = (top - origin_y) / scale
    w = max(1.0, (right - left) / scale)
    h = max(1.0, (bottom - top) / scale)
    return x, y, w, h


def clamp_callout_pos(
    target_x: float,
    target_y: float,
    target_w: float,
    target_h: float,
    label_w: float,
    label_h: float,
    canvas_w: float,
    canvas_h: float,
    margin: float = 10.0,
) -> tuple[float, float]:
    """Place a target callout label above/below/beside the target without clipping off-screen."""
    x = max(margin, min(canvas_w - label_w - margin, target_x))
    # Prefer above the target; fall back below if too close to top edge.
    above_y = target_y - label_h - 10.0
    if above_y >= margin:
        y = above_y
    else:
        below_y = target_y + target_h + 10.0
        y = min(canvas_h - label_h - margin - 72.0, below_y)
    return x, max(margin, y)


def apply_win32_overlay_flags(
    hwnd: int,
    *,
    origin_x: int | None = None,
    origin_y: int | None = None,
    phys_width: int | None = None,
    phys_height: int | None = None,
) -> OverlayWindowInfo:
    """Apply click-through styles, topmost bounds, and screenshot exclusion on Windows."""
    if sys.platform != "win32" or not hwnd:
        return OverlayWindowInfo(
            hwnd=hwnd,
            click_through_applied=False,
            exclude_from_capture=False,
            ex_style=0,
        )

    user32 = ctypes.windll.user32
    hwnd_val = wintypes.HWND(hwnd)

    # Use 64-bit safe Get/SetWindowLongPtrW.
    user32.GetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.GetWindowLongPtrW.restype = ctypes.c_ssize_t
    user32.SetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
    user32.SetWindowLongPtrW.restype = ctypes.c_ssize_t

    ex_style = 0
    click_through_ok = False
    try:
        current = int(user32.GetWindowLongPtrW(hwnd_val, GWL_EXSTYLE))
        desired = build_win32_ex_style(current)
        user32.SetWindowLongPtrW(hwnd_val, GWL_EXSTYLE, desired)
        updated = int(user32.GetWindowLongPtrW(hwnd_val, GWL_EXSTYLE))
        ex_style = updated
        click_through_ok = (updated & CLICK_THROUGH_EX_STYLE) == CLICK_THROUGH_EX_STYLE
    except (AttributeError, OSError):
        click_through_ok = False

    if (
        origin_x is not None
        and origin_y is not None
        and phys_width is not None
        and phys_height is not None
    ):
        try:
            user32.SetWindowPos.argtypes = [
                wintypes.HWND,
                wintypes.HWND,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                wintypes.UINT,
            ]
            user32.SetWindowPos.restype = wintypes.BOOL
            user32.SetWindowPos(
                hwnd_val,
                HWND_TOPMOST,
                int(origin_x),
                int(origin_y),
                int(phys_width),
                int(phys_height),
                SWP_NOACTIVATE | SWP_SHOWWINDOW,
            )
        except (AttributeError, OSError):
            pass

    excluded = False
    try:
        user32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
        user32.SetWindowDisplayAffinity.restype = wintypes.BOOL
        excluded = bool(user32.SetWindowDisplayAffinity(hwnd_val, WDA_EXCLUDEFROMCAPTURE))
    except (AttributeError, OSError):
        excluded = False

    return OverlayWindowInfo(
        hwnd=hwnd,
        click_through_applied=click_through_ok,
        exclude_from_capture=excluded,
        ex_style=ex_style,
    )


@dataclass(frozen=True)
class OverlayWindowInfo:
    """Diagnostic status returned after configuring Win32 overlay attributes."""

    hwnd: int
    click_through_applied: bool
    exclude_from_capture: bool
    ex_style: int


@dataclass(frozen=True)
class TargetBox:
    """Physical desktop target rectangle or center point to highlight."""

    left: int
    top: int
    right: int
    bottom: int
    label: str = ""
    element_id: int | None = None
    is_point: bool = False

    @classmethod
    def from_element(cls, elem: UIElement) -> TargetBox:
        return cls(
            left=elem.left,
            top=elem.top,
            right=elem.right,
            bottom=elem.bottom,
            label=elem.display_label(),
            element_id=elem.element_id,
            is_point=False,
        )

    @classmethod
    def from_point(cls, px: int, py: int, radius: int = 20, label: str = "") -> TargetBox:
        return cls(
            left=px - radius,
            top=py - radius,
            right=px + radius,
            bottom=py + radius,
            label=label,
            element_id=None,
            is_point=True,
        )


@dataclass
class OverlayState:
    """Immutable snapshot of what the overlay canvas currently renders."""

    mode: OverlayMode = "idle"
    status_text: str = ""
    detail_text: str = ""
    risky: bool = False
    target: TargetBox | None = None
    elements: tuple[UIElement, ...] = field(default_factory=tuple)
    pulse_phase: float = 0.0
    show_stop_hint: bool = True


def _accent_for_state(state: OverlayState) -> tuple[int, int, int]:
    if state.risky:
        return ACCENT_RISK
    if state.mode == "guide":
        return ACCENT_GUIDE
    if state.mode == "auto":
        return ACCENT_AUTO
    if state.mode == "test":
        return ACCENT_TEST
    return ACCENT_GUIDE


def _mode_badge_text(state: OverlayState) -> str:
    if state.risky:
        return "RISK"
    return {
        "guide": "GUIDE",
        "auto": "AUTO",
        "test": "TEST",
        "idle": "READY",
    }.get(state.mode, "READY")


def _truncate(text: str, max_len: int = 96) -> str:
    clean = " ".join((text or "").split())
    return clean if len(clean) <= max_len else clean[: max_len - 3] + "..."


def _state_to_dict(state: OverlayState) -> dict[str, object]:
    target_dict = None
    if state.target is not None:
        t = state.target
        target_dict = {
            "left": t.left,
            "top": t.top,
            "right": t.right,
            "bottom": t.bottom,
            "label": t.label,
            "element_id": t.element_id,
            "is_point": t.is_point,
        }
    return {
        "mode": state.mode,
        "status_text": state.status_text,
        "detail_text": state.detail_text,
        "risky": state.risky,
        "target": target_dict,
        "elements": [
            {
                "element_id": e.element_id,
                "name": e.name,
                "control_type": e.control_type,
                "left": e.left,
                "top": e.top,
                "right": e.right,
                "bottom": e.bottom,
                "automation_id": e.automation_id,
            }
            for e in state.elements
        ],
        "show_stop_hint": state.show_stop_hint,
    }


def _state_from_dict(data: dict[str, object]) -> OverlayState:
    target = None
    raw_target = data.get("target")
    if isinstance(raw_target, dict):
        target = TargetBox(
            left=int(raw_target["left"]),
            top=int(raw_target["top"]),
            right=int(raw_target["right"]),
            bottom=int(raw_target["bottom"]),
            label=str(raw_target.get("label", "")),
            element_id=int(raw_target["element_id"]) if raw_target.get("element_id") is not None else None,
            is_point=bool(raw_target.get("is_point", False)),
        )
    elems: list[UIElement] = []
    raw_elems = data.get("elements")
    if isinstance(raw_elems, list):
        for item in raw_elems:
            if isinstance(item, dict):
                elems.append(
                    UIElement(
                        element_id=int(item["element_id"]),
                        name=str(item.get("name", "")),
                        control_type=str(item.get("control_type", "")),
                        left=int(item["left"]),
                        top=int(item["top"]),
                        right=int(item["right"]),
                        bottom=int(item["bottom"]),
                        automation_id=str(item.get("automation_id", "")),
                    )
                )
    mode = str(data.get("mode", "idle"))
    if mode not in {"idle", "guide", "auto", "test"}:
        mode = "idle"
    return OverlayState(
        mode=mode,  # type: ignore[arg-type]
        status_text=str(data.get("status_text", "")),
        detail_text=str(data.get("detail_text", "")),
        risky=bool(data.get("risky", False)),
        target=target,
        elements=tuple(elems),
        show_stop_hint=bool(data.get("show_stop_hint", True)),
    )


class OverlayController:
    """Thread-safe controller owning a PySide6 overlay subprocess.

    Running Qt inside its own subprocess keeps `QApplication` on the main thread
    of its OS process — preventing Windows exit crashes (`0xC0000005`) and COM
    apartment conflicts with `uiautomation` or `pynput`.
    """

    def __init__(self, mapper: CoordinateMapper) -> None:
        self.mapper = mapper
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        self.window_info: OverlayWindowInfo | None = None
        self.startup_error: str | None = None

    def start(self, timeout_sec: float = 10.0) -> OverlayWindowInfo:
        """Launch the overlay subprocess and wait until Win32 flags are applied."""
        if self._proc is not None and self._proc.poll() is None:
            return self.window_info or OverlayWindowInfo(0, False, False, 0)

        script = str(Path(__file__).resolve())
        cmd = [
            sys.executable,
            script,
            "--worker",
            str(self.mapper.origin_x),
            str(self.mapper.origin_y),
            str(self.mapper.phys_width),
            str(self.mapper.phys_height),
        ]
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            creationflags=creationflags,
        )
        self._proc = proc

        ready_box: list[str] = []

        def _read_ready() -> None:
            if proc.stdout is not None:
                ready_box.append(proc.stdout.readline())

        reader = threading.Thread(target=_read_ready, daemon=True)
        reader.start()
        reader.join(timeout=timeout_sec)

        if reader.is_alive():
            self.stop()
            raise TimeoutError("Timed out starting PySide6 overlay subprocess.")

        line = ready_box[0].strip() if ready_box else ""
        if not line:
            stderr_text = proc.stderr.read().strip() if proc.stderr is not None else ""
            self.stop()
            raise RuntimeError(f"Overlay subprocess failed to start: {stderr_text or 'no output'}")

        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            self.stop()
            raise RuntimeError(f"Overlay subprocess returned invalid handshake: {line!r}") from exc

        if payload.get("error"):
            self.startup_error = str(payload["error"])
            self.stop()
            raise RuntimeError(f"Overlay failed to start: {self.startup_error}")

        self.window_info = OverlayWindowInfo(
            hwnd=int(payload.get("hwnd", 0)),
            click_through_applied=bool(payload.get("click_through_applied", False)),
            exclude_from_capture=bool(payload.get("exclude_from_capture", False)),
            ex_style=int(payload.get("ex_style", 0)),
        )
        return self.window_info

    def _send(self, message: dict[str, object]) -> None:
        with self._lock:
            proc = self._proc
            if proc is None or proc.poll() is not None or proc.stdin is None:
                return
            try:
                proc.stdin.write(json.dumps(message, ensure_ascii=False) + "\n")
                proc.stdin.flush()
            except OSError:
                pass

    def stop(self, timeout_sec: float = 2.0) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin is not None and proc.poll() is None:
                proc.stdin.write('{"cmd":"quit"}\n')
                proc.stdin.flush()
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass

    def __enter__(self) -> OverlayController:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()

    def set_state(self, state: OverlayState) -> None:
        self._send({"cmd": "state", "state": _state_to_dict(state)})

    def show_guide(
        self,
        *,
        status_text: str,
        detail_text: str = "",
        target: TargetBox | None = None,
        risky: bool = False,
    ) -> None:
        self.set_state(
            OverlayState(
                mode="guide",
                status_text=status_text,
                detail_text=detail_text,
                risky=risky,
                target=target,
                show_stop_hint=True,
            )
        )

    def show_auto(
        self,
        *,
        status_text: str,
        detail_text: str = "",
        target: TargetBox | None = None,
        risky: bool = False,
    ) -> None:
        self.set_state(
            OverlayState(
                mode="auto",
                status_text=status_text,
                detail_text=detail_text,
                risky=risky,
                target=target,
                show_stop_hint=True,
            )
        )

    def show_elements(
        self,
        elements: tuple[UIElement, ...] | list[UIElement],
        *,
        status_text: str,
        detail_text: str = "",
    ) -> None:
        self.set_state(
            OverlayState(
                mode="test",
                status_text=status_text,
                detail_text=detail_text,
                elements=tuple(elements),
                show_stop_hint=True,
            )
        )

    def clear(self, *, status_text: str = "") -> None:
        self.set_state(OverlayState(mode="idle", status_text=status_text, show_stop_hint=True))


def _run_overlay_worker(origin_x: int, origin_y: int, phys_width: int, phys_height: int) -> int:
    """Main-thread Qt overlay worker process communicating over stdin/stdout JSON lines."""
    try:
        enable_dpi_awareness()
        from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
        from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPen, QPolygonF
        from PySide6.QtWidgets import QApplication, QWidget
    except BaseException as exc:
        sys.stdout.write(json.dumps({"error": str(exc)}) + "\n")
        sys.stdout.flush()
        return 1

    cmd_queue: queue.SimpleQueue[dict[str, object] | None] = queue.SimpleQueue()

    def _stdin_reader() -> None:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
                if isinstance(msg, dict):
                    cmd_queue.put(msg)
            except json.JSONDecodeError:
                continue
        # EOF on stdin means parent exited -> shut down cleanly.
        cmd_queue.put({"cmd": "quit"})

    reader = threading.Thread(target=_stdin_reader, daemon=True)
    reader.start()

    app = QApplication(["local-skydive-overlay"])

    class _OverlayCanvas(QWidget):
        def __init__(self) -> None:
            super().__init__(None)
            self._state = OverlayState()
            self._font_badge = QFont("Segoe UI", 9, QFont.Weight.Bold)
            self._font_status = QFont("Segoe UI", 10, QFont.Weight.DemiBold)
            self._font_detail = QFont("Segoe UI", 9, QFont.Weight.Normal)
            self._font_mono = QFont("Consolas", 8, QFont.Weight.DemiBold)
            self._font_id = QFont("Segoe UI", 8, QFont.Weight.Bold)

            self.setWindowFlags(
                Qt.WindowType.FramelessWindowHint
                | Qt.WindowType.WindowStaysOnTopHint
                | Qt.WindowType.Tool
                | Qt.WindowType.WindowDoesNotAcceptFocus
            )
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
            self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
            self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
            self.setGeometry(0, 0, phys_width, phys_height)

        def _poll_commands(self) -> None:
            changed = False
            while True:
                try:
                    msg = cmd_queue.get_nowait()
                except queue.Empty:
                    break
                if msg is None or msg.get("cmd") == "quit":
                    poll_timer.stop()
                    pulse_timer.stop()
                    self.close()
                    app.quit()
                    return
                if msg.get("cmd") == "state" and isinstance(msg.get("state"), dict):
                    self._state = _state_from_dict(msg["state"])  # type: ignore[arg-type]
                    changed = True
            if changed:
                self.update()

        def _pulse_tick(self) -> None:
            if self._state.target is not None:
                self._state.pulse_phase = (self._state.pulse_phase + 0.14) % 1.0
                self.update()

        def _paint_test_elements(self, p: QPainter, dpr: float) -> None:
            cr, cg, cb = ACCENT_TEST
            pen = QPen(QColor(cr, cg, cb, 225), 2.0)
            p.setPen(pen)
            p.setFont(self._font_id)
            fm = QFontMetricsF(self._font_id)
            canvas_w = float(self.width())
            canvas_h = float(self.height())

            for elem in self._state.elements:
                x, y, w, h = physical_to_logical_rect(
                    elem.left, elem.top, elem.right, elem.bottom, origin_x, origin_y, dpr
                )
                p.setBrush(QColor(cr, cg, cb, 26))
                p.setPen(pen)
                p.drawRoundedRect(QRectF(x, y, w, h), 4.0, 4.0)

                tag = str(elem.element_id)
                tw = fm.horizontalAdvance(tag) + 10.0
                th = max(16.0, fm.height() + 2.0)
                bx = max(2.0, min(canvas_w - tw - 2.0, x))
                by = max(2.0, min(canvas_h - th - 2.0, y - th if y >= th + 2 else y))
                p.setBrush(QColor(cr, cg, cb, 240))
                p.setPen(QPen(QColor(255, 255, 255, 235), 1.0))
                p.drawRoundedRect(QRectF(bx, by, tw, th), 3.0, 3.0)
                p.setPen(QColor(255, 255, 255, 255))
                p.drawText(QRectF(bx, by, tw, th), Qt.AlignmentFlag.AlignCenter, tag)

        def _paint_target(self, p: QPainter, dpr: float) -> None:
            target = self._state.target
            if target is None:
                return
            ar, ag, ab = _accent_for_state(self._state)
            x, y, w, h = physical_to_logical_rect(
                target.left, target.top, target.right, target.bottom, origin_x, origin_y, dpr
            )
            cx, cy = x + w / 2.0, y + h / 2.0

            pulse = self._state.pulse_phase
            halo_expand = 4.0 + pulse * 14.0
            halo_alpha = int((1.0 - pulse) * 140)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(ar, ag, ab, halo_alpha), 2.0))
            if target.is_point:
                r = (w / 2.0) + halo_expand
                p.drawEllipse(QPointF(cx, cy), r, r)
                p.setBrush(QColor(ar, ag, ab, 42))
                p.setPen(QPen(QColor(ar, ag, ab, 245), 3.0))
                p.drawEllipse(QPointF(cx, cy), w / 2.0, h / 2.0)
                p.setBrush(QColor(255, 255, 255, 255))
                p.setPen(QPen(QColor(ar, ag, ab, 255), 2.0))
                p.drawEllipse(QPointF(cx, cy), 4.0, 4.0)
            else:
                p.drawRoundedRect(
                    QRectF(x - halo_expand, y - halo_expand, w + halo_expand * 2, h + halo_expand * 2),
                    8.0,
                    8.0,
                )
                p.setBrush(QColor(ar, ag, ab, 34))
                p.setPen(QPen(QColor(ar, ag, ab, 250), 3.0))
                p.drawRoundedRect(QRectF(x, y, w, h), 5.0, 5.0)

            label = _truncate(
                f"[{target.element_id}] {target.label}" if target.element_id else target.label,
                max_len=64,
            )
            if not label:
                return
            p.setFont(self._font_detail)
            fm = QFontMetricsF(self._font_detail)
            lw = min(440.0, fm.horizontalAdvance(label) + 22.0)
            lh = 26.0
            lx, ly = clamp_callout_pos(x, y, w, h, lw, lh, float(self.width()), float(self.height()))

            p.setBrush(QColor(*HUD_SURFACE))
            p.setPen(QPen(QColor(ar, ag, ab, 230), 1.5))
            p.drawRoundedRect(QRectF(lx, ly, lw, lh), 6.0, 6.0)
            p.setPen(QColor(*HUD_TEXT))
            p.drawText(
                QRectF(lx + 10.0, ly, lw - 20.0, lh),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                label,
            )

            if ly + lh <= y:
                tip_x = max(lx + 10.0, min(lx + lw - 10.0, cx))
                tri = QPolygonF(
                    [
                        QPointF(tip_x - 6.0, ly + lh),
                        QPointF(tip_x + 6.0, ly + lh),
                        QPointF(tip_x, ly + lh + 7.0),
                    ]
                )
                p.setBrush(QColor(ar, ag, ab, 235))
                p.setPen(Qt.PenStyle.NoPen)
                p.drawPolygon(tri)

        def _paint_status_pill(self, p: QPainter) -> None:
            state = self._state
            if state.mode == "idle" and not state.status_text:
                return

            badge = _mode_badge_text(state)
            ar, ag, ab = _accent_for_state(state)
            status = _truncate(state.status_text or "Ready", 78)
            detail = _truncate(state.detail_text, 92)
            stop_text = "Esc x2 to stop"

            fm_badge = QFontMetricsF(self._font_badge)
            fm_status = QFontMetricsF(self._font_status)
            fm_detail = QFontMetricsF(self._font_detail)
            fm_mono = QFontMetricsF(self._font_mono)

            badge_w = fm_badge.horizontalAdvance(badge) + 18.0
            stop_w = fm_mono.horizontalAdvance(stop_text) + 16.0 if state.show_stop_hint else 0.0
            text_w = max(fm_status.horizontalAdvance(status), fm_detail.horizontalAdvance(detail) if detail else 0.0)
            text_w = min(560.0, max(160.0, text_w))

            pad_x = 14.0
            gap = 12.0
            pill_w = pad_x + badge_w + gap + text_w + (gap + stop_w if stop_w else 0.0) + pad_x
            pill_w = min(float(self.width()) - 24.0, pill_w)
            pill_h = 52.0 if detail else 38.0
            px = (float(self.width()) - pill_w) / 2.0
            py = float(self.height()) - pill_h - 62.0

            p.setBrush(QColor(*HUD_SURFACE))
            p.setPen(QPen(QColor(*HUD_BORDER), 1.0))
            p.drawRoundedRect(QRectF(px, py, pill_w, pill_h), 12.0, 12.0)

            badge_h = 22.0
            bx = px + pad_x
            by = py + (pill_h - badge_h) / 2.0
            p.setBrush(QColor(ar, ag, ab, 245))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawRoundedRect(QRectF(bx, by, badge_w, badge_h), 6.0, 6.0)
            p.setFont(self._font_badge)
            p.setPen(QColor(255, 255, 255, 255))
            p.drawText(QRectF(bx, by, badge_w, badge_h), Qt.AlignmentFlag.AlignCenter, badge)

            tx = bx + badge_w + gap
            tw = pill_w - pad_x * 2 - badge_w - gap - (gap + stop_w if stop_w else 0.0)
            p.setFont(self._font_status)
            p.setPen(QColor(*HUD_TEXT))
            if detail:
                p.drawText(
                    QRectF(tx, py + 7.0, tw, 20.0),
                    Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                    status,
                )
                p.setFont(self._font_detail)
                p.setPen(QColor(*HUD_MUTED))
                p.drawText(
                    QRectF(tx, py + 26.0, tw, 18.0),
                    Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                    detail,
                )
            else:
                p.drawText(
                    QRectF(tx, py, tw, pill_h),
                    Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                    status,
                )

            if stop_w:
                sx = px + pill_w - pad_x - stop_w
                sy = py + (pill_h - 22.0) / 2.0
                p.setBrush(QColor(*HUD_CHIP_BG))
                p.setPen(QPen(QColor(255, 255, 255, 42), 1.0))
                p.drawRoundedRect(QRectF(sx, sy, stop_w, 22.0), 5.0, 5.0)
                p.setFont(self._font_mono)
                p.setPen(QColor(*HUD_MUTED))
                p.drawText(QRectF(sx, sy, stop_w, 22.0), Qt.AlignmentFlag.AlignCenter, stop_text)

        def paintEvent(self, _: object) -> None:
            p = QPainter(self)
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            dpr = float(self.devicePixelRatioF() or 1.0)
            try:
                if self._state.elements:
                    self._paint_test_elements(p, dpr)
                if self._state.target is not None:
                    self._paint_target(p, dpr)
                self._paint_status_pill(p)
            finally:
                p.end()

    canvas = _OverlayCanvas()
    canvas.show()
    hwnd = int(canvas.winId())
    info = apply_win32_overlay_flags(
        hwnd,
        origin_x=origin_x,
        origin_y=origin_y,
        phys_width=phys_width,
        phys_height=phys_height,
    )

    poll_timer = QTimer(canvas)
    poll_timer.timeout.connect(canvas._poll_commands)
    poll_timer.start(30)

    pulse_timer = QTimer(canvas)
    pulse_timer.timeout.connect(canvas._pulse_tick)
    pulse_timer.start(50)

    sys.stdout.write(
        json.dumps(
            {
                "hwnd": info.hwnd,
                "click_through_applied": info.click_through_applied,
                "exclude_from_capture": info.exclude_from_capture,
                "ex_style": info.ex_style,
            }
        )
        + "\n"
    )
    sys.stdout.flush()
    return int(app.exec())


if __name__ == "__main__" and len(sys.argv) == 6 and sys.argv[1] == "--worker":
    raise SystemExit(
        _run_overlay_worker(
            int(sys.argv[2]),
            int(sys.argv[3]),
            int(sys.argv[4]),
            int(sys.argv[5]),
        )
    )
