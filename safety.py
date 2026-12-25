"""Safety layers for local-skydive: kill switch, corner failsafe, and confirmation gates.

Defense-in-depth design:
1. Global double-`Esc` kill switch (`pynput` listener) with key-repeat debouncing.
2. Mouse-corner failsafe checking physical cursor position against monitor corners.
3. Sensitive active-window detector (passwords, logins, payments, UAC) — used both
   *before* sending screenshots to remote APIs and *before* acting.
4. Mandatory `[y/N]` fail-closed confirmation gate for terminal commands, deletion,
   sending/posting messages, and sensitive screens.
"""

from __future__ import annotations

import ctypes
import re
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from pynput import keyboard

from brain import AgentAction

# Windows virtual screen metrics
_SM_XVIRTUALSCREEN = 76
_SM_YVIRTUALSCREEN = 77
_SM_CXVIRTUALSCREEN = 78
_SM_CYVIRTUALSCREEN = 79


class _POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


def get_cursor_position() -> tuple[int, int] | None:
    """Return physical cursor position `(x, y)` on Windows, or None if unavailable."""
    if sys.platform != "win32":
        return None
    pt = _POINT()
    try:
        if ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
            return int(pt.x), int(pt.y)
    except (AttributeError, OSError):
        pass
    return None


def get_virtual_screen_rect() -> tuple[int, int, int, int] | None:
    """Return `(left, top, width, height)` of the Windows virtual desktop."""
    if sys.platform != "win32":
        return None
    try:
        user32 = ctypes.windll.user32
        return (
            int(user32.GetSystemMetrics(_SM_XVIRTUALSCREEN)),
            int(user32.GetSystemMetrics(_SM_YVIRTUALSCREEN)),
            int(user32.GetSystemMetrics(_SM_CXVIRTUALSCREEN)),
            int(user32.GetSystemMetrics(_SM_CYVIRTUALSCREEN)),
        )
    except (AttributeError, OSError):
        return None


def get_active_window_title() -> str:
    """Return the title of the current foreground window (empty string on failure)."""
    if sys.platform != "win32":
        return ""
    try:
        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return ""
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return ""
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        return buf.value.strip()
    except (AttributeError, OSError):
        return ""


def point_in_corner(
    x: int,
    y: int,
    left: int,
    top: int,
    width: int,
    height: int,
    margin_px: int = 4,
) -> bool:
    """Return True if `(x, y)` sits inside any of the 4 bounding-box corners."""
    if width <= 0 or height <= 0:
        return False
    margin = max(0, margin_px)
    right = left + width - 1
    bottom = top + height - 1
    near_left = x <= left + margin
    near_right = x >= right - margin
    near_top = y <= top + margin
    near_bottom = y >= bottom - margin
    return (near_left or near_right) and (near_top or near_bottom)


class KillSwitch:
    """Global double-`Esc` emergency stop using a daemon `pynput` keyboard listener."""

    def __init__(self, window_sec: float = 0.5) -> None:
        self.window_sec = window_sec
        self.stop_event = threading.Event()
        self._lock = threading.Lock()
        self._last_esc_time: float | None = None
        self._esc_is_down = False
        self._listener: keyboard.Listener | None = None

    @property
    def triggered(self) -> bool:
        return self.stop_event.is_set()

    def reset(self) -> None:
        with self._lock:
            self._last_esc_time = None
            self._esc_is_down = False
            self.stop_event.clear()

    def record_escape(self, timestamp: float | None = None) -> bool:
        """Register one distinct `Esc` press. Returns True when double-Esc triggers."""
        now = time.monotonic() if timestamp is None else timestamp
        with self._lock:
            if self._last_esc_time is not None and (now - self._last_esc_time) <= self.window_sec:
                self.stop_event.set()
                return True
            self._last_esc_time = now
            return False

    def _on_press(self, key: object) -> None:
        if key == keyboard.Key.esc:
            # Ignore OS key-repeat events while the user holds Esc down.
            with self._lock:
                if self._esc_is_down:
                    return
                self._esc_is_down = True
            self.record_escape()

    def _on_release(self, key: object) -> None:
        if key == keyboard.Key.esc:
            with self._lock:
                self._esc_is_down = False

    def start(self) -> None:
        if self._listener is not None:
            return
        listener = keyboard.Listener(on_press=self._on_press, on_release=self._on_release)
        listener.daemon = True
        listener.start()
        self._listener = listener

    def stop(self) -> None:
        listener = self._listener
        self._listener = None
        if listener is not None:
            listener.stop()

    def __enter__(self) -> KillSwitch:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()


# --- Risk classification rules ---

_SENSITIVE_WINDOW_RE = re.compile(
    r"\b("
    r"1password|bitwarden|keepass|lastpass|dashlane|"
    r"password|passkey|credential|sign[\s-]*in|log[\s-]*in|login|"
    r"2fa|mfa|authenticator|verification code|one[- ]time password|otp|"
    r"checkout|payment|billing|credit card|debit card|card number|"
    r"paypal|stripe|netbanking|upi|bank|wallet|"
    r"user account control"
    r")\b|\badministrator:",
    re.IGNORECASE,
)

_TERMINAL_WINDOW_RE = re.compile(
    r"(powershell|windows terminal|command prompt|\bcmd\.exe\b|git bash|\bwsl\b|ubuntu|anaconda prompt|terminal)",
    re.IGNORECASE,
)

_TERMINAL_COMMAND_RE = re.compile(
    r"("
    r"\b(cmd|powershell|pwsh|bash|wsl)(\.exe)?\b|"
    r"\b(curl|wget|irm|iwr|iex|invoke-expression|invoke-webrequest|start-process)\b|"
    r"\b(winget|choco|scoop|pip|pip3|uv|npm|npx)\s+(install|uninstall|run)\b|"
    r"\b(reg\s+(add|delete|import)|netsh|sc\s+delete|taskkill|shutdown|restart-computer|bcdedit)\b"
    r")",
    re.IGNORECASE,
)

_DESTRUCTIVE_TEXT_RE = re.compile(
    r"("
    r"\b(rm|del|erase)\s+|\b(rmdir|rd|remove-item|clear-recyclebin|diskpart)\b|"
    r"\bformat\s+[a-z]:|"
    r"\bshutil\.rmtree\b|\bos\.remove\b|\bunlink\b|"
    r"\bgit\s+(reset\s+--hard|clean\s+-[a-z]*f|push\s+--force)\b|"
    r"\b(drop\s+(table|database)|delete\s+from|truncate\s+table)\b"
    r")",
    re.IGNORECASE,
)

_SENSITIVE_INTENT_RE = re.compile(
    r"\b("
    r"send\s+(?:the\s+)?(?:email|mail|message|reply|dm|text|chat)|"
    r"submit\s+(?:the\s+)?(?:form|order|application|payment)|"
    r"place\s+order|confirm\s+purchase|buy\s+now|pay\s+now|transfer\s+money|"
    r"publish\s+(?:post|video|comment|article)|"
    r"delete\s+(?:the\s+)?(?:file|folder|directory|repo|account|email)|"
    r"permanently\s+delete|empty\s+recycle\s+bin|"
    r"enter\s+(?:the\s+)?(?:password|otp|pin|card|cvv)"
    r")\b",
    re.IGNORECASE,
)

_RISKY_HOTKEYS: dict[frozenset[str], str] = {
    frozenset({"win", "r"}): "Opens Run dialog (Win+R)",
    frozenset({"windows", "r"}): "Opens Run dialog (Win+R)",
    frozenset({"super", "r"}): "Opens Run dialog (Win+R)",
    frozenset({"win", "x"}): "Opens Quick Link / Admin menu (Win+X)",
    frozenset({"shift", "delete"}): "Permanent file deletion (Shift+Delete)",
    frozenset({"shift", "del"}): "Permanent file deletion (Shift+Delete)",
    frozenset({"ctrl", "enter"}): "Common send/submit shortcut (Ctrl+Enter)",
    frozenset({"alt", "s"}): "Common send shortcut (Alt+S)",
}


_RISKY_TARGET_LABEL_RE = re.compile(
    r"\b("
    r"send|send now|delete|permanently delete|empty recycle bin|"
    r"submit|submit order|place order|confirm purchase|buy now|pay|pay now|"
    r"checkout|publish|uninstall|format drive|reset pc"
    r")\b",
    re.IGNORECASE,
)


def is_sensitive_window(window_title: str) -> bool:
    """Return True if the foreground window title hints at credentials or payments."""
    return bool(window_title and _SENSITIVE_WINDOW_RE.search(window_title))


@dataclass(frozen=True)
class RiskAssessment:
    """Result of evaluating a planned action and active window before execution."""

    reasons: list[str] = field(default_factory=list)
    sensitive_window: bool = False

    @property
    def is_risky(self) -> bool:
        return bool(self.reasons)


def _normalize_key_name(key: str) -> str:
    k = key.strip().lower()
    aliases = {
        "control": "ctrl",
        "cmd": "win",
        "command": "win",
        "meta": "win",
        "winleft": "win",
        "winright": "win",
        "return": "enter",
        "escape": "esc",
    }
    return aliases.get(k, k)


def assess_risk(
    action: AgentAction,
    window_title: str = "",
    target_label: str = "",
) -> RiskAssessment:
    """Inspect a planned action, active window, and clicked UI label for high-risk side effects."""
    reasons: list[str] = []
    sensitive = is_sensitive_window(window_title)

    if sensitive and action.action not in {"wait", "done"}:
        reasons.append(f"Active window looks sensitive ({window_title!r})")

    if target_label and action.action in {"click_id", "click_xy", "double_click"}:
        label_match = _RISKY_TARGET_LABEL_RE.search(target_label)
        if label_match:
            reasons.append(f"Target control label looks risky ({target_label!r})")

    if action.action == "hotkey" and action.keys:
        key_set = frozenset(_normalize_key_name(k) for k in action.keys)
        if key_set in _RISKY_HOTKEYS:
            reasons.append(_RISKY_HOTKEYS[key_set])
        if key_set == frozenset({"delete"}) or key_set == frozenset({"del"}):
            reasons.append("Delete key pressed (may delete selected items)")

    if action.action == "type_text" and action.text:
        if window_title and _TERMINAL_WINDOW_RE.search(window_title):
            reasons.append(f"Typing into a terminal window ({window_title!r})")
        if _TERMINAL_COMMAND_RE.search(action.text):
            reasons.append("Text resembles a shell/system command")
        if _DESTRUCTIVE_TEXT_RE.search(action.text):
            reasons.append("Text resembles a destructive delete/overwrite command")

    if action.action not in {"wait", "done"}:
        combined = " ".join(part for part in (action.reason, action.text or "") if part)
        match = _SENSITIVE_INTENT_RE.search(combined)
        if match:
            reasons.append(f"Action intent flagged ({match.group(0)!r})")

    # Deduplicate while preserving order
    unique_reasons = list(dict.fromkeys(reasons))
    return RiskAssessment(reasons=unique_reasons, sensitive_window=sensitive)


def cursor_moved_beyond(
    anchor: tuple[int, int],
    current: tuple[int, int],
    threshold_px: int,
) -> bool:
    """Return True when cursor moved further than `threshold_px` Euclidean pixels from `anchor`."""
    if threshold_px <= 0:
        return False
    dx = current[0] - anchor[0]
    dy = current[1] - anchor[1]
    return (dx * dx + dy * dy) > (threshold_px * threshold_px)


def confirm_action(
    assessment: RiskAssessment,
    description: str,
    *,
    input_fn: Callable[[str], str] = input,
) -> bool:
    """Fail-closed console confirmation gate requiring explicit `y` or `yes`."""
    print("\n" + "=" * 68)
    print("SAFETY GATE — CONFIRMATION REQUIRED")
    print(f"Planned: {description}")
    for reason in assessment.reasons:
        print(f"  - {reason}")
    print("=" * 68)
    try:
        answer = input_fn("Approve this action? [y/N]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    return answer in {"y", "yes"}


class SafetyGuard:
    """Coordinates kill switch, failsafe corner check, and confirmation gates."""

    def __init__(
        self,
        *,
        double_esc_window_sec: float = 0.5,
        failsafe_corner_px: int = 4,
        pause_on_sensitive_window: bool = True,
    ) -> None:
        self.kill_switch = KillSwitch(window_sec=double_esc_window_sec)
        self.failsafe_corner_px = failsafe_corner_px
        self.pause_on_sensitive_window = pause_on_sensitive_window

    def start(self) -> None:
        self.kill_switch.start()

    def stop(self) -> None:
        self.kill_switch.stop()

    def __enter__(self) -> SafetyGuard:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()

    def check_abort_reason(self) -> str | None:
        """Return an abort reason if kill switch or corner failsafe is active."""
        if self.kill_switch.triggered:
            return "Double-Esc kill switch triggered."
        cursor = get_cursor_position()
        rect = get_virtual_screen_rect()
        if cursor is not None and rect is not None:
            left, top, width, height = rect
            if point_in_corner(
                cursor[0],
                cursor[1],
                left,
                top,
                width,
                height,
                margin_px=self.failsafe_corner_px,
            ):
                return f"Mouse-corner failsafe triggered at {cursor}."
        return None

    def sleep_interruptible(self, seconds: float) -> bool:
        """Wait `seconds`, returning True early if double-Esc was pressed."""
        if seconds <= 0:
            return self.kill_switch.triggered
        return self.kill_switch.stop_event.wait(timeout=seconds)

    def confirm_remote_capture(
        self,
        window_title: str,
        *,
        input_fn: Callable[[str], str] = input,
    ) -> bool:
        """Pause before sending a sensitive-looking window to a remote API."""
        if not self.pause_on_sensitive_window or not is_sensitive_window(window_title):
            return True
        assessment = RiskAssessment(
            reasons=[
                f"Foreground window looks sensitive ({window_title!r})",
                "About to send screenshot to a remote API endpoint",
            ],
            sensitive_window=True,
        )
        return confirm_action(
            assessment,
            "Capture and send current screenshot to configured remote backend",
            input_fn=input_fn,
        )
