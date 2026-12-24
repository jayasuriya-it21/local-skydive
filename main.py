"""Entry point for local-skydive Phase 1: Observe -> Plan -> Act loop.

Safe by default:
- `--dry-run` is ON unless `--execute` is explicitly passed.
- Every run logs structured JSONL events to `logs/` (never API keys or raw images).
- Double-`Esc` or moving the mouse to any screen corner stops execution immediately.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Enable per-monitor DPI awareness BEFORE importing `pyautogui`, which otherwise
# calls legacy `SetProcessDPIAware()` at import time on Windows.
from capture import CaptureFrame, ScreenCapturer, enable_dpi_awareness

enable_dpi_awareness()

import pyautogui

from brain import ActionValidationError, AgentAction, VisionBrain
from config import AgentConfig, load_config, mask_secret
from overlay import OverlayController, TargetBox
from safety import SafetyGuard, assess_risk, confirm_action, get_active_window_title
from ui_tree import UIElement, UITreeSnapshot, draw_som_overlay, extract_ui_tree

# Keep PyAutoGUI's built-in corner failsafe enabled as belt-and-suspenders defense.
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.05

_KEY_ALIASES = {
    "control": "ctrl",
    "cmd": "win",
    "command": "win",
    "meta": "win",
    "windows": "win",
    "super": "win",
    "return": "enter",
    "escape": "esc",
    "del": "delete",
}


class RunLogger:
    """Appends structured JSONL step records into a gitignored run log."""

    def __init__(self, log_dir: Path) -> None:
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = self.log_dir / f"run_{stamp}.jsonl"

    def write(self, event: dict[str, Any]) -> None:
        payload = {"ts": datetime.now(timezone.utc).isoformat(), **event}
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _normalize_hotkey(keys: list[str]) -> list[str]:
    return [_KEY_ALIASES.get(k.strip().lower(), k.strip().lower()) for k in keys]


def _resolve_target(
    action: AgentAction,
    frame: CaptureFrame,
    snapshot: UITreeSnapshot | None,
) -> tuple[tuple[int, int] | None, UIElement | None]:
    """Resolve physical click coordinates and optional UIElement for pointer actions."""
    if action.action == "click_id":
        if snapshot is None or action.element_id is None:
            return None, None
        elem = snapshot.get(action.element_id)
        if elem is None:
            return None, None
        return elem.center, elem
    if action.x is None or action.y is None:
        return None, None
    return frame.mapper.to_physical(action.x, action.y, clamp=True), None


def execute_action(
    action: AgentAction,
    frame: CaptureFrame,
    guard: SafetyGuard,
    *,
    snapshot: UITreeSnapshot | None = None,
) -> str:
    """Execute one approved action using PyAutoGUI (only called in `--execute` mode)."""
    abort_reason = guard.check_abort_reason()
    if abort_reason:
        raise InterruptedError(abort_reason)

    if action.action == "click_id":
        point, elem = _resolve_target(action, frame, snapshot)
        if point is None or elem is None:
            raise ValueError(f"Unknown UI element_id={action.element_id}.")
        px, py = point
        pyautogui.moveTo(px, py, duration=0.12)
        pyautogui.click(px, py, button=action.button)
        return f"clicked [{elem.element_id}] {elem.display_label()} at ({px}, {py}) [{action.button}]"

    if action.action in {"click_xy", "double_click"}:
        point, _ = _resolve_target(action, frame, snapshot)
        if point is None:
            raise ValueError(f"{action.action} missing coordinates.")
        px, py = point
        pyautogui.moveTo(px, py, duration=0.12)
        if action.action == "click_xy":
            pyautogui.click(px, py, button=action.button)
            return f"clicked ({px}, {py}) [{action.button}]"
        pyautogui.doubleClick(px, py, button=action.button)
        return f"double-clicked ({px}, {py}) [{action.button}]"

    if action.action == "type_text":
        text = action.text or ""
        if not text.isascii():
            print(
                "  [warn] Non-ASCII characters detected; PyAutoGUI typewrite supports ASCII only."
            )
        pyautogui.write(text, interval=0.015)
        if action.press_enter:
            pyautogui.press("enter")
        return f"typed {len(text)} char(s)" + (" + Enter" if action.press_enter else "")

    if action.action == "hotkey":
        keys = _normalize_hotkey(action.keys or [])
        pyautogui.hotkey(*keys)
        return f"pressed hotkey {'+'.join(keys)}"

    if action.action == "scroll":
        amount = int(action.scroll_amount or 0)
        point, _ = _resolve_target(action, frame, snapshot)
        if point is not None:
            pyautogui.moveTo(point[0], point[1], duration=0.08)
            pyautogui.scroll(amount, x=point[0], y=point[1])
            return f"scrolled {amount} at ({point[0]}, {point[1]})"
        pyautogui.scroll(amount)
        return f"scrolled {amount}"

    if action.action == "wait":
        duration = float(action.wait_seconds or 0.5)
        interrupted = guard.sleep_interruptible(duration)
        if interrupted:
            raise InterruptedError("Double-Esc kill switch triggered during wait.")
        return f"waited {duration:.1f}s"

    return "no-op"


def _build_target_box(
    action: AgentAction,
    phys_point: tuple[int, int] | None,
    target_elem: UIElement | None,
) -> TargetBox | None:
    if target_elem is not None:
        return TargetBox.from_element(target_elem)
    if phys_point is not None and action.action in {"click_xy", "double_click", "scroll"}:
        return TargetBox.from_point(phys_point[0], phys_point[1], radius=22, label=action.format_brief())
    return None


def print_environment_info(config: AgentConfig, capturer: ScreenCapturer) -> None:
    """Print display DPI, coordinate scaling, and masked backend metadata."""
    display = capturer.describe_display()
    print("=== local-skydive Environment Check ===")
    print(f"Backend URL   : {config.model_base_url or '<unset>'}")
    print(f"Backend Local : {config.is_local_backend}")
    print(f"Model Name    : {config.model_name or '<unset>'}")
    print(f"API Key       : {mask_secret(config.api_key)}")
    print(f"DPI Status    : {display['dpi_status']} ({display['system_dpi']} DPI / {display['scale_percent']}%)")
    print(
        f"Monitor {display['monitor_index']}/{display['monitor_count']}   : "
        f"{display['physical_width']}x{display['physical_height']} "
        f"at ({display['origin_x']}, {display['origin_y']})"
    )
    print(
        f"VLM Input     : {display['scaled_width']}x{display['scaled_height']} "
        f"(scale {display['scale_factor_x']}x, {display['scale_factor_y']}y)"
    )
    print(f"UI Automation : {config.use_ui_automation} (max {config.ui_max_elements} elements, SoM={config.ui_draw_som_badges})")
    print(f"Overlay HUD   : {config.use_overlay} (guide={config.guide_display_sec}s, auto_flash={config.auto_flash_sec}s)")
    print(f"Voice Default : optional via --voice ({config.voice_model_size}, {config.voice_device}/{config.voice_compute_type})")
    print(f"Log Directory : {config.log_dir}")
    print(f"Save Shots    : {config.save_screenshots}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="local-skydive",
        description="Safe, OpenAI-compatible Windows 11 desktop agent (Phase 1 MVP).",
    )
    parser.add_argument(
        "--task",
        type=str,
        help="Natural-language goal for the desktop agent.",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview planned actions in terminal without moving mouse or keyboard (default).",
    )
    mode_group.add_argument(
        "--guide",
        action="store_true",
        help="Guide-Only overlay mode: draw highlights/narration on screen without moving mouse or typing.",
    )
    mode_group.add_argument(
        "--execute",
        action="store_true",
        help="Auto-Control mode: flash overlay target, then perform real mouse/keyboard input.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Override MAX_STEPS from `.env`.",
    )
    parser.add_argument(
        "--save-screenshots",
        action="store_true",
        help="Save captured JPEG frames into `logs/` for calibration/debugging.",
    )
    parser.add_argument(
        "--info",
        action="store_true",
        help="Show DPI, monitor geometry, and masked `.env` config, then exit.",
    )
    parser.add_argument(
        "--no-ui-tree",
        action="store_true",
        help="Disable Phase 2 Windows UI Automation extraction for this run.",
    )
    parser.add_argument(
        "--show-ui-tree",
        action="store_true",
        help="Print extracted numbered UI elements (physical + scaled coords) and exit.",
    )
    parser.add_argument(
        "--no-overlay",
        action="store_true",
        help="Disable the PySide6 click-through overlay during --execute.",
    )
    parser.add_argument(
        "--test-overlay",
        action="store_true",
        help="Zero-API test: draw live click-through boxes around foreground UI elements.",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=6.0,
        help="Display duration for --test-overlay (default: 6.0s).",
    )
    parser.add_argument(
        "--voice",
        action="store_true",
        help="Enable optional local CPU voice steering (Silero VAD + faster-whisper).",
    )
    return parser


def run_overlay_test(
    config: AgentConfig,
    capturer: ScreenCapturer,
    *,
    duration_sec: float = 6.0,
) -> int:
    """Zero-API-call calibration drawing live click-through boxes on foreground UI elements."""
    frame = capturer.capture()
    active_window = get_active_window_title()
    snapshot = extract_ui_tree(
        frame.mapper,
        window_title=active_window,
        max_elements=config.ui_max_elements,
        max_depth=config.ui_max_depth,
        timeout_sec=config.ui_timeout_sec,
        include_taskbar=config.ui_include_taskbar,
    )

    print(
        f"=== Overlay Calibration Test: {snapshot.window_title or '<unknown>'} "
        f"({len(snapshot.elements)} element(s), {snapshot.extraction_ms:.1f} ms) ==="
    )
    for elem in snapshot.elements:
        print("  " + elem.format_debug(frame.mapper))

    overlay = OverlayController(frame.mapper)
    with SafetyGuard(
        double_esc_window_sec=config.double_esc_window_sec,
        failsafe_corner_px=config.failsafe_corner_px,
        pause_on_sensitive_window=False,
    ) as guard:
        with overlay:
            info = overlay.window_info
            if info is not None:
                print(
                    f"Win32 Flags   : hwnd={info.hwnd} | "
                    f"click_through={info.click_through_applied} | "
                    f"exclude_from_capture={info.exclude_from_capture}"
                )
            overlay.show_elements(
                snapshot.elements,
                status_text=f"Showing {len(snapshot.elements)} UI element(s) on {snapshot.window_title or 'desktop'}",
                detail_text="Clicks pass straight through. Double-Esc to close early.",
            )
            try:
                guard.sleep_interruptible(max(0.5, duration_sec))
            except KeyboardInterrupt:
                pass
    print("Overlay test closed.")
    return 0


def run_agent(
    config: AgentConfig,
    capturer: ScreenCapturer,
    brain: VisionBrain,
    *,
    task: str,
    live_execute: bool,
    max_steps: int,
    save_screenshots: bool,
    use_ui_tree: bool | None = None,
    guide_only: bool = False,
    use_overlay: bool | None = None,
    overlay_instance: OverlayController | None = None,
    enable_voice: bool = False,
    voice_instance: object | None = None,
) -> int:
    """Run the Observe -> Plan -> Act loop and return a process exit code."""
    if live_execute and guide_only:
        raise ValueError("Cannot enable both live_execute and guide_only.")

    logger = RunLogger(config.log_dir)
    history: list[str] = []
    steering_notes: list[str] = []
    ui_enabled = config.use_ui_automation if use_ui_tree is None else use_ui_tree
    want_overlay = (
        guide_only
        or (live_execute and (config.use_overlay if use_overlay is None else use_overlay))
    )

    if live_execute:
        mode_name, mode_label = "execute", "AUTO-CONTROL (overlay + real mouse/keyboard input)"
    elif guide_only:
        mode_name, mode_label = "guide", "GUIDE-ONLY (overlay annotations, NO mouse/keyboard input)"
    else:
        mode_name, mode_label = "dry_run", "DRY-RUN (terminal preview only)"

    print("=" * 68)
    print(f"local-skydive Phase 4 | Mode: {mode_label}")
    print(f"Task    : {task}")
    print(f"Backend : {config.model_name} @ {config.model_base_url}")
    print(f"UI Tree : {'ON (Set-of-Mark=' + str(config.ui_draw_som_badges) + ')' if ui_enabled else 'OFF (raw pixels)'}")
    print(f"Overlay : {'ON' if want_overlay else 'OFF'}")
    print(f"Voice   : {'ON (' + config.voice_model_size + ' ' + config.voice_device + ')' if (enable_voice or voice_instance is not None) else 'OFF'}")
    print(f"Log     : {logger.path}")
    print("Stops   : Double-press Esc OR slam mouse into any screen corner" + (" OR say 'stop'" if (enable_voice or voice_instance is not None) else ""))
    if not config.is_local_backend:
        print("Privacy : REMOTE backend — screenshots leave this PC. Stay on non-sensitive screens.")
    print("=" * 68)

    logger.write(
        {
            "event": "start",
            "mode": mode_name,
            "task": task,
            "model_name": config.model_name,
            "base_url": config.model_base_url,
            "is_local_backend": config.is_local_backend,
            "use_ui_automation": ui_enabled,
            "use_overlay": want_overlay,
            "use_voice": bool(enable_voice or voice_instance is not None),
            "max_steps": max_steps,
        }
    )

    with contextlib.ExitStack() as stack:
        guard = stack.enter_context(
            SafetyGuard(
                double_esc_window_sec=config.double_esc_window_sec,
                failsafe_corner_px=config.failsafe_corner_px,
                pause_on_sensitive_window=config.pause_on_sensitive_window,
            )
        )
        voice: Any | None = voice_instance
        if voice is None and enable_voice:
            # Lazy import so non-voice runs incur zero startup/RAM overhead.
            from voice import VoiceListener

            try:
                voice = stack.enter_context(
                    VoiceListener(
                        stop_event=guard.kill_switch.stop_event,
                        model_size=config.voice_model_size,
                        device=config.voice_device,
                        compute_type=config.voice_compute_type,
                    )
                )
            except RuntimeError as exc:
                print(f"\n[voice unavailable] {exc}\n", file=sys.stderr)
                logger.write({"event": "voice_unavailable", "error": str(exc)})
                return 2

        overlay: OverlayController | None = None
        if want_overlay:
            if overlay_instance is not None:
                overlay = overlay_instance
            else:
                init_frame = capturer.describe_display()
                from capture import CoordinateMapper

                init_mapper = CoordinateMapper(
                    origin_x=int(init_frame["origin_x"]),
                    origin_y=int(init_frame["origin_y"]),
                    phys_width=int(init_frame["physical_width"]),
                    phys_height=int(init_frame["physical_height"]),
                    scaled_width=int(init_frame["scaled_width"]),
                    scaled_height=int(init_frame["scaled_height"]),
                )
                overlay = stack.enter_context(OverlayController(init_mapper))
                if overlay.window_info is not None and not overlay.window_info.exclude_from_capture:
                    print("  [warn] SetWindowDisplayAffinity failed; overlay may appear in screenshots.")

        for step in range(1, max_steps + 1):
            if voice is not None:
                if voice.has_stop():
                    print("\n[ABORT] Voice stop command received.")
                    logger.write({"event": "abort", "step": step, "reason": "voice_stop"})
                    return 130
                new_notes = voice.drain_instructions()
                if new_notes:
                    for note in new_notes:
                        print(f"\n[VOICE] Steering instruction: {note}")
                        logger.write({"event": "voice_steering", "step": step, "text": note})
                    steering_notes.extend(new_notes)

            abort_reason = guard.check_abort_reason()
            if abort_reason:
                print(f"\n[ABORT] {abort_reason}")
                logger.write({"event": "abort", "step": step, "reason": abort_reason})
                return 130

            active_window = get_active_window_title()
            if not config.is_local_backend and not guard.confirm_remote_capture(active_window):
                print(f"\n[PAUSED] User declined sending screenshot of {active_window!r}.")
                logger.write(
                    {
                        "event": "abort",
                        "step": step,
                        "reason": "user_declined_remote_capture",
                        "window": active_window,
                    }
                )
                return 0

            frame = capturer.capture()
            snapshot: UITreeSnapshot | None = None
            prompt_frame = frame
            ui_elements_text: str | None = None

            if ui_enabled:
                snapshot = extract_ui_tree(
                    frame.mapper,
                    window_title=active_window,
                    max_elements=config.ui_max_elements,
                    max_depth=config.ui_max_depth,
                    timeout_sec=config.ui_timeout_sec,
                    include_taskbar=config.ui_include_taskbar,
                )
                if snapshot.elements:
                    ui_elements_text = snapshot.format_for_prompt(frame.mapper)
                    if config.ui_draw_som_badges:
                        prompt_frame = draw_som_overlay(
                            frame,
                            snapshot,
                            jpeg_quality=config.capture_jpeg_quality,
                        )

            if save_screenshots:
                shot_path = logger.log_dir / f"{logger.path.stem}_step{step:02d}.jpg"
                prompt_frame.save(shot_path)

            if overlay is not None:
                if guide_only:
                    overlay.show_guide(status_text=f"Step {step}/{max_steps}: Observing screen...")
                else:
                    overlay.show_auto(status_text=f"Step {step}/{max_steps}: Planning next action...")

            ui_note = (
                f" | UI={len(snapshot.elements)} ({snapshot.extraction_ms:.0f} ms"
                + (", truncated)" if snapshot.truncated else ")")
                if snapshot is not None
                else ""
            )
            print(f"\n[Step {step}/{max_steps}] Window: {active_window or '<unknown>'}{ui_note}")
            t0 = time.perf_counter()
            try:
                plan_kwargs: dict[str, Any] = {
                    "task": task,
                    "frame": prompt_frame,
                    "history": history,
                    "active_window": active_window,
                    "ui_elements_text": ui_elements_text,
                }
                if steering_notes:
                    plan_kwargs["steering_notes"] = steering_notes[-3:]
                action = brain.plan(**plan_kwargs)
            except ActionValidationError as exc:
                print(f"  [error] Invalid model action: {exc}")
                logger.write({"event": "validation_error", "step": step, "error": str(exc)})
                history.append(f"Step {step}: invalid output -> {exc}")
                continue
            except Exception as exc:
                print(f"  [fatal] Backend call failed: {exc}")
                logger.write({"event": "backend_error", "step": step, "error": str(exc)})
                return 1

            latency_ms = round((time.perf_counter() - t0) * 1000)
            phys_point, target_elem = _resolve_target(action, frame, snapshot)
            target_label = target_elem.name if target_elem is not None else ""
            risk = assess_risk(action, active_window, target_label=target_label)
            target_box = _build_target_box(action, phys_point, target_elem)

            target_desc = ""
            if target_elem is not None:
                target_desc = f" [{target_elem.display_label()}]"
            coord_info = ""
            if phys_point is not None:
                coord_info = f" -> physical=({phys_point[0]}, {phys_point[1]})"

            print(f"  Plan ({latency_ms} ms): {action.format_brief()}{target_desc}{coord_info}")
            print(f"  Reason        : {action.reason}")
            if risk.is_risky:
                print(f"  Risk Flags    : {'; '.join(risk.reasons)}")

            logger.write(
                {
                    "event": "plan",
                    "step": step,
                    "latency_ms": latency_ms,
                    "window": active_window,
                    "ui_element_count": len(snapshot.elements) if snapshot is not None else 0,
                    "action": action.model_dump(exclude_none=True),
                    "target_element": target_elem.display_label() if target_elem else None,
                    "physical_point": list(phys_point) if phys_point else None,
                    "risk_reasons": risk.reasons,
                }
            )

            if action.action == "done":
                summary = action.summary or action.reason
                print(f"\n[DONE] {summary}")
                if overlay is not None:
                    overlay.show_guide(status_text="Task complete", detail_text=summary)
                    guard.sleep_interruptible(min(1.5, config.guide_display_sec))
                logger.write({"event": "done", "step": step, "summary": action.summary})
                return 0

            if action.action == "click_id" and target_elem is None:
                if snapshot is None or not snapshot.elements:
                    msg = "No UI Automation elements available for click_id; use click_xy instead."
                else:
                    msg = (
                        f"element_id={action.element_id} not found "
                        f"(valid range: 1..{len(snapshot.elements)})."
                    )
                print(f"  [skip] {msg}")
                logger.write({"event": "invalid_element_id", "step": step, "error": msg})
                history.append(f"Step {step}: {action.format_brief()} -> skipped ({msg})")
                continue

            if guide_only:
                print("  [GUIDE] Highlighted on overlay (no mouse/keyboard input).")
                if overlay is not None:
                    status = (
                        f"Step {step}: {action.format_brief()}{target_desc}"
                        + (" (RISKY — verify manually)" if risk.is_risky else "")
                    )
                    overlay.show_guide(
                        status_text=status,
                        detail_text=action.reason,
                        target=target_box,
                        risky=risk.is_risky,
                    )
                history.append(
                    f"Step {step}: [guide] {action.format_brief()}{target_desc}{coord_info}"
                )
                if guard.sleep_interruptible(config.guide_display_sec):
                    print("\n[ABORT] Double-Esc kill switch triggered.")
                    return 130
                continue

            if not live_execute:
                print("  [DRY-RUN] Input skipped (pass --guide or --execute).")
                history.append(
                    f"Step {step}: [dry-run] {action.format_brief()}{target_desc}{coord_info}"
                )
                if guard.sleep_interruptible(config.action_delay_sec):
                    print("\n[ABORT] Double-Esc kill switch triggered.")
                    return 130
                continue

            if risk.is_risky:
                if overlay is not None:
                    overlay.show_auto(
                        status_text="Waiting for [y/N] confirmation in terminal...",
                        detail_text=f"{action.format_brief()}{target_desc} — {'; '.join(risk.reasons)}",
                        target=target_box,
                        risky=True,
                    )
                approved = confirm_action(
                    risk, f"{action.format_brief()}{target_desc}{coord_info}"
                )
                if not approved:
                    print("  [blocked] Action rejected by user.")
                    logger.write({"event": "blocked", "step": step, "reasons": risk.reasons})
                    history.append(f"Step {step}: {action.format_brief()} -> rejected by user")
                    continue

            if overlay is not None:
                overlay.show_auto(
                    status_text=f"Step {step}: {action.format_brief()}{target_desc}",
                    detail_text=action.reason,
                    target=target_box,
                    risky=False,
                )
                if guard.sleep_interruptible(config.auto_flash_sec):
                    print("\n[ABORT] Double-Esc kill switch triggered.")
                    logger.write({"event": "abort", "step": step, "reason": "double_esc_during_flash"})
                    return 130

            abort_reason = guard.check_abort_reason()
            if abort_reason:
                print(f"\n[ABORT] {abort_reason}")
                logger.write({"event": "abort", "step": step, "reason": abort_reason})
                return 130

            try:
                outcome = execute_action(action, frame, guard, snapshot=snapshot)
            except (InterruptedError, pyautogui.FailSafeException) as exc:
                print(f"\n[ABORT] {exc}")
                logger.write({"event": "abort", "step": step, "reason": str(exc)})
                return 130

            print(f"  [executed] {outcome}")
            logger.write({"event": "executed", "step": step, "outcome": outcome})
            history.append(f"Step {step}: {action.format_brief()}{target_desc} -> {outcome}")

            if guard.sleep_interruptible(config.action_delay_sec):
                print("\n[ABORT] Double-Esc kill switch triggered.")
                logger.write({"event": "abort", "step": step, "reason": "double_esc_after_step"})
                return 130

    print(f"\n[STOP] Reached max_steps={max_steps} without 'done'.")
    logger.write({"event": "max_steps", "max_steps": max_steps})
    return 0


def main(argv: list[str] | None = None) -> int:
    # Enable DPI awareness before any coordinate queries occur anywhere in the process.
    enable_dpi_awareness()

    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = load_config()
    except ValueError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 2

    capturer = ScreenCapturer(
        monitor_index=config.monitor_index,
        max_width=config.capture_max_width,
        jpeg_quality=config.capture_jpeg_quality,
    )

    if args.info:
        print_environment_info(config, capturer)
        return 0

    if args.show_ui_tree:
        frame = capturer.capture()
        active_window = get_active_window_title()
        snapshot = extract_ui_tree(
            frame.mapper,
            window_title=active_window,
            max_elements=config.ui_max_elements,
            max_depth=config.ui_max_depth,
            timeout_sec=config.ui_timeout_sec,
            include_taskbar=config.ui_include_taskbar,
        )
        print(
            f"=== UI Tree: {snapshot.window_title or '<unknown>'} "
            f"({len(snapshot.elements)} element(s) in {snapshot.extraction_ms:.1f} ms"
            f"{', truncated' if snapshot.truncated else ''}) ==="
        )
        if snapshot.elements:
            for elem in snapshot.elements:
                print(elem.format_debug(frame.mapper))
        else:
            print("(No interactive UI Automation controls detected.)")
        return 0

    if args.test_overlay:
        return run_overlay_test(config, capturer, duration_sec=args.seconds)

    if not args.task:
        parser.error("--task is required unless --info, --show-ui-tree, or --test-overlay is specified.")

    max_steps = args.max_steps if args.max_steps is not None else config.max_steps
    if max_steps < 1:
        parser.error("--max-steps must be >= 1.")

    try:
        brain = VisionBrain(config)
    except ValueError as exc:
        print(f"\n{exc}\n", file=sys.stderr)
        return 2

    return run_agent(
        config,
        capturer,
        brain,
        task=args.task,
        live_execute=bool(args.execute),
        max_steps=max_steps,
        save_screenshots=bool(args.save_screenshots or config.save_screenshots),
        use_ui_tree=False if args.no_ui_tree else None,
        guide_only=bool(args.guide),
        use_overlay=False if args.no_overlay else None,
        enable_voice=bool(args.voice),
    )


if __name__ == "__main__":
    raise SystemExit(main())
