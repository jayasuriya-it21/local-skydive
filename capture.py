"""DPI-aware Windows screenshot capture and exact coordinate mapping.

Key design choices:
- `enable_dpi_awareness()` calls `SetProcessDpiAwareness(2)` (Per-Monitor DPI Aware)
  *before* any monitor metrics or `mss` grabs run, preventing 125%/150% scaling drift.
- `CoordinateMapper` uses pixel-center scaling so `(0, 0)` maps to `(origin_x, origin_y)`
  and `(scaled_w - 1, scaled_h - 1)` maps to the bottom-right physical pixel cleanly,
  even on multi-monitor setups with negative origins.
- A fresh `mss.MSS()` context is created per capture to stay safe across threads.
"""

from __future__ import annotations

import base64
import ctypes
import io
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import mss
from PIL import Image

PROCESS_PER_MONITOR_DPI_AWARE = 2
DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
S_OK = 0
E_ACCESSDENIED = -2147024891  # 0x80070005: already set in this process

_DPI_STATUS: str | None = None


def enable_dpi_awareness() -> str:
    """Enable per-monitor DPI awareness once per process on Windows.

    Returns a short status string for diagnostics/logging.
    """
    global _DPI_STATUS
    if _DPI_STATUS is not None:
        return _DPI_STATUS

    if sys.platform != "win32":
        _DPI_STATUS = "non_windows"
        return _DPI_STATUS

    try:
        shcore = ctypes.windll.shcore
        hr = shcore.SetProcessDpiAwareness(PROCESS_PER_MONITOR_DPI_AWARE)
        if hr == S_OK:
            _DPI_STATUS = "per_monitor_v1_ok"
            return _DPI_STATUS
        if hr == E_ACCESSDENIED:
            _DPI_STATUS = "already_set"
            return _DPI_STATUS
    except (AttributeError, OSError):
        pass

    try:
        user32 = ctypes.windll.user32
        ok = user32.SetProcessDpiAwarenessContext(
            ctypes.c_void_p(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)
        )
        if ok:
            _DPI_STATUS = "per_monitor_v2_ok"
            return _DPI_STATUS
    except (AttributeError, OSError):
        pass

    try:
        ok = ctypes.windll.user32.SetProcessDPIAware()
        _DPI_STATUS = "legacy_system_ok" if ok else "failed"
    except (AttributeError, OSError):
        _DPI_STATUS = "failed"
    return _DPI_STATUS


def get_system_dpi() -> int:
    """Return system DPI (96 == 100%, 120 == 125%, 144 == 150%)."""
    if sys.platform != "win32":
        return 96
    enable_dpi_awareness()
    try:
        return int(ctypes.windll.user32.GetDpiForSystem())
    except (AttributeError, OSError):
        return 96


def compute_scaled_size(phys_width: int, phys_height: int, max_width: int) -> tuple[int, int]:
    """Compute aspect-preserving dimensions bounded by `max_width` (never upscales)."""
    if phys_width <= 0 or phys_height <= 0:
        raise ValueError(f"Physical dimensions must be positive, got ({phys_width}, {phys_height}).")
    if max_width <= 0:
        raise ValueError(f"max_width must be positive, got {max_width}.")
    if phys_width <= max_width:
        return phys_width, phys_height
    ratio = max_width / phys_width
    scaled_h = max(1, round(phys_height * ratio))
    return max_width, scaled_h


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


@dataclass(frozen=True)
class CoordinateMapper:
    """Maps coordinates between a resized VLM image and physical desktop pixels."""

    origin_x: int
    origin_y: int
    phys_width: int
    phys_height: int
    scaled_width: int
    scaled_height: int

    def __post_init__(self) -> None:
        if self.phys_width <= 0 or self.phys_height <= 0:
            raise ValueError("Physical width and height must be positive.")
        if self.scaled_width <= 0 or self.scaled_height <= 0:
            raise ValueError("Scaled width and height must be positive.")

    @property
    def scale_x(self) -> float:
        return self.phys_width / self.scaled_width

    @property
    def scale_y(self) -> float:
        return self.phys_height / self.scaled_height

    def in_scaled_bounds(self, x: int, y: int) -> bool:
        return (0 <= x < self.scaled_width) and (0 <= y < self.scaled_height)

    def in_physical_bounds(self, px: int, py: int) -> bool:
        return (
            self.origin_x <= px < self.origin_x + self.phys_width
            and self.origin_y <= py < self.origin_y + self.phys_height
        )

    def to_physical(self, x: int, y: int, *, clamp: bool = True) -> tuple[int, int]:
        """Map a scaled screenshot coordinate `(x, y)` to physical desktop pixels."""
        if not clamp and not self.in_scaled_bounds(x, y):
            raise ValueError(
                f"Scaled coordinate ({x}, {y}) is outside "
                f"[0..{self.scaled_width - 1}, 0..{self.scaled_height - 1}]."
            )
        sx = _clamp(int(x), 0, self.scaled_width - 1) if clamp else int(x)
        sy = _clamp(int(y), 0, self.scaled_height - 1) if clamp else int(y)

        # Pixel-center transform keeps edges and center aligned symmetrically.
        rel_x = round((sx + 0.5) * self.scale_x - 0.5)
        rel_y = round((sy + 0.5) * self.scale_y - 0.5)

        rel_x = _clamp(rel_x, 0, self.phys_width - 1)
        rel_y = _clamp(rel_y, 0, self.phys_height - 1)
        return self.origin_x + rel_x, self.origin_y + rel_y

    def to_scaled(self, px: int, py: int, *, clamp: bool = True) -> tuple[int, int]:
        """Map a physical desktop pixel `(px, py)` back into scaled image coordinates."""
        if not clamp and not self.in_physical_bounds(px, py):
            raise ValueError(
                f"Physical coordinate ({px}, {py}) is outside monitor bounds "
                f"[{self.origin_x}..{self.origin_x + self.phys_width - 1}, "
                f"{self.origin_y}..{self.origin_y + self.phys_height - 1}]."
            )
        rel_x = int(px) - self.origin_x
        rel_y = int(py) - self.origin_y
        if clamp:
            rel_x = _clamp(rel_x, 0, self.phys_width - 1)
            rel_y = _clamp(rel_y, 0, self.phys_height - 1)

        sx = round((rel_x + 0.5) / self.scale_x - 0.5)
        sy = round((rel_y + 0.5) / self.scale_y - 0.5)
        return (
            _clamp(sx, 0, self.scaled_width - 1),
            _clamp(sy, 0, self.scaled_height - 1),
        )


@dataclass(frozen=True)
class CaptureFrame:
    """Single captured frame paired with its exact coordinate mapper."""

    image_bytes: bytes
    mime_type: str
    mapper: CoordinateMapper
    timestamp: float

    @property
    def base64_data(self) -> str:
        return base64.b64encode(self.image_bytes).decode("ascii")

    @property
    def data_url(self) -> str:
        return f"data:{self.mime_type};base64,{self.base64_data}"

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.image_bytes)
        return path


class ScreenCapturer:
    """Captures a Windows monitor via `mss` with DPI-aware coordinate scaling."""

    def __init__(
        self,
        monitor_index: int = 1,
        max_width: int = 1280,
        jpeg_quality: int = 82,
    ) -> None:
        self.dpi_status = enable_dpi_awareness()
        self.monitor_index = monitor_index
        self.max_width = max_width
        self.jpeg_quality = jpeg_quality

    def describe_display(self) -> dict[str, object]:
        """Inspect current monitor bounds and DPI without taking a screenshot."""
        with mss.MSS() as sct:
            if self.monitor_index >= len(sct.monitors):
                raise ValueError(
                    f"MONITOR_INDEX={self.monitor_index} out of range "
                    f"(found {len(sct.monitors) - 1} monitor(s); use 0 for virtual desktop)."
                )
            mon = sct.monitors[self.monitor_index]
            scaled_w, scaled_h = compute_scaled_size(mon["width"], mon["height"], self.max_width)
            dpi = get_system_dpi()
            return {
                "dpi_status": self.dpi_status,
                "system_dpi": dpi,
                "scale_percent": round(dpi / 96 * 100),
                "monitor_index": self.monitor_index,
                "monitor_count": len(sct.monitors) - 1,
                "origin_x": mon["left"],
                "origin_y": mon["top"],
                "physical_width": mon["width"],
                "physical_height": mon["height"],
                "scaled_width": scaled_w,
                "scaled_height": scaled_h,
                "scale_factor_x": round(mon["width"] / scaled_w, 4),
                "scale_factor_y": round(mon["height"] / scaled_h, 4),
            }

    def capture(self) -> CaptureFrame:
        """Grab the configured monitor, resize cleanly, and return a CaptureFrame."""
        with mss.MSS() as sct:
            if self.monitor_index >= len(sct.monitors):
                raise ValueError(
                    f"MONITOR_INDEX={self.monitor_index} out of range "
                    f"(found {len(sct.monitors) - 1} monitor(s); use 0 for virtual desktop)."
                )
            mon = sct.monitors[self.monitor_index]
            shot = sct.grab(mon)

        # Convert raw BGRA buffer from mss to RGB PIL image.
        image = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
        phys_w, phys_h = image.size
        scaled_w, scaled_h = compute_scaled_size(phys_w, phys_h, self.max_width)

        if (scaled_w, scaled_h) != (phys_w, phys_h):
            image = image.resize((scaled_w, scaled_h), Image.Resampling.LANCZOS)

        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=self.jpeg_quality, optimize=True)

        mapper = CoordinateMapper(
            origin_x=int(mon["left"]),
            origin_y=int(mon["top"]),
            phys_width=phys_w,
            phys_height=phys_h,
            scaled_width=scaled_w,
            scaled_height=scaled_h,
        )
        return CaptureFrame(
            image_bytes=buf.getvalue(),
            mime_type="image/jpeg",
            mapper=mapper,
            timestamp=time.time(),
        )
