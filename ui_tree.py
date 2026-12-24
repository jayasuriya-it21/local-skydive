"""Phase 2: Windows UI Automation element extraction & Set-of-Mark (SoM) badges.

Design choices:
- Extracts visible, enabled interactive controls from the foreground window (and
  optionally the Windows taskbar) in physical pixels matching `CoordinateMapper`.
- Enforces strict bounds on depth, visited nodes, and wall-clock timeout so huge
  browser/Electron DOM trees can never stall the Observe -> Plan -> Act loop.
- Pure helpers (`filter_and_number_elements`, `draw_som_overlay`) are decoupled from
  live COM calls so every edge case can be regression-tested deterministically.
- `click_id` resolves straight to the control's exact physical center — accurate even
  on compact 2B–8B vision models like `qwen3-vl:2b` or `qwen3-vl:8b`.
"""

from __future__ import annotations

import io
import sys
import time
from collections.abc import Iterable
from dataclasses import dataclass

from PIL import Image, ImageDraw, ImageFont

from capture import CaptureFrame, CoordinateMapper

INTERACTIVE_CONTROL_TYPES: frozenset[str] = frozenset(
    {
        "Button",
        "Edit",
        "Document",
        "TabItem",
        "Hyperlink",
        "MenuItem",
        "CheckBox",
        "RadioButton",
        "ComboBox",
        "ListItem",
        "TreeItem",
        "SplitButton",
        "Slider",
        "Spinner",
        "ToggleButton",
    }
)

_TYPE_COLORS: dict[str, tuple[int, int, int]] = {
    "Button": (37, 99, 235),       # blue
    "SplitButton": (37, 99, 235),
    "ToggleButton": (37, 99, 235),
    "Edit": (22, 163, 74),         # green
    "Document": (22, 163, 74),
    "ComboBox": (22, 163, 74),
    "TabItem": (217, 119, 6),      # amber
    "MenuItem": (217, 119, 6),
    "Hyperlink": (217, 119, 6),
}
_DEFAULT_BADGE_COLOR = (124, 58, 237)  # purple


def _clean_label(raw: str, max_len: int = 60) -> str:
    collapsed = " ".join((raw or "").split())
    if len(collapsed) <= max_len:
        return collapsed
    return collapsed[: max_len - 3] + "..."


@dataclass(frozen=True)
class RawUIControl:
    """Intermediate control record collected from UI Automation (physical pixels)."""

    name: str
    control_type: str
    left: int
    top: int
    right: int
    bottom: int
    automation_id: str = ""
    enabled: bool = True
    offscreen: bool = False


@dataclass(frozen=True)
class UIElement:
    """Numbered interactive UI element ready for prompt tagging & exact clicking."""

    element_id: int
    name: str
    control_type: str
    left: int
    top: int
    right: int
    bottom: int
    automation_id: str = ""

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top

    @property
    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)

    @property
    def center(self) -> tuple[int, int]:
        """Exact physical pixel center used for `click_id` execution."""
        return (self.left + self.right) // 2, (self.top + self.bottom) // 2

    def display_label(self) -> str:
        if self.name:
            return f'"{self.name}" {self.control_type}'
        if self.automation_id:
            return f'#{self.automation_id} {self.control_type}'
        return self.control_type

    def format_tag(self, mapper: CoordinateMapper | None = None) -> str:
        cx, cy = self.center
        if mapper is not None:
            cx, cy = mapper.to_scaled(cx, cy, clamp=True)
        label = f'"{self.name}"' if self.name else (f'#{self.automation_id}' if self.automation_id else '""')
        return f"[{self.element_id}] {label} ({self.control_type}, {cx}, {cy})"

    def format_debug(self, mapper: CoordinateMapper | None = None) -> str:
        """Human-readable diagnostic line showing BOTH physical and scaled coordinates."""
        px, py = self.center
        label = f'"{self.name}"' if self.name else (f'#{self.automation_id}' if self.automation_id else '""')
        if mapper is not None:
            sx, sy = mapper.to_scaled(px, py, clamp=True)
            return (
                f"[{self.element_id}] {label} ({self.control_type}) "
                f"phys=({px}, {py}) rect=({self.left},{self.top}..{self.right},{self.bottom}) "
                f"| scaled=({sx}, {sy})"
            )
        return f"[{self.element_id}] {label} ({self.control_type}) phys=({px}, {py})"


@dataclass(frozen=True)
class UITreeSnapshot:
    """Extracted snapshot of visible interactive controls for one step."""

    elements: tuple[UIElement, ...]
    window_title: str = ""
    extraction_ms: float = 0.0
    truncated: bool = False

    def get(self, element_id: int) -> UIElement | None:
        for elem in self.elements:
            if elem.element_id == element_id:
                return elem
        return None

    def format_for_prompt(self, mapper: CoordinateMapper | None = None) -> str:
        return "\n".join(elem.format_tag(mapper) for elem in self.elements)

    def to_dict_list(self) -> list[dict[str, object]]:
        return [
            {
                "id": elem.element_id,
                "name": elem.name,
                "type": elem.control_type,
                "rect": [elem.left, elem.top, elem.right, elem.bottom],
                "center": list(elem.center),
            }
            for elem in self.elements
        ]


def filter_and_number_elements(
    controls: Iterable[RawUIControl],
    mapper: CoordinateMapper,
    *,
    max_elements: int = 60,
    min_size_px: int = 8,
    max_area_fraction: float = 0.85,
) -> tuple[tuple[UIElement, ...], bool]:
    """Filter, clip, deduplicate, sort, and number raw UI controls.

    Returns `(elements, truncated)`.
    """
    mon_left = mapper.origin_x
    mon_top = mapper.origin_y
    mon_right = mon_left + mapper.phys_width
    mon_bottom = mon_top + mapper.phys_height
    mon_area = mapper.phys_width * mapper.phys_height

    candidates: list[RawUIControl] = []
    seen: set[tuple[str, str, int, int]] = set()

    for ctrl in controls:
        if not ctrl.enabled or ctrl.offscreen:
            continue
        if ctrl.control_type not in INTERACTIVE_CONTROL_TYPES:
            continue

        # Clip to the captured monitor's physical bounds.
        left = max(mon_left, int(ctrl.left))
        top = max(mon_top, int(ctrl.top))
        right = min(mon_right, int(ctrl.right))
        bottom = min(mon_bottom, int(ctrl.bottom))
        width = right - left
        height = bottom - top
        if width < min_size_px or height < min_size_px:
            continue

        # Skip giant full-screen containers (e.g., whole document pane) that obscure children.
        if (width * height) > (mon_area * max_area_fraction):
            continue

        name = _clean_label(ctrl.name)
        auto_id = _clean_label(ctrl.automation_id, max_len=40)
        # Skip completely unnamed generic items unless they are editable inputs.
        if not name and not auto_id and ctrl.control_type not in {"Edit", "ComboBox", "Document"}:
            continue

        cx = (left + right) // 2
        cy = (top + bottom) // 2
        # Deduplicate controls sharing the exact same label and location even if Windows
        # exposes dual roles (e.g. Win11 Notepad exposes both MenuItem and Button for "File").
        if name:
            dedup_key = ("named", name.lower(), cx // 8, cy // 8)
        else:
            dedup_key = (ctrl.control_type, "", cx // 8, cy // 8)
        if dedup_key in seen:
            continue
        seen.add(dedup_key)

        candidates.append(
            RawUIControl(
                name=name,
                control_type=ctrl.control_type,
                left=left,
                top=top,
                right=right,
                bottom=bottom,
                automation_id=auto_id,
            )
        )

    # Sort top-to-bottom (12px row buckets), then left-to-right for natural numbering.
    candidates.sort(key=lambda c: (((c.top + c.bottom) // 2) // 12, c.left, c.top))

    truncated = len(candidates) > max_elements
    selected = candidates[:max_elements]
    elements = tuple(
        UIElement(
            element_id=idx,
            name=c.name,
            control_type=c.control_type,
            left=c.left,
            top=c.top,
            right=c.right,
            bottom=c.bottom,
            automation_id=c.automation_id,
        )
        for idx, c in enumerate(selected, start=1)
    )
    return elements, truncated


def _normalize_control_type(raw_type: str) -> str:
    return raw_type[:-7] if raw_type.endswith("Control") else raw_type


def _walk_root_controls(
    root: object,
    *,
    max_depth: int,
    max_nodes_visited: int,
    deadline: float,
    out: list[RawUIControl],
    visited_counter: list[int],
) -> None:
    """Iterative DFS with strict depth, node-count, and time budgets."""
    stack: list[tuple[object, int]] = [(root, 0)]
    while stack:
        if visited_counter[0] >= max_nodes_visited or time.monotonic() >= deadline:
            return
        node, depth = stack.pop()
        visited_counter[0] += 1

        try:
            ctype = _normalize_control_type(str(getattr(node, "ControlTypeName", "") or ""))
            if ctype in INTERACTIVE_CONTROL_TYPES:
                rect = node.BoundingRectangle
                is_offscreen = bool(node.IsOffscreen)
                is_enabled = bool(node.IsEnabled)
                out.append(
                    RawUIControl(
                        name=str(getattr(node, "Name", "") or ""),
                        control_type=ctype,
                        left=int(rect.left),
                        top=int(rect.top),
                        right=int(rect.right),
                        bottom=int(rect.bottom),
                        automation_id=str(getattr(node, "AutomationId", "") or ""),
                        enabled=is_enabled,
                        offscreen=is_offscreen,
                    )
                )
        except Exception:
            # Controls can vanish mid-walk (menus, tooltips); skip cleanly.
            continue

        if depth >= max_depth:
            continue
        try:
            children = node.GetChildren()
        except Exception:
            continue
        # Reverse so stack pops left-to-right / document order.
        for child in reversed(children):
            stack.append((child, depth + 1))


def extract_ui_tree(
    mapper: CoordinateMapper,
    *,
    window_title: str = "",
    max_elements: int = 60,
    max_depth: int = 8,
    max_nodes_visited: int = 1200,
    timeout_sec: float = 1.5,
    include_taskbar: bool = True,
) -> UITreeSnapshot:
    """Walk the foreground window (and optionally taskbar) via Windows UI Automation."""
    if sys.platform != "win32":
        return UITreeSnapshot(elements=(), window_title=window_title)

    try:
        import uiautomation as auto
    except ImportError:
        return UITreeSnapshot(elements=(), window_title=window_title)

    t0 = time.perf_counter()
    deadline = time.monotonic() + max(0.1, timeout_sec)
    raw_controls: list[RawUIControl] = []
    visited = [0]

    try:
        with auto.UIAutomationInitializerInThread():
            fg = auto.GetForegroundControl()
            if fg is not None:
                if not window_title:
                    try:
                        window_title = str(fg.Name or "").strip()
                    except Exception:
                        pass
                _walk_root_controls(
                    fg,
                    max_depth=max_depth,
                    max_nodes_visited=max_nodes_visited,
                    deadline=deadline,
                    out=raw_controls,
                    visited_counter=visited,
                )

            if include_taskbar and time.monotonic() < deadline and visited[0] < max_nodes_visited:
                try:
                    taskbar = auto.WindowControl(searchDepth=1, ClassName="Shell_TrayWnd")
                    if taskbar.Exists(0, 0):
                        _walk_root_controls(
                            taskbar,
                            max_depth=min(5, max_depth),
                            max_nodes_visited=max_nodes_visited,
                            deadline=deadline,
                            out=raw_controls,
                            visited_counter=visited,
                        )
                except Exception:
                    pass
    except Exception:
        pass

    elements, truncated = filter_and_number_elements(
        raw_controls,
        mapper,
        max_elements=max_elements,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    budget_hit = visited[0] >= max_nodes_visited or time.monotonic() >= deadline
    return UITreeSnapshot(
        elements=elements,
        window_title=window_title,
        extraction_ms=elapsed_ms,
        truncated=truncated or budget_hit,
    )


def _load_badge_font(size: int = 12) -> ImageFont.ImageFont:
    for font_name in ("arialbd.ttf", "segoeuib.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(font_name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _rects_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])


def draw_som_overlay(
    frame: CaptureFrame,
    snapshot: UITreeSnapshot,
    *,
    jpeg_quality: int = 82,
) -> CaptureFrame:
    """Return a copy of `frame` annotated with numbered Set-of-Mark boxes and badges.

    Preserves the exact same `CoordinateMapper` so fallback `click_xy` coordinates stay valid.
    """
    if not snapshot.elements:
        return frame

    base = Image.open(io.BytesIO(frame.image_bytes)).convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = _load_badge_font(12)
    mapper = frame.mapper
    img_w, img_h = base.size

    placed_badges: list[tuple[int, int, int, int]] = []

    for elem in snapshot.elements:
        color = _TYPE_COLORS.get(elem.control_type, _DEFAULT_BADGE_COLOR)
        x1, y1 = mapper.to_scaled(elem.left, elem.top, clamp=True)
        x2, y2 = mapper.to_scaled(max(elem.left, elem.right - 1), max(elem.top, elem.bottom - 1), clamp=True)
        if x2 <= x1:
            x2 = min(img_w - 1, x1 + 4)
        if y2 <= y1:
            y2 = min(img_h - 1, y1 + 4)

        draw.rectangle([x1, y1, x2, y2], outline=(*color, 215), width=2)

        tag = str(elem.element_id)
        bbox = draw.textbbox((0, 0), tag, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        pad_x, pad_y = 4, 2
        bw, bh = tw + pad_x * 2, th + pad_y * 2

        bx = max(0, min(img_w - bw, x1))
        by = max(0, min(img_h - bh, y1 - bh if y1 >= bh else y1))
        candidate = (bx, by, bx + bw, by + bh)

        # Shift slightly down/right if another badge already occupies this corner.
        if any(_rects_overlap(candidate, prev) for prev in placed_badges):
            alt_y = max(0, min(img_h - bh, y1))
            alt_x = max(0, min(img_w - bw, x2 - bw))
            alt = (alt_x, alt_y, alt_x + bw, alt_y + bh)
            if not any(_rects_overlap(alt, prev) for prev in placed_badges):
                bx, by = alt_x, alt_y
                candidate = alt

        placed_badges.append(candidate)
        draw.rounded_rectangle(candidate, radius=3, fill=(*color, 235), outline=(255, 255, 255, 240), width=1)
        draw.text((bx + pad_x, by + pad_y - bbox[1]), tag, fill=(255, 255, 255, 255), font=font)

    composited = Image.alpha_composite(base, overlay).convert("RGB")
    buf = io.BytesIO()
    composited.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)

    return CaptureFrame(
        image_bytes=buf.getvalue(),
        mime_type="image/jpeg",
        mapper=mapper,
        timestamp=frame.timestamp,
    )
