"""OpenAI-compatible vision planner enforcing a strict JSON action schema.

Works unchanged across Gemini API (OpenAI compatibility layer), NVIDIA NIM,
OpenRouter, local Ollama (`qwen3-vl:2b`), or a Colab Bearer-token FastAPI proxy.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any, Literal

from openai import BadRequestError, OpenAI
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from capture import CaptureFrame
from config import AgentConfig

ActionType = Literal[
    "click_id",
    "click_xy",
    "double_click",
    "type_text",
    "hotkey",
    "scroll",
    "wait",
    "done",
]

MouseButton = Literal["left", "right", "middle"]

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


class ActionValidationError(RuntimeError):
    """Raised when the model returns invalid JSON, schema violations, or out-of-bounds coords."""


class AgentAction(BaseModel):
    """Strict single-step action contract returned by the VLM."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    action: ActionType
    reason: str = Field(..., min_length=1, max_length=400)

    # Target fields
    element_id: int | None = Field(default=None, ge=1)
    x: int | None = Field(default=None, ge=0)
    y: int | None = Field(default=None, ge=0)
    button: MouseButton = "left"

    # Keyboard / input fields
    text: str | None = None
    press_enter: bool = False
    keys: list[str] | None = None

    # Scroll / wait / done fields
    scroll_amount: int | None = Field(default=None, ge=-2000, le=2000)
    wait_seconds: float | None = Field(default=None, ge=0.1, le=30.0)
    summary: str | None = Field(default=None, max_length=600)

    @model_validator(mode="after")
    def _validate_by_action(self) -> AgentAction:
        if self.action == "click_id":
            if self.element_id is None:
                raise ValueError("`click_id` requires integer `element_id >= 1`.")
        elif self.action in {"click_xy", "double_click"}:
            if self.x is None or self.y is None:
                raise ValueError(f"`{self.action}` requires integer `x` and `y`.")
        elif self.action == "type_text":
            if self.text is None or self.text == "":
                raise ValueError("`type_text` requires non-empty `text`.")
        elif self.action == "hotkey":
            if not self.keys:
                raise ValueError("`hotkey` requires a non-empty `keys` list.")
            normalized = [k.strip().lower() for k in self.keys if k and k.strip()]
            if not normalized:
                raise ValueError("`hotkey` keys must contain non-empty strings.")
            self.keys = normalized
        elif self.action == "scroll":
            if self.scroll_amount is None or self.scroll_amount == 0:
                raise ValueError("`scroll` requires a non-zero integer `scroll_amount`.")
            if (self.x is None) != (self.y is None):
                raise ValueError("`scroll` coordinate must specify both `x` and `y`, or neither.")
        elif self.action == "wait":
            if self.wait_seconds is None:
                raise ValueError("`wait` requires `wait_seconds` between 0.1 and 30.0.")
        elif self.action == "done":
            if not self.summary:
                self.summary = self.reason
        return self

    def format_brief(self) -> str:
        """Compact one-line description for logs and rolling history."""
        if self.action == "click_id":
            return f"click_id({self.element_id}, button={self.button})"
        if self.action in {"click_xy", "double_click"}:
            return f"{self.action}({self.x}, {self.y}, button={self.button})"
        if self.action == "type_text":
            preview = (self.text or "").replace("\n", "\\n")
            if len(preview) > 60:
                preview = preview[:57] + "..."
            suffix = " +enter" if self.press_enter else ""
            return f'type_text("{preview}"{suffix})'
        if self.action == "hotkey":
            return f"hotkey({'+'.join(self.keys or [])})"
        if self.action == "scroll":
            pos = f" at ({self.x}, {self.y})" if self.x is not None and self.y is not None else ""
            return f"scroll({self.scroll_amount}{pos})"
        if self.action == "wait":
            return f"wait({self.wait_seconds:.1f}s)"
        return f"done({self.summary or self.reason})"


SYSTEM_PROMPT = """You are a careful Windows 11 desktop assistant controlling ONE step at a time.
Examine the screenshot and return ONLY a single valid JSON object matching this schema — no markdown, no extra prose.

Allowed actions:
1. {"action": "click_id", "element_id": <int>, "button": "left|right|middle", "reason": "<why>"}
   (Use ONLY when numbered UI elements are explicitly provided in the user prompt.)
2. {"action": "click_xy", "x": <int>, "y": <int>, "button": "left|right|middle", "reason": "<why>"}
   (Coordinates are pixels inside the attached screenshot, top-left is 0,0.)
3. {"action": "double_click", "x": <int>, "y": <int>, "button": "left", "reason": "<why>"}
4. {"action": "type_text", "text": "<text>", "press_enter": true|false, "reason": "<why>"}
5. {"action": "hotkey", "keys": ["ctrl", "l"], "reason": "<why>"}
6. {"action": "scroll", "scroll_amount": <int>, "x": <optional int>, "y": <optional int>, "reason": "<why>"}
   (Positive scroll_amount scrolls UP, negative scrolls DOWN, typical step is 5 or -5.)
7. {"action": "wait", "wait_seconds": <float 0.1..30>, "reason": "<why>"}
8. {"action": "done", "summary": "<what was accomplished or why stopped>", "reason": "<why>"}

Rules:
- Emit ONLY ONE action object per turn with NO extra keys.
- Never attempt to bypass logins, enter passwords, or confirm payments; emit "done" and explain that user action is required.
- If the previous step failed or had no effect, try a different target or strategy.
- Keep "reason" concise (under 20 words).
"""


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract and parse the first top-level JSON object from model output.

    Handles reasoning `<think>...</think>` blocks and markdown code fences that
    small open-weight VLMs sometimes emit even when JSON mode is requested.
    """
    cleaned = _THINK_BLOCK_RE.sub("", raw_text).strip()
    if cleaned.startswith("```"):
        cleaned = _CODE_FENCE_RE.sub("", cleaned).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ActionValidationError(f"No JSON object found in model response: {raw_text[:240]!r}")

    snippet = cleaned[start : end + 1]
    try:
        parsed = json.loads(snippet)
    except json.JSONDecodeError as exc:
        raise ActionValidationError(
            f"Malformed JSON in model response: {exc.msg} ({snippet[:240]!r})"
        ) from exc

    if not isinstance(parsed, dict):
        raise ActionValidationError(f"Expected JSON object, got {type(parsed).__name__}.")
    return parsed


def parse_and_validate_action(
    raw_text: str,
    *,
    image_width: int,
    image_height: int,
) -> AgentAction:
    """Parse raw model text into a validated, bounds-checked AgentAction."""
    payload = extract_json_object(raw_text)
    try:
        action = AgentAction.model_validate(payload)
    except ValidationError as exc:
        raise ActionValidationError(f"Action schema validation failed: {exc}") from exc

    if action.x is not None and action.y is not None:
        if not (0 <= action.x < image_width and 0 <= action.y < image_height):
            raise ActionValidationError(
                f"Coordinates ({action.x}, {action.y}) are outside screenshot bounds "
                f"(width={image_width}, height={image_height})."
            )
    return action


class VisionBrain:
    """Client wrapper for any OpenAI-compatible vision-language endpoint."""

    def __init__(self, config: AgentConfig, *, client: Any | None = None) -> None:
        self.config = config
        if client is None:
            self.config.validate_for_model_call()
            self.client = OpenAI(
                base_url=config.model_base_url,
                api_key=config.api_key,
                timeout=config.model_timeout_sec,
            )
        else:
            self.client = client
        self._supports_json_mode = True

    def _build_messages(
        self,
        task: str,
        frame: CaptureFrame,
        history: Sequence[str],
        active_window: str,
        ui_elements_text: str | None = None,
        steering_notes: Sequence[str] | None = None,
        error_feedback: str | None = None,
    ) -> list[dict[str, Any]]:
        lines = [
            f"Task: {task}",
            f"Screenshot size: {frame.mapper.scaled_width}x{frame.mapper.scaled_height} pixels.",
        ]
        if steering_notes:
            lines.append(
                "Live user steering instructions (highest priority — follow immediately):\n"
                + "\n".join(f"- {note}" for note in steering_notes)
            )
        if active_window:
            lines.append(f"Active window title: {active_window}")
        if ui_elements_text:
            lines.append(
                "Numbered UI elements (prefer `click_id` when a numbered element matches; "
                "use `click_xy` only as fallback):\n" + ui_elements_text
            )
        else:
            lines.append(
                "No UI element list provided in this step; use `click_xy` with screenshot coordinates."
            )
        if history:
            recent = list(history)[-6:]
            lines.append("Recent steps:\n" + "\n".join(f"- {item}" for item in recent))
        if error_feedback:
            lines.append(f"Previous output error (fix this): {error_feedback}")
        lines.append("Return ONLY the single JSON action object for the next step.")

        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "\n".join(lines)},
                    {
                        "type": "image_url",
                        "image_url": {"url": frame.data_url},
                    },
                ],
            },
        ]

    def _request_completion(self, messages: list[dict[str, Any]]) -> str:
        kwargs: dict[str, Any] = {
            "model": self.config.model_name,
            "messages": messages,
            "temperature": self.config.model_temperature,
            "max_tokens": self.config.model_max_tokens,
        }
        if self._supports_json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        try:
            response = self.client.chat.completions.create(**kwargs)
        except BadRequestError as exc:
            # Some OpenAI-compatible servers reject `response_format={"type": "json_object"}`.
            msg = str(exc).lower()
            if self._supports_json_mode and "response_format" in msg:
                self._supports_json_mode = False
                kwargs.pop("response_format", None)
                response = self.client.chat.completions.create(**kwargs)
            else:
                raise

        content = response.choices[0].message.content
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(
                part.get("text", "") if isinstance(part, dict) else getattr(part, "text", "")
                for part in content
            )
        raise ActionValidationError("Model returned empty message content.")

    def plan(
        self,
        task: str,
        frame: CaptureFrame,
        history: Sequence[str],
        *,
        active_window: str = "",
        ui_elements_text: str | None = None,
        steering_notes: Sequence[str] | None = None,
        max_validation_retries: int = 2,
    ) -> AgentAction:
        """Ask the VLM for the next single validated action."""
        feedback: str | None = None
        last_error: ActionValidationError | None = None

        for _ in range(max_validation_retries + 1):
            messages = self._build_messages(
                task=task,
                frame=frame,
                history=history,
                active_window=active_window,
                ui_elements_text=ui_elements_text,
                steering_notes=steering_notes,
                error_feedback=feedback,
            )
            raw_text = self._request_completion(messages)
            try:
                return parse_and_validate_action(
                    raw_text,
                    image_width=frame.mapper.scaled_width,
                    image_height=frame.mapper.scaled_height,
                )
            except ActionValidationError as exc:
                last_error = exc
                feedback = str(exc)

        assert last_error is not None
        raise last_error
