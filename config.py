"""Configuration loader for local-skydive.

Keeps backend choice decoupled from agent logic via a single OpenAI-compatible
`.env` contract (`MODEL_BASE_URL`, `MODEL_NAME`, `API_KEY`).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"

PLACEHOLDER_PREFIXES = ("REPLACE_WITH_", "YOUR_", "CHANGEME")


def _env_str(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _env_int(name: str, default: int, *, minimum: int | None = None) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        value = default
    else:
        try:
            value = int(raw.strip())
        except ValueError as exc:
            raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}.") from exc
    if minimum is not None and value < minimum:
        raise ValueError(f"Environment variable {name} must be >= {minimum}, got {value}.")
    return value


def _env_float(name: str, default: float, *, minimum: float | None = None) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        value = default
    else:
        try:
            value = float(raw.strip())
        except ValueError as exc:
            raise ValueError(f"Environment variable {name} must be a number, got {raw!r}.") from exc
    if minimum is not None and value < minimum:
        raise ValueError(f"Environment variable {name} must be >= {minimum}, got {value}.")
    return value


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Environment variable {name} must be a boolean (true/false), got {raw!r}.")


def is_local_url(url: str) -> bool:
    """Return True when the backend points at the local loopback interface."""
    if not url:
        return False
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    return host in {"127.0.0.1", "localhost", "::1"}


def mask_secret(secret: str) -> str:
    """Mask an API key for safe console/log display."""
    if not secret:
        return "<unset>"
    if secret.upper().startswith(PLACEHOLDER_PREFIXES):
        return "<placeholder>"
    if len(secret) <= 8:
        return "***"
    return f"{secret[:4]}...{secret[-4:]}"


@dataclass(frozen=True)
class AgentConfig:
    """Validated runtime settings loaded from `.env` and process environment."""

    model_base_url: str
    model_name: str
    api_key: str

    monitor_index: int = 1
    capture_max_width: int = 1280
    capture_jpeg_quality: int = 82

    max_steps: int = 15
    action_delay_sec: float = 0.8
    model_timeout_sec: float = 45.0
    model_temperature: float = 0.1
    model_max_tokens: int = 512

    double_esc_window_sec: float = 0.5
    failsafe_corner_px: int = 4
    mouse_takeover_px: int = 80
    pause_on_sensitive_window: bool = True

    log_dir: Path = PROJECT_ROOT / "logs"
    save_screenshots: bool = False

    # Phase 2 — Hybrid Windows UI Automation
    use_ui_automation: bool = True
    ui_max_elements: int = 60
    ui_max_depth: int = 8
    ui_timeout_sec: float = 1.5
    ui_include_taskbar: bool = True
    ui_draw_som_badges: bool = True

    # Phase 3 — Transparent Click-Through Overlay
    use_overlay: bool = True
    guide_display_sec: float = 2.5
    auto_flash_sec: float = 0.45

    # Phase 4 — Optional Voice Steering (lazy-loaded on CPU int8)
    voice_model_size: str = "tiny.en"
    voice_device: str = "cpu"
    voice_compute_type: str = "int8"

    @property
    def is_local_backend(self) -> bool:
        return is_local_url(self.model_base_url)

    def validate_for_model_call(self) -> None:
        """Raise ValueError if backend credentials/endpoint are missing or placeholders."""
        errors: list[str] = []
        if not self.model_base_url:
            errors.append("MODEL_BASE_URL is empty.")
        else:
            parsed = urlparse(self.model_base_url)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                errors.append(
                    f"MODEL_BASE_URL must be a valid http(s) URL, got {self.model_base_url!r}."
                )
        if not self.model_name or self.model_name.upper().startswith(PLACEHOLDER_PREFIXES):
            errors.append(
                "MODEL_NAME is missing or still a placeholder. Set it in `.env`."
            )
        if not self.api_key or self.api_key.upper().startswith(PLACEHOLDER_PREFIXES):
            errors.append(
                "API_KEY is missing or still a placeholder. Copy `.env.example` to `.env` "
                "and add your key (use `ollama` for local Ollama)."
            )
        if not (1 <= self.capture_jpeg_quality <= 95):
            errors.append(
                f"CAPTURE_JPEG_QUALITY must be between 1 and 95, got {self.capture_jpeg_quality}."
            )
        if errors:
            raise ValueError("Invalid configuration:\n- " + "\n- ".join(errors))


def load_config(env_path: Path | None = None) -> AgentConfig:
    """Load `.env` (without overriding existing env vars) and return AgentConfig."""
    target_env = env_path if env_path is not None else DEFAULT_ENV_PATH
    if target_env.exists():
        load_dotenv(dotenv_path=target_env, override=False)

    log_dir_raw = Path(_env_str("LOG_DIR", "logs"))
    log_dir = log_dir_raw if log_dir_raw.is_absolute() else (PROJECT_ROOT / log_dir_raw)

    return AgentConfig(
        model_base_url=_env_str("MODEL_BASE_URL"),
        model_name=_env_str("MODEL_NAME"),
        api_key=_env_str("API_KEY"),
        monitor_index=_env_int("MONITOR_INDEX", 1, minimum=0),
        capture_max_width=_env_int("CAPTURE_MAX_WIDTH", 1280, minimum=320),
        capture_jpeg_quality=_env_int("CAPTURE_JPEG_QUALITY", 82, minimum=1),
        max_steps=_env_int("MAX_STEPS", 15, minimum=1),
        action_delay_sec=_env_float("ACTION_DELAY_SEC", 0.8, minimum=0.0),
        model_timeout_sec=_env_float("MODEL_TIMEOUT_SEC", 45.0, minimum=1.0),
        model_temperature=_env_float("MODEL_TEMPERATURE", 0.1, minimum=0.0),
        model_max_tokens=_env_int("MODEL_MAX_TOKENS", 512, minimum=64),
        double_esc_window_sec=_env_float("DOUBLE_ESC_WINDOW_SEC", 0.5, minimum=0.1),
        failsafe_corner_px=_env_int("FAILSAFE_CORNER_PX", 4, minimum=0),
        mouse_takeover_px=_env_int("MOUSE_TAKEOVER_PX", 80, minimum=0),
        pause_on_sensitive_window=_env_bool("PAUSE_ON_SENSITIVE_WINDOW", True),
        log_dir=log_dir,
        save_screenshots=_env_bool("SAVE_SCREENSHOTS", False),
        use_ui_automation=_env_bool("USE_UI_AUTOMATION", True),
        ui_max_elements=_env_int("UI_MAX_ELEMENTS", 60, minimum=1),
        ui_max_depth=_env_int("UI_MAX_DEPTH", 8, minimum=1),
        ui_timeout_sec=_env_float("UI_TIMEOUT_SEC", 1.5, minimum=0.1),
        ui_include_taskbar=_env_bool("UI_INCLUDE_TASKBAR", True),
        ui_draw_som_badges=_env_bool("UI_DRAW_SOM_BADGES", True),
        use_overlay=_env_bool("USE_OVERLAY", True),
        guide_display_sec=_env_float("GUIDE_DISPLAY_SEC", 2.5, minimum=0.1),
        auto_flash_sec=_env_float("AUTO_FLASH_SEC", 0.45, minimum=0.0),
        voice_model_size=_env_str("VOICE_MODEL_SIZE", "tiny.en") or "tiny.en",
        voice_device=_env_str("VOICE_DEVICE", "cpu") or "cpu",
        voice_compute_type=_env_str("VOICE_COMPUTE_TYPE", "int8") or "int8",
    )
