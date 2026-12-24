"""Phase 4: Optional local voice steering (`Silero VAD` + `faster-whisper` CPU int8).

Design choices:
- Zero heavy imports at module load time: `--dry-run`, `--guide`, and `--execute`
  pay zero RAM or startup cost when `--voice` is not passed.
- Runs `faster-whisper` (`tiny.en`, `device="cpu"`, `compute_type="int8"`) on a
  background thread so your 4 GB GTX 1650 VRAM stays 100% free for local VLMs.
- Uses Silero VAD (standalone `silero-vad` if installed, otherwise `faster-whisper`'s
  bundled ONNX Silero VAD via `vad_filter=True`) to ignore silence/background noise.
- Spoken stop phrases (`"stop"`, `"abort"`, `"cancel"`, etc.) immediately set the
  shared `SafetyGuard.kill_switch.stop_event`, while other phrases enter a thread-safe
  steering queue consumed by `main.py` between steps.
"""

from __future__ import annotations

import importlib.util
import queue
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

SAMPLE_RATE = 16000
BLOCK_DURATION_SEC = 0.25
SPEECH_RMS_THRESHOLD = 0.012
SILENCE_HANGOVER_SEC = 0.85
MIN_UTTERANCE_SEC = 0.35
MAX_UTTERANCE_SEC = 10.0

_STOP_PHRASE_RE = re.compile(
    r"^(?:(?:ok|okay|hey|please)\s+)?"
    r"(?:stop(?:\s+(?:now|everything|please|agent))?|"
    r"abort(?:\s+now)?|"
    r"halt|"
    r"freeze|"
    r"emergency\s+stop|"
    r"quit|"
    r"cancel(?:\s+(?:task|run|everything))?)"
    r"[.!?]*$",
    re.IGNORECASE,
)

_EMPTY_PUNCT_RE = re.compile(r"^[\s.,!?;:\-_'\"()\[\]]*$")


def is_stop_phrase(text: str) -> bool:
    """Return True for standalone spoken stop/abort commands.

    Avoids false positives on steering phrases like `"click the stop button"`.
    """
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return False
    return bool(_STOP_PHRASE_RE.match(cleaned))


def check_voice_dependencies() -> list[str]:
    """Return names of missing optional packages required for `--voice`."""
    required = {
        "numpy": "numpy",
        "sounddevice": "sounddevice",
        "faster_whisper": "faster-whisper",
    }
    return [pkg for mod, pkg in required.items() if importlib.util.find_spec(mod) is None]


@dataclass(frozen=True)
class VoiceCommand:
    """Single transcribed utterance pushed from the microphone listener."""

    text: str
    is_stop: bool
    timestamp: float


class VoiceSteeringQueue:
    """Thread-safe queue connecting the voice thread to the Observe -> Plan -> Act loop."""

    def __init__(self, stop_event: threading.Event | None = None) -> None:
        self._stop_event = stop_event if stop_event is not None else threading.Event()
        self._queue: queue.SimpleQueue[VoiceCommand] = queue.SimpleQueue()
        self._stopped_by_voice = threading.Event()

    def push(self, raw_text: str, *, timestamp: float | None = None) -> VoiceCommand | None:
        """Classify and enqueue a transcribed utterance. Returns None for empty/filler text."""
        text = " ".join((raw_text or "").split())
        if not text or _EMPTY_PUNCT_RE.match(text):
            return None

        cmd = VoiceCommand(
            text=text,
            is_stop=is_stop_phrase(text),
            timestamp=time.monotonic() if timestamp is None else timestamp,
        )
        if cmd.is_stop:
            self._stopped_by_voice.set()
            self._stop_event.set()
        else:
            self._queue.put(cmd)
        return cmd

    def has_stop(self) -> bool:
        return self._stopped_by_voice.is_set()

    def drain_instructions(self) -> list[str]:
        """Drain all queued non-stop steering instructions in FIFO order."""
        items: list[str] = []
        while True:
            try:
                cmd = self._queue.get_nowait()
            except queue.Empty:
                break
            if not cmd.is_stop:
                items.append(cmd.text)
        return items


class VoiceListener:
    """Background microphone listener using lazy-loaded Silero VAD + faster-whisper (CPU int8)."""

    def __init__(
        self,
        *,
        steering_queue: VoiceSteeringQueue | None = None,
        stop_event: threading.Event | None = None,
        model_size: str = "tiny.en",
        device: str = "cpu",
        compute_type: str = "int8",
        on_transcript: Callable[[VoiceCommand], None] | None = None,
    ) -> None:
        self.steering_queue = steering_queue or VoiceSteeringQueue(stop_event=stop_event)
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.on_transcript = on_transcript
        self._shutdown = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Verify optional deps and start the background capture + transcription thread."""
        if self._thread is not None:
            return
        missing = check_voice_dependencies()
        if missing:
            raise RuntimeError(
                "Missing optional voice dependencies: "
                + ", ".join(missing)
                + ".\nInstall with:\n"
                + r"  uv pip install --python .venv\Scripts\python.exe -r requirements-voice.txt"
            )
        self._shutdown.clear()
        thread = threading.Thread(target=self._run_loop, name="skydive-voice", daemon=True)
        thread.start()
        self._thread = thread

    def stop(self, timeout_sec: float = 2.0) -> None:
        self._shutdown.set()
        thread = self._thread
        self._thread = None
        if thread is not None:
            thread.join(timeout=timeout_sec)

    def __enter__(self) -> VoiceListener:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()

    def drain_instructions(self) -> list[str]:
        return self.steering_queue.drain_instructions()

    def has_stop(self) -> bool:
        return self.steering_queue.has_stop()

    def _run_loop(self) -> None:
        # Lazy imports keep non-voice startup instantaneous and VRAM untouched.
        import numpy as np
        import sounddevice as sd
        from faster_whisper import WhisperModel

        model = WhisperModel(
            self.model_size,
            device=self.device,
            compute_type=self.compute_type,
        )

        # Optional standalone Silero VAD frame gating (if user chose to install torch + silero-vad).
        silero_check = None
        try:
            import torch
            from silero_vad import load_silero_vad

            vad_model = load_silero_vad()

            def _silero_has_speech(chunk: object) -> bool:
                arr = np.asarray(chunk, dtype=np.float32)
                # Silero expects 512-sample frames at 16 kHz.
                for offset in range(0, len(arr) - 511, 512):
                    prob = float(vad_model(torch.from_numpy(arr[offset : offset + 512]), SAMPLE_RATE).item())
                    if prob >= 0.5:
                        return True
                return False

            silero_check = _silero_has_speech
        except Exception:
            # Fall back to lightweight RMS energy gating + faster-whisper's bundled Silero vad_filter.
            silero_check = None

        audio_q: queue.SimpleQueue[object] = queue.SimpleQueue()
        block_size = int(SAMPLE_RATE * BLOCK_DURATION_SEC)

        def _callback(indata: object, frames: int, time_info: object, status: object) -> None:
            del frames, time_info, status
            if not self._shutdown.is_set():
                audio_q.put(np.array(indata[:, 0], dtype=np.float32, copy=True))  # type: ignore[index]

        speech_chunks: list[object] = []
        silence_elapsed = 0.0
        speech_elapsed = 0.0

        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=block_size,
            callback=_callback,
        ):
            while not self._shutdown.is_set():
                try:
                    chunk = audio_q.get(timeout=0.2)
                except queue.Empty:
                    continue

                arr = np.asarray(chunk, dtype=np.float32)
                if silero_check is not None:
                    has_voice = silero_check(arr)
                else:
                    rms = float(np.sqrt(np.mean(np.square(arr)))) if arr.size else 0.0
                    has_voice = rms >= SPEECH_RMS_THRESHOLD

                if has_voice:
                    speech_chunks.append(arr)
                    speech_elapsed += BLOCK_DURATION_SEC
                    silence_elapsed = 0.0
                elif speech_chunks:
                    speech_chunks.append(arr)
                    silence_elapsed += BLOCK_DURATION_SEC

                should_flush = bool(speech_chunks) and (
                    silence_elapsed >= SILENCE_HANGOVER_SEC or speech_elapsed >= MAX_UTTERANCE_SEC
                )
                if not should_flush:
                    continue

                if speech_elapsed >= MIN_UTTERANCE_SEC:
                    audio = np.concatenate(speech_chunks)
                    try:
                        # Bundled Silero VAD filter rejects non-speech noise cleanly.
                        segments, _ = model.transcribe(
                            audio,
                            language="en",
                            vad_filter=True,
                            beam_size=1,
                            without_timestamps=True,
                        )
                        text = " ".join(seg.text.strip() for seg in segments if seg.text.strip())
                        cmd = self.steering_queue.push(text)
                        if cmd is not None and self.on_transcript is not None:
                            self.on_transcript(cmd)
                    except Exception:
                        pass

                speech_chunks.clear()
                silence_elapsed = 0.0
                speech_elapsed = 0.0
