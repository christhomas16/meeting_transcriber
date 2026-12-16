"""Audio input: microphone/loopback recording straight to disk, and file loading."""

from __future__ import annotations

import math
import queue
import shutil
import subprocess
import threading
import time
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000  # what the speech models expect
MAX_CHANNELS = 8  # aggregate devices can expose many channels; the mic may be any of them


# --- devices ---------------------------------------------------------------


def input_devices() -> list[tuple[int, dict]]:
    import sounddevice as sd

    return [(i, d) for i, d in enumerate(sd.query_devices()) if d["max_input_channels"] > 0]


def default_input_index() -> int | None:
    import sounddevice as sd

    idx = sd.default.device[0]
    return idx if isinstance(idx, int) and idx >= 0 else None


def resolve_device(spec: str | None) -> int | None:
    """Turn an index or a case-insensitive name fragment into a device index.

    Returns None (the system default input) when `spec` is empty. Raises
    LookupError when nothing matches.
    """
    if spec is None or str(spec).strip() == "":
        return None
    spec = str(spec).strip()
    devices = input_devices()
    if spec.isdigit():
        idx = int(spec)
        if any(i == idx for i, _ in devices):
            return idx
        raise LookupError(f"no input device with index {idx}")
    matches = [i for i, d in devices if spec.lower() in d["name"].lower()]
    if not matches:
        raise LookupError(f"no input device matching {spec!r}")
    return matches[0]


# --- recording ------------------------------------------------------------


class Recorder:
    """Record an input device to a FLAC file as it happens.

    Audio is written to disk continuously by a background thread, so a crash
    or power loss mid-meeting only loses the last few seconds, and memory use
    stays flat however long the meeting runs. All input channels are mixed down
    to mono (an aggregate device puts your mic and the call audio on different
    channels).
    """

    def __init__(self, path: Path, device: int | None = None, max_seconds: float | None = None):
        self.path = Path(path)
        self.device = device
        self.max_seconds = max_seconds
        self.samplerate = SAMPLE_RATE
        self.channels = 1
        self.device_name = "default input"
        self.frames = 0
        self.level_db = -120.0  # loudness of the most recent block, dBFS
        self.last_sound = time.monotonic()  # last time the input was above the silence floor
        # Channels that carry the call (the loopback part of an aggregate device), and the
        # last time they had sound. Set watch_channels any time; None = never heard.
        self.watch_channels: list[int] = []
        self.last_call_sound: float | None = None
        self.error: Exception | None = None
        self._queue: queue.Queue = queue.Queue()
        self._stream = None
        self._writer: threading.Thread | None = None
        self._done = threading.Event()

    SILENCE_DB = -60.0

    @property
    def seconds(self) -> float:
        return self.frames / self.samplerate

    @property
    def running(self) -> bool:
        return not self._done.is_set()

    def start(self) -> None:
        import sounddevice as sd

        info = sd.query_devices(self.device, "input")
        self.device_name = info["name"]
        self.channels = max(1, min(MAX_CHANNELS, int(info["max_input_channels"])))
        # Record at 16 kHz when the device allows it (macOS resamples well); otherwise
        # at the device's own rate. Files are converted to 16 kHz when processed.
        try:
            sd.check_input_settings(self.device, channels=self.channels, samplerate=SAMPLE_RATE, dtype="float32")
            self.samplerate = SAMPLE_RATE
        except Exception:
            self.samplerate = int(info["default_samplerate"])

        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = sf.SoundFile(self.path, "w", samplerate=self.samplerate, channels=1, format="FLAC", subtype="PCM_16")
        self._writer = threading.Thread(target=self._write_loop, name="audio-writer", daemon=True)
        self._writer.start()
        self._stream = sd.InputStream(
            samplerate=self.samplerate,
            channels=self.channels,
            dtype="float32",
            device=self.device,
            callback=self._callback,
            finished_callback=self._done.set,
        )
        self._stream.start()

    def _callback(self, indata, frames, time_info, status) -> None:
        # Runs on PortAudio's thread: keep it short, never touch the disk here.
        mono = indata.mean(axis=1) if indata.shape[1] > 1 else indata[:, 0]
        self._queue.put(mono.copy())
        self.frames += frames
        rms = float(np.sqrt(np.mean(mono * mono))) if frames else 0.0
        self.level_db = 20 * math.log10(rms) if rms > 1e-6 else -120.0
        if self.level_db > self.SILENCE_DB:
            self.last_sound = time.monotonic()
        watch = [c for c in self.watch_channels if c < indata.shape[1]]
        if watch and frames and float(np.abs(indata[:, watch]).max()) > 10 ** (self.SILENCE_DB / 20):
            self.last_call_sound = time.monotonic()
        if self.max_seconds and self.seconds >= self.max_seconds:
            import sounddevice as sd

            raise sd.CallbackStop

    def _write_loop(self) -> None:
        last_flush = time.monotonic()
        while True:
            block = self._queue.get()
            if block is None:
                break
            try:
                self._file.write(block)
                if time.monotonic() - last_flush > 10:
                    self._file.flush()
                    last_flush = time.monotonic()
            except Exception as e:  # disk full, etc. -- surface it, keep draining
                self.error = e

    def stop(self) -> None:
        """Stop recording and finish the file. Safe to call more than once."""
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None
                self._done.set()
        if self._writer is not None:
            self._queue.put(None)
            self._writer.join()
            self._writer = None
            self._file.close()


def level_bar(db: float, width: int = 12) -> str:
    """A small text meter for -60..0 dBFS."""
    filled = int(round(width * min(1.0, max(0.0, (db + 60) / 60))))
    return "█" * filled + "·" * (width - filled)


# --- loading files ------------------------------------------------------


def load_audio(path: str | Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Load any audio/video file as mono float32 at `sample_rate`.

    WAV/FLAC/OGG/MP3 are read directly; anything else (m4a, mp4, webm...) goes
    through ffmpeg.
    """
    path = Path(path)
    try:
        audio, sr = sf.read(path, dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
    except (sf.LibsndfileError, RuntimeError):
        return _load_with_ffmpeg(path, sample_rate)
    return resample(audio, sr, sample_rate)


def _load_with_ffmpeg(path: Path, sample_rate: int) -> np.ndarray:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(f"can't read {path.name}: install ffmpeg (brew install ffmpeg) for this format")
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", str(sample_rate), "-"]
    out = subprocess.run(cmd, capture_output=True, check=False)
    if out.returncode != 0:
        raise RuntimeError(f"ffmpeg could not decode {path.name}: {out.stderr.decode(errors='replace').strip()}")
    return np.frombuffer(out.stdout, dtype=np.float32).copy()


def resample(audio: np.ndarray, orig_sr: int, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    if orig_sr == target_sr:
        return audio
    from scipy.signal import resample_poly

    g = gcd(int(orig_sr), int(target_sr))
    return resample_poly(audio, target_sr // g, orig_sr // g).astype(np.float32)
