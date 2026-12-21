"""Audio file -> speaker-attributed transcript on disk."""

from __future__ import annotations

import gc
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .align import align
from .audio import SAMPLE_RATE, load_audio
from .export import fmt_time, write_transcript
from .models import Prefetch
from .spelling import load as load_spelling_fixes
from .transcript import Transcript


@dataclass
class Options:
    asr_model: str
    diarization_model: str | None  # None: single speaker, skip diarization
    language: str = "en"
    verbatim: bool = False


@contextmanager
def step(label: str):
    """Print `label` with a running clock while the block runs, then how long it took."""
    start = time.monotonic()
    stop = threading.Event()
    tty = sys.stdout.isatty()

    def tick():
        while not stop.wait(1.0):
            print(f"\r   {label}… {fmt_time(time.monotonic() - start)}", end="", flush=True)

    ticker = threading.Thread(target=tick, daemon=True) if tty else None
    print(f"   {label}…", end="" if tty else "\n", flush=True)
    if ticker:
        ticker.start()
    result = {}
    ok = False
    try:
        yield result
        ok = True
    finally:
        stop.set()
        if ticker:
            ticker.join()
        took = time.monotonic() - start
        result["seconds"] = took
        note = f" — {result['note']}" if ok and result.get("note") else ""
        print(f"\r   {label} {'✓' if ok else '✗'} {fmt_time(took)}{note}" + " " * 10, flush=True)


def transcribe_file(
    audio_path: Path,
    out_dir: Path,
    opts: Options,
    prefetch: Prefetch,
    created: datetime | None = None,
) -> Transcript:
    timings: dict[str, float] = {}

    with step("Loading audio") as s:
        audio = load_audio(audio_path, SAMPLE_RATE)
        duration = len(audio) / SAMPLE_RATE
        s["note"] = f"{fmt_time(duration, long=duration >= 3600)} of audio"
    timings["load"] = s["seconds"]

    if prefetch.downloading:
        with step("Finishing model download"):
            prefetch.wait()
    asr_path = prefetch.path(opts.asr_model)

    turns = []
    if opts.diarization_model:
        from .diarize import Diarizer

        with step("Identifying speakers") as s:
            diarizer = Diarizer(str(prefetch.path(opts.diarization_model)), opts.diarization_model)
            turns = diarizer.diarize(audio)
            n = len({t.speaker for t in turns})
            s["note"] = f"{n} speaker{'' if n == 1 else 's'} found"
        timings["diarize"] = s["seconds"]
        del diarizer
        _free_gpu_memory()

    from .asr import SpeechRecognizer

    with step("Transcribing") as s:
        recognizer = SpeechRecognizer(str(asr_path), opts.asr_model, opts.language, opts.verbatim)
        words = recognizer.transcribe(audio)
        s["note"] = f"{len(words):,} words"
    timings["transcribe"] = s["seconds"]
    del recognizer
    _free_gpu_memory()

    transcript = Transcript(
        utterances=align(words, turns),
        words=words,
        duration=duration,
        created=created or datetime.fromtimestamp(Path(audio_path).stat().st_mtime),
        asr_model=opts.asr_model,
        diarization_model=opts.diarization_model,
        source_audio=str(audio_path),
        timings=timings,
    )
    if fixed := load_spelling_fixes().apply(transcript):
        print(f"   Spelling fixes from words.txt: {fixed}")
    write_transcript(transcript, out_dir)
    return transcript


def _free_gpu_memory() -> None:
    gc.collect()
    try:
        import mlx.core as mx

        mx.clear_cache()
    except Exception:
        pass
