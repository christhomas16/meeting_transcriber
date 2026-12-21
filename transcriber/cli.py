"""Command line: record a meeting (default), transcribe a file, or summarize a transcript."""

from __future__ import annotations

import argparse
import os
import re
import select
import shutil
import signal
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

from . import asr, audio, diarize, routing
from .export import fmt_time, read_transcript_text
from .models import Prefetch
from .pipeline import Options, transcribe_file

PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = PROJECT_DIR / "transcriptions"
# Name fragment of the input to record from when --device isn't given: an aggregate
# device that combines your mic with the call audio (e.g. via BlackHole).
DEFAULT_DEVICE = os.environ.get("MEETING_DEVICE", "Aggregate")
SILENCE_WARNING_AFTER = 60  # seconds
CALL_SILENCE_WARNING_AFTER = 120  # seconds without call audio (others may just be quiet)
# A meeting folder as first created ("2026-12-15_1430", or "-2" for a second one that
# minute), before it's named after its topic ("2026-12-15_1430 Spring Launch Budget").
UNTITLED_FOLDER = re.compile(r"\d{4}-\d{2}-\d{2}_\d{4}(-\d+)?")


class _WindowClosed(Exception):
    """The Terminal window was closed (SIGHUP) or the process was asked to quit (SIGTERM)."""


# Keys that turn the volume up (+1) or down (-1); the arrows in both Terminal key modes.
_VOLUME_KEYS = {b"\x1b[A": 1, b"\x1bOA": 1, b"\x1b[B": -1, b"\x1bOB": -1,
                b"+": 1, b"=": 1, b"-": -1, b"_": -1}


def volume_steps(data: bytes) -> int:
    """Net volume steps in the keys typed (↑/+ up, ↓/- down); everything else is ignored."""
    steps, i = 0, 0
    while i < len(data):
        for key, step in _VOLUME_KEYS.items():
            if data.startswith(key, i):
                steps += step
                i += len(key)
                break
        else:
            i += 1
    return steps


class BypassWatch:
    """Turns the repeated "is an app skipping the recording?" checks into one-time messages.

    An app has to be seen twice in a row (about 4 s) before it's reported, so a short
    sound such as a notification doesn't cause a warning. Each app is reported once.
    """

    def __init__(self):
        self.reported: dict[str, routing.Bypass] = {}
        self.active = False  # an app is skipping the recording right now
        self._streak: dict[str, int] = {}
        self._cleared_at: float | None = None

    def update(self, found: dict[str, routing.Bypass], now: float) -> list[str]:
        """Record one check; returns the warnings to show."""
        self._streak = {app: self._streak.get(app, 0) + 1 for app in found}
        messages = []
        for app, bypass in found.items():
            if self._streak[app] >= 2 and app not in self.reported:
                self.reported[app] = bypass
                messages.append(f"⚠️  {bypass.message}")
        active = any(n >= 2 for n in self._streak.values())
        if self.active and not active:
            self._cleared_at = now
        elif active:
            self._cleared_at = None
        self.active = active
        return messages

    def fixed(self, last_call_sound: float | None) -> bool:
        """True once, when call audio arrives after a reported app stopped skipping the recording."""
        if self._cleared_at is not None and last_call_sound is not None and last_call_sound > self._cleared_at:
            self._cleared_at = None
            return True
        return False

    def summary(self, got_call_audio: bool) -> list[str]:
        """Lines for the end of the recording."""
        lines = []
        for b in self.reported.values():
            where = " + ".join(b.devices)
            if not got_call_audio:
                lines.append(f"⚠️  No call audio reached the recording: {b.app} played to {where}. {b.advice}")
            else:
                line = f"⚠️  For part of the meeting {b.app} played to {where}, so that part only has what your mic picked up."
                lines.append(f"{line} {b.advice}" if self.active else line)
        return lines


class _Keys:
    """Read single keys from the Terminal without waiting for Enter. Ctrl+C still works."""

    def __init__(self):
        self.fd: int | None = None
        self._saved = None

    def __enter__(self):
        try:
            import termios
            import tty

            if sys.stdin.isatty():
                fd = sys.stdin.fileno()
                self._saved = termios.tcgetattr(fd)
                tty.setcbreak(fd)
                self.fd = fd
        except Exception:
            self.fd = None
        return self

    def __exit__(self, *exc):
        if self.fd is not None:
            try:
                import termios

                termios.tcsetattr(self.fd, termios.TCSANOW, self._saved)
            except Exception:
                pass  # the window may already be gone
            self.fd = None

    def wait(self, timeout: float) -> bytes:
        """Wait up to `timeout` seconds; return whatever was typed."""
        if self.fd is None:
            time.sleep(timeout)
            return b""
        ready, _, _ = select.select([self.fd], [], [], timeout)
        return os.read(self.fd, 64) if ready else b""


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="./run.sh",
        description="Record a meeting and get a speaker-labeled transcript. Runs entirely on this Mac.",
        epilog=(
            "examples:\n"
            "  ./run.sh                                   record; press Ctrl+C when the meeting ends\n"
            "  ./run.sh --summary                         ...and write an AI summary with Ollama\n"
            "  ./run.sh --file call.m4a                   transcribe an existing recording\n"
            "  ./run.sh --summarize transcriptions/2026-12-15_1430\n"
            "  ./run.sh --add-titles                      name older meeting folders after their topic\n"
            "  ./run.sh --fix-spelling                    apply words.txt to the transcripts you have\n"
            "  ./run.sh --list-devices"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    src = p.add_argument_group("what to do")
    src.add_argument("--file", "--from-audio", metavar="PATH", help="transcribe an audio/video file instead of recording")
    src.add_argument("--summarize", "--from-transcript", metavar="PATH", help="summarize an existing transcript (folder, .md, .json or old .txt) and exit")
    src.add_argument("--add-titles", action="store_true", help="name meeting folders that have no title yet after their topic, and exit")
    src.add_argument("--fix-spelling", action="store_true", help="apply your spelling fixes (words.txt) to existing transcripts and folder names, and exit")
    src.add_argument("--list-devices", action="store_true", help="list audio inputs and exit")
    src.add_argument("--download-models", action="store_true", help="download the models now (about 4.5 GB) and exit")

    rec = p.add_argument_group("recording")
    rec.add_argument("--device", metavar="NAME|INDEX", help=f"input to record from (default: {DEFAULT_DEVICE!r} if present, else the system default; 'default' forces the system default)")
    rec.add_argument("--max-minutes", type=float, default=180, help="stop recording automatically after this long (default: 180)")

    tx = p.add_argument_group("transcription")
    tx.add_argument("--fast", action="store_true", help=f"use {asr.FAST_MODEL.split('/')[-1]}: 3-4x faster, slightly less accurate")
    tx.add_argument("--asr-model", metavar="REPO", help=f"speech model (default: {asr.ACCURATE_MODEL}; for languages it lacks: {asr.MULTILINGUAL_MODEL})")
    tx.add_argument("--no-diarize", action="store_true", help="don't identify speakers (single-speaker transcript)")
    tx.add_argument("--language", default="en", help="spoken language code, or 'auto' (default: en)")
    tx.add_argument("--verbatim", action="store_true", help="keep fillers (uh, um) and repeated words")

    out = p.add_argument_group("output")
    out.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help="where meeting folders go (default: ./transcriptions)")
    out.add_argument("--no-title", dest="title", action="store_false",
                     help="don't add a short topic to the folder name (that uses a local Ollama model)")
    out.add_argument("--summary", action="store_true", help="also write summary.md with a local Ollama model")
    out.add_argument("--ollama-model", metavar="NAME", help="Ollama model for titles and summaries (default: best installed)")
    out.add_argument("--copy", action="store_true", help="copy the transcript to the clipboard when done")
    out.add_argument("--debug", action="store_true", help="show full error details")

    # Accepted for compatibility with the old run.sh; meeting capture is now the only mode.
    p.add_argument("--meeting", "--modern", action="store_true", help=argparse.SUPPRESS)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.list_devices:
            return list_devices()
        if args.summarize:
            return summarize_existing(Path(args.summarize), args.ollama_model)
        if args.add_titles:
            return add_titles(args.output_dir, args.ollama_model)
        if args.fix_spelling:
            return fix_spelling(args.output_dir)
        opts = Options(
            asr_model=args.asr_model or (asr.FAST_MODEL if args.fast else asr.ACCURATE_MODEL),
            diarization_model=None if args.no_diarize else diarize.DIARIZATION_MODEL,
            language=args.language,
            verbatim=args.verbatim,
        )
        models = [m for m in (opts.asr_model, opts.diarization_model) if m]
        if args.download_models:
            return download_models(models)
        if args.file:
            return transcribe_existing(Path(args.file), args, opts, models)
        return record_meeting(args, opts, models)
    except KeyboardInterrupt:
        print("\nStopped.")
        return 130
    except Exception as e:
        if args.debug:
            traceback.print_exc()
        print(f"\n❌ {e}", file=sys.stderr)
        return 1


# --- commands --------------------------------------------------------------


def list_devices() -> int:
    default = audio.default_input_index()
    print("Audio inputs:")
    for i, d in audio.input_devices():
        mark = "  ← system default" if i == default else ""
        print(f"  [{i}] {d['name']}  ({d['max_input_channels']} ch, {int(d['default_samplerate'])} Hz){mark}")
    print(f"\nRecord from one with --device NAME or --device INDEX (default: {DEFAULT_DEVICE!r} if present).")
    return 0


def download_models(models: list[str]) -> int:
    pf = Prefetch(models)
    if not pf.missing:
        print("✅ All models are already downloaded.")
        return 0
    print(f"⬇️  Downloading {', '.join(pf.missing)} …")
    pf.start().wait()
    for m in models:
        pf.path(m)  # raises with the reason if a download failed
    print("✅ Models ready.")
    return 0


def record_meeting(args, opts: Options, models: list[str]) -> int:
    device = pick_device(args.device)
    started = datetime.now()
    folder = new_meeting_folder(args.output_dir, started)
    audio_path = folder / "audio.flac"

    prefetch = Prefetch(models).start()
    recorder = audio.Recorder(audio_path, device=device, max_seconds=args.max_minutes * 60)
    try:
        recorder.start()
    except Exception:
        recorder.stop()
        shutil.rmtree(folder, ignore_errors=True)
        raise

    # Send the Mac's sound into the loopback (e.g. BlackHole) so the call is recorded.
    call = routing.CallAudio(recorder.device_name)
    call_note = call.start()
    recorder.watch_channels = call.channels

    print("─" * 64)
    print(f"🎙️  Recording from {recorder.device_name} ({recorder.channels} ch, {recorder.samplerate} Hz)")
    if call_note:
        print(f"   {call_note}")
    print(f"   Saving to {display(audio_path)} as it records.")
    print(f"   Press Ctrl+C when the meeting ends. (Auto-stop after {args.max_minutes:g} min.)")
    if sys.stdin.isatty() and call.volume() is not None:
        print("   Press ↑ / ↓ in this window to change your speaker volume.")
    if prefetch.missing:
        print("   First run: downloading the speech models in the background (~4.5 GB).")
    print("─" * 64)

    def window_closed(signum, frame):
        raise _WindowClosed

    previous = {sig: signal.signal(sig, window_closed) for sig in (signal.SIGHUP, signal.SIGTERM)}
    closed = False
    watch = BypassWatch()
    try:
        with _Keys() as keys:
            _show_recording_status(recorder, call, keys, watch)
    except KeyboardInterrupt:
        pass
    except _WindowClosed:
        closed = True
    finally:
        recorder.stop()
        call.restore()
        for sig, handler in previous.items():
            signal.signal(sig, handler)

    if closed:
        # No terminal left to talk to: finish the transcript quietly in the background.
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 1)
        os.dup2(devnull, 2)
        if recorder.seconds < 1:
            shutil.rmtree(folder, ignore_errors=True)
            return 1
        return _process(audio_path, folder, args, opts, prefetch, created=started)
    print()

    if recorder.error:
        print(f"⚠️  Problem writing the recording: {recorder.error}", file=sys.stderr)
    if recorder.seconds < 1:
        print("Nothing was recorded.")
        shutil.rmtree(folder, ignore_errors=True)
        return 1
    print(f"💾 Saved {fmt_time(recorder.seconds, long=True)} of audio: {display(audio_path)}")
    if time.monotonic() - recorder.last_sound > recorder.seconds - 1:
        print("⚠️  The input was silent the whole time — check the device (./run.sh --list-devices).")
    elif watch.reported:
        for line in watch.summary(got_call_audio=recorder.last_call_sound is not None):
            print(line)
    elif call.channels and recorder.last_call_sound is None:
        print("⚠️  No call audio reached the recording, only your microphone. In Zoom/Teams/Meet,")
        print("   set the speaker to the system default (\"Same as System\").")
    return _process(audio_path, folder, args, opts, prefetch, created=started)


def transcribe_existing(path: Path, args, opts: Options, models: list[str]) -> int:
    if not path.exists():
        raise FileNotFoundError(f"no such file: {path}")
    # A recording made by this tool already has its folder; otherwise make one named after the file.
    ours = path.name.startswith("audio.") and Path(args.output_dir).resolve() in path.resolve().parents
    folder = path.parent if ours else args.output_dir / path.stem
    prefetch = Prefetch(models).start()
    if prefetch.missing:
        print("First run: downloading the speech models (~4.5 GB)…")
    return _process(path, folder, args, opts, prefetch)


def _process(audio_path: Path, folder: Path, args, opts: Options, prefetch: Prefetch, created=None) -> int:
    print(f"\n⚙️  Processing {display(audio_path)}")
    started = time.monotonic()
    try:
        transcript = transcribe_file(audio_path, folder, opts, prefetch, created=created)
    except KeyboardInterrupt:
        print("\n\n⏹  Processing stopped. The recording is safe; finish it later with:")
        print(f"   ./run.sh --file {display(audio_path)}")
        return 130
    except Exception:
        print(f"\n⚠️  Processing failed. The recording is safe; retry with:\n   ./run.sh --file {display(audio_path)}", file=sys.stderr)
        raise

    took = time.monotonic() - started
    if args.title:
        folder = add_title(folder, args.ollama_model)
    md = folder / "transcript.md"
    print(f"\n✅ Transcript: {display(md)}")
    n = len(transcript.speakers)
    print(f"   {n} speaker{'' if n == 1 else 's'} · {fmt_time(transcript.duration, long=True)} of audio · processed in {fmt_time(took)}")

    if args.copy:
        copy_to_clipboard(md.read_text(encoding="utf-8"))
        print("📋 Copied to the clipboard.")
    if args.summary:
        write_summary(md, folder / "summary.md", args.ollama_model)
    return 0


def summarize_existing(path: Path, model: str | None) -> int:
    if not path.exists():
        raise FileNotFoundError(f"no such file or folder: {path}")
    if path.is_dir():
        out = path / "summary.md"
    elif path.name.startswith("transcript."):
        out = path.parent / "summary.md"
    else:  # old-style meeting-transcription-*.txt
        out = path.with_name(path.stem.replace("transcription", "summary") + "-new.md")
    return 0 if write_summary(path, out, model) else 1


def fix_spelling(root: Path) -> int:
    """Apply words.txt to every meeting folder: transcripts, summary and folder name."""
    from . import spelling

    fixes = spelling.load()
    if not fixes:
        if not spelling.WORDS_FILE.exists():
            spelling.WORDS_FILE.write_text(spelling.TEMPLATE, encoding="utf-8")
        print(f"No spelling fixes yet. Add lines like  Akme -> Acme  to {display(spelling.WORDS_FILE)}, then run this again.")
        return 1
    fixed = 0
    for folder in sorted(f for f in root.iterdir() if f.is_dir()) if root.is_dir() else []:
        new, files = spelling.fix_folder(folder, fixes)
        if files or new != folder:
            fixed += 1
            print(f"✏️  {new.name}" + (f"   (was: {folder.name})" if new != folder else ""))
    print(f"✅ Fixed {fixed} meeting folder{'' if fixed == 1 else 's'}." if fixed
          else "Nothing to fix: your transcripts already use these spellings.")
    return 0


def add_titles(root: Path, model: str | None) -> int:
    """Title every finished meeting folder that doesn't have one yet."""
    from .summarize import OllamaError, pick_model

    folders = sorted(f for f in root.iterdir() if f.is_dir() and UNTITLED_FOLDER.fullmatch(f.name)
                     and (f / "transcript.md").exists()) if root.is_dir() else []
    if not folders:
        print("Every finished meeting folder already has a title.")
        return 0
    try:
        model = pick_model(model)
    except OllamaError as e:
        print(f"❌ {e}", file=sys.stderr)
        return 1
    print(f"Naming {len(folders)} meeting folder{'' if len(folders) == 1 else 's'} with {model} (local, via Ollama)…")
    named = sum(add_title(f, model, label=f.name) != f for f in folders)
    print(f"\n✅ Named {named} of {len(folders)}. They're in {display(root)}")
    return 0 if named == len(folders) else 1


def add_title(folder: Path, model: str | None = None, label: str = "the meeting") -> Path:
    """Add the meeting's topic to its folder name and transcript heading, e.g.
    '2026-12-15_1430' -> '2026-12-15_1430 Spring Launch Budget'.

    Uses the local Ollama model. On any problem the folder keeps its date-only name;
    returns the folder's path either way.
    """
    from .summarize import OllamaError, title

    md = folder / "transcript.md"
    if not UNTITLED_FOLDER.fullmatch(folder.name) or not md.exists():
        return folder
    print(f"\n🏷️  Naming {label}… ", end="", flush=True)
    started = time.monotonic()
    try:
        name, _ = title(read_transcript_text(md), model)
    except OllamaError as e:
        print(f"skipped: {e}")
        return folder
    except Exception as e:  # a title is a nicety; never lose the transcript over it
        print(f"skipped ({e.__class__.__name__}: {e})")
        return folder
    if not name:
        print("skipped: the model's answer wasn't a usable title.")
        return folder
    new = folder_with_title(folder, name)
    folder.rename(new)
    set_heading(new / "transcript.md", name)
    print(f"{name}  ({fmt_time(time.monotonic() - started)})")
    return new


def folder_with_title(folder: Path, name: str) -> Path:
    target, n = folder.with_name(f"{folder.name} {name}"), 2
    while target.exists():
        target = folder.with_name(f"{folder.name} {name} {n}")
        n += 1
    return target


def set_heading(md: Path, name: str) -> None:
    """'# Meeting transcript — Wednesday, …' -> '# Spring Launch Budget — Wednesday, …'."""
    prefix = "# Meeting transcript — "
    text = md.read_text(encoding="utf-8")
    if text.startswith(prefix):
        md.write_text(f"# {name} — {text[len(prefix):]}", encoding="utf-8")


def write_summary(transcript_path: Path, out: Path, model: str | None) -> bool:
    from .summarize import OllamaError, pick_model, speed_warning, summarize

    text = read_transcript_text(transcript_path)
    print("\n📝 Summary\n" + "─" * 64)
    try:
        model = pick_model(model)
        print(f"(using {model} via Ollama)")
        if warning := speed_warning(model):
            print(f"⚠️  {warning}")
        summary, used = summarize(text, model, stream_to=lambda t: print(t, end="", flush=True))
    except OllamaError as e:
        print(f"⚠️  No summary: {e}")
        return False
    print("\n" + "─" * 64)
    out.write_text(f"{summary}\n\n---\n_Summary by {used} (local, via Ollama) from {transcript_path.name}._\n", encoding="utf-8")
    print(f"✅ Summary: {display(out)}")
    return True


# --- helpers ---------------------------------------------------------------


def pick_device(spec: str | None) -> int | None:
    if spec and spec.lower() == "default":
        return None
    if spec:
        return audio.resolve_device(spec)  # explicit choice: fail loudly if it's missing
    try:
        return audio.resolve_device(DEFAULT_DEVICE)
    except LookupError:
        default = audio.default_input_index()
        name = dict(audio.input_devices()).get(default, {}).get("name", "the system default input")
        print(f"⚠️  No {DEFAULT_DEVICE!r} input found; recording from {name}.")
        print("   Only your microphone will be captured. Run ./run.sh --list-devices to choose another input.")
        return None


def new_meeting_folder(root: Path, when: datetime) -> Path:
    base = root / when.strftime("%Y-%m-%d_%H%M")
    folder, n = base, 2
    while folder.exists():
        folder = base.with_name(f"{base.name}-{n}")
        n += 1
    folder.mkdir(parents=True)
    return folder


def _show_recording_status(recorder: audio.Recorder, call: routing.CallAudio, keys: _Keys | None = None,
                           watch: BypassWatch | None = None) -> None:
    watch = watch or BypassWatch()
    tty = sys.stdout.isatty()
    last_print = 0.0
    started = time.monotonic()
    last_check, problem = 0.0, ""
    volume = call.volume() if keys and keys.fd is not None else None
    while recorder.running:
        steps = volume_steps(keys.wait(0.5)) if keys else (time.sleep(0.5) or 0)
        if steps:
            volume = call.change_volume(steps)
        now = time.monotonic()
        if now - last_check > 2:  # did the sound output move (e.g. headphones plugged in)?
            last_check = now
            new_problem = call.problem()
            if new_problem and new_problem != problem:
                print(f"\n⚠️  {new_problem[0].upper() + new_problem[1:]}. Switch it back to keep recording the call.", flush=True)
            problem = new_problem
            # Is a meeting app playing straight to a speaker, skipping the recording?
            for message in watch.update({} if problem else call.bypasses(), now):
                print(f"\n{message}", flush=True)
            if keys and keys.fd is not None:
                volume = call.volume()  # also picks up changes made elsewhere
        if watch.fixed(recorder.last_call_sound):
            print("\n✅ Call audio is reaching the recording now.", flush=True)
        quiet_for = now - recorder.last_sound
        call_quiet_for = now - (recorder.last_call_sound or started)
        if problem or watch.active:
            warn = "  ⚠️  call not recorded"
        elif quiet_for > SILENCE_WARNING_AFTER:
            warn = f"  ⚠️  no sound for {fmt_time(quiet_for)}"
        elif call.channels and call_quiet_for > CALL_SILENCE_WARNING_AFTER:
            warn = f"  ⚠️  no call audio for {fmt_time(call_quiet_for)}"
        else:
            warn = ""
        speaker = f"  🔊 {round(volume * 100)}%" if volume is not None else ""
        line = f"● REC {fmt_time(recorder.seconds, long=True)}  {audio.level_bar(recorder.level_db)} {recorder.level_db:4.0f} dB{speaker}{warn}"
        if tty:
            # Rewrite the line in place: clear it, then write. Line wrap is off while writing,
            # so a line wider than the window (emoji take two columns) is cut at the edge
            # instead of spilling onto a new row, which would scroll on every update.
            print(f"\r\x1b[?7l\x1b[K{line}\x1b[?7h", end="", flush=True)
        elif now - last_print > 300:
            print(line, flush=True)
            last_print = now
    if recorder.seconds >= (recorder.max_seconds or float("inf")) - 1:
        print(f"\n⏱  Reached the {recorder.max_seconds / 60:g}-minute limit; stopped recording.")


def copy_to_clipboard(text: str) -> None:
    subprocess.run(["pbcopy"], input=text.encode("utf-8"), check=False)


def display(path: Path) -> str:
    """Path relative to the current folder when possible, for shorter messages."""
    try:
        return str(Path(path).resolve().relative_to(Path.cwd()))
    except ValueError:
        return str(path)
