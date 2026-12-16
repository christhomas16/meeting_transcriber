"""Write transcripts to disk: Markdown for reading / pasting into an LLM, JSON for tools."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from .transcript import Transcript, Utterance, Word

JSON_VERSION = 1


def fmt_time(seconds: float, long: bool = False) -> str:
    """`MM:SS`, or `H:MM:SS` when `long` (use one style per transcript)."""
    s = max(0, int(round(seconds)))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if long else f"{m + 60 * h:02d}:{s:02d}"


def render_markdown(t: Transcript) -> str:
    long = t.duration >= 3600
    speakers = t.speakers
    lines = [
        f"# Meeting transcript — {t.created.strftime('%A, %B %-d, %Y, %-I:%M %p')}",
        "",
        f"- Duration: {fmt_time(t.duration, long=True)}",
        f"- Speakers: {len(speakers)}" + (f" ({', '.join(speakers)})" if speakers else ""),
        f"- Transcription: {t.asr_model}",
    ]
    if t.diarization_model:
        lines.append(f"- Speaker detection: {t.diarization_model}")
    lines += ["", "---", ""]
    if not t.utterances:
        lines.append("_No speech was detected in this recording._")
    for u in t.utterances:
        lines += [f"**{u.speaker}** ({fmt_time(u.start, long)})", u.text, ""]
    return "\n".join(lines).rstrip() + "\n"


def to_dict(t: Transcript) -> dict:
    return {
        "version": JSON_VERSION,
        "created": t.created.isoformat(timespec="seconds"),
        "duration": round(t.duration, 2),
        "source_audio": t.source_audio,
        "asr_model": t.asr_model,
        "diarization_model": t.diarization_model,
        "speakers": t.speakers,
        "timings": {k: round(v, 1) for k, v in t.timings.items()},
        "utterances": [
            {**asdict(u), "start": round(u.start, 2), "end": round(u.end, 2)} for u in t.utterances
        ],
        "words": [
            {"text": w.text, "start": round(w.start, 2), "end": round(w.end, 2), "speaker": w.speaker}
            for w in t.words
        ],
    }


def from_dict(d: dict) -> Transcript:
    return Transcript(
        utterances=[Utterance(**u) for u in d["utterances"]],
        words=[Word(**w) for w in d.get("words", [])],
        duration=d["duration"],
        created=datetime.fromisoformat(d["created"]),
        asr_model=d["asr_model"],
        diarization_model=d.get("diarization_model"),
        source_audio=d.get("source_audio"),
        timings=d.get("timings", {}),
    )


def write_transcript(t: Transcript, folder: Path) -> dict[str, Path]:
    """Write transcript.md and transcript.json into `folder`; return their paths."""
    folder.mkdir(parents=True, exist_ok=True)
    md = folder / "transcript.md"
    js = folder / "transcript.json"
    md.write_text(render_markdown(t), encoding="utf-8")
    js.write_text(json.dumps(to_dict(t), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"markdown": md, "json": js}


def read_transcript_text(path: Path) -> str:
    """Text of any saved transcript (new .md/.json, or the old .txt format) for summarizing."""
    if path.is_dir():
        path = path / "transcript.md"
    if path.suffix == ".json":
        return render_markdown(from_dict(json.loads(path.read_text(encoding="utf-8"))))
    return path.read_text(encoding="utf-8")
