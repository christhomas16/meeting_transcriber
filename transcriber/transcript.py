"""Plain data types shared by the pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class Word:
    """One recognized word with its timing (seconds) and, once aligned, its speaker."""

    text: str
    start: float
    end: float
    speaker: str | None = None


@dataclass
class SpeakerTurn:
    """A diarization segment: `speaker` is talking between `start` and `end`."""

    start: float
    end: float
    speaker: str


@dataclass
class Utterance:
    """Consecutive words from one speaker, as shown in the transcript."""

    speaker: str
    start: float
    end: float
    text: str


@dataclass
class Transcript:
    utterances: list[Utterance]
    words: list[Word]
    duration: float
    created: datetime
    asr_model: str
    diarization_model: str | None = None
    source_audio: str | None = None
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def speakers(self) -> list[str]:
        """Speaker labels in order of first appearance."""
        return list(dict.fromkeys(u.speaker for u in self.utterances))

    @property
    def text(self) -> str:
        return "\n".join(f"{u.speaker}: {u.text}" for u in self.utterances)
