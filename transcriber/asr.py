"""Speech recognition: audio -> timed words, running on the Apple GPU via MLX."""

from __future__ import annotations

import numpy as np

from .transcript import Word

# Most accurate open model on the Open ASR Leaderboard (Dec 2026), with word timestamps.
ACCURATE_MODEL = "CohereLabs/cohere-transcribe-2.0"
# 0.45B sibling: 3-4x faster on an M1 Pro, still more accurate than Parakeet v3.
FAST_MODEL = "CohereLabs/cohere-transcribe-2.0-nano"
# 25 European languages, for anything the Cohere models don't cover (--asr-model).
MULTILINGUAL_MODEL = "mlx-community/parakeet-tdt-0.6b-v3"


class SpeechRecognizer:
    def __init__(self, model_path: str, model_id: str, language: str = "en", verbatim: bool = False):
        from mlx_audio.stt import load
        from mlx_audio.utils import get_model_name_parts

        self.model_id = model_id
        self.language = None if language == "auto" else language
        self.verbatim = verbatim
        # Loading from the local cache folder (named after a commit hash), so tell the
        # loader the model's real name: some configs (Parakeet) don't state their type.
        self.model = load(model_path, model_name_parts=get_model_name_parts(model_id))
        self.kind = type(self.model).__module__

    def transcribe(self, audio: np.ndarray) -> list[Word]:
        """`audio` is mono float32 at 16 kHz. Returns words in time order."""
        if audio.size == 0:
            return []
        if "cohere_asr" in self.kind:
            return self._cohere(audio)
        if "parakeet" in self.kind:
            return self._parakeet(audio)
        return self._generic(audio)

    def _cohere(self, audio: np.ndarray) -> list[Word]:
        out = self.model.generate(
            audio,
            language=self.language,
            transcript_mode="verbatim" if self.verbatim else "clean",
            word_timestamps=True,
        )
        timed = [Word(w["word"].strip(), float(w["start"]), float(w["end"])) for s in out.segments for w in s.get("words", [])]
        missed = out.unaligned_words or []
        if not missed:
            return [w for w in timed if w.text]
        # A few words can come back without timing; put them back where they were
        # spoken and give them times between their neighbours.
        total = len(timed) + len(missed)
        slots: list[Word | None] = [None] * total
        for m in missed:
            if 0 <= m["index"] < total:
                slots[m["index"]] = Word(m["text"].strip(), -1.0, -1.0)
        it = iter(timed)
        words = [s if s is not None else next(it, None) for s in slots]
        words = [w for w in words if w is not None and w.text]
        _interpolate_missing_times(words, len(audio) / 16000)
        return words

    def _parakeet(self, audio: np.ndarray) -> list[Word]:
        import mlx.core as mx

        # Long recordings are decoded in overlapping windows and stitched back together.
        result = self.model.generate(mx.array(audio), chunk_duration=120.0, overlap_duration=15.0)
        words: list[Word] = []
        for sentence in result.sentences:
            for tok in sentence.tokens:
                if tok.text.startswith(" ") or not words:
                    words.append(Word(tok.text.strip(), tok.start, tok.end))
                else:
                    words[-1].text += tok.text
                    words[-1].end = tok.end
        return [w for w in words if w.text]

    def _generic(self, audio: np.ndarray) -> list[Word]:
        out = self.model.generate(audio)
        words: list[Word] = []
        for seg in out.segments or []:
            if seg.get("words"):
                words += [Word(w.get("word", w.get("text", "")).strip(), w["start"], w["end"]) for w in seg["words"]]
                continue
            # No word timings: spread the segment's words evenly over its span.
            parts = seg.get("text", "").split()
            span = (seg["end"] - seg["start"]) / max(1, len(parts))
            words += [Word(p, seg["start"] + i * span, seg["start"] + (i + 1) * span) for i, p in enumerate(parts)]
        return [w for w in words if w.text]


def _interpolate_missing_times(words: list[Word], duration: float) -> None:
    i = 0
    while i < len(words):
        if words[i].start >= 0:
            i += 1
            continue
        j = i
        while j < len(words) and words[j].start < 0:
            j += 1
        lo = words[i - 1].end if i > 0 else 0.0
        hi = words[j].start if j < len(words) else duration
        step = max(0.0, hi - lo) / (j - i)
        for k in range(i, j):
            words[k].start = lo + (k - i) * step
            words[k].end = lo + (k - i + 1) * step
        i = j
