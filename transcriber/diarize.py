"""Speaker diarization ("who spoke when") with NVIDIA Nemotron 3 Diarization on MLX."""

from __future__ import annotations

import numpy as np

from .transcript import SpeakerTurn

DIARIZATION_MODEL = "mlx-community/Nemotron-3-Diarization"
MAX_SPEAKERS = 8  # a limit of the model
# Speaker-activity cutoff. 0.3 (vs the library's 0.5) attributed slightly more words
# correctly in our AMI meeting tests (5.06% vs 5.19% misattributed words).
THRESHOLD = 0.3


class Diarizer:
    def __init__(self, model_path: str, model_id: str = DIARIZATION_MODEL):
        from mlx_audio.vad import load

        self.model_id = model_id
        self.model = load(model_path, strict=True)

    def diarize(self, audio: np.ndarray) -> list[SpeakerTurn]:
        """`audio` is mono float32 at 16 kHz. Returns turns sorted by start time."""
        if audio.size == 0:
            return []
        out = self.model.generate(audio, sample_rate=16000, threshold=THRESHOLD)
        turns = [SpeakerTurn(float(s.start), float(s.end), str(s.speaker)) for s in out.segments if s.end > s.start]
        return sorted(turns, key=lambda t: t.start)
