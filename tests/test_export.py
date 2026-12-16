import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from transcriber.export import fmt_time, from_dict, read_transcript_text, render_markdown, to_dict, write_transcript
from transcriber.transcript import Transcript, Utterance, Word


def sample(duration=125.0):
    return Transcript(
        utterances=[Utterance("Speaker 1", 1.2, 3.0, "Hello there."), Utterance("Speaker 2", 64.0, 65.0, "Hi!")],
        words=[Word("Hello", 1.2, 1.6, "Speaker 1"), Word("there.", 1.6, 3.0, "Speaker 1"), Word("Hi!", 64.0, 65.0, "Speaker 2")],
        duration=duration,
        created=datetime(2026, 12, 15, 14, 30),
        asr_model="asr-x",
        diarization_model="diar-y",
    )


class Export(unittest.TestCase):
    def test_fmt_time(self):
        self.assertEqual(fmt_time(65), "01:05")
        self.assertEqual(fmt_time(3725), "62:05")
        self.assertEqual(fmt_time(3725, long=True), "1:02:05")

    def test_markdown_lists_speakers_and_turns(self):
        md = render_markdown(sample())
        self.assertIn("Tuesday, December 15, 2026, 2:30 PM", md)
        self.assertIn("- Speakers: 2 (Speaker 1, Speaker 2)", md)
        self.assertIn("**Speaker 2** (01:04)\nHi!", md)

    def test_long_meeting_uses_hours(self):
        self.assertIn("**Speaker 2** (0:01:04)", render_markdown(sample(duration=4000)))

    def test_json_round_trip(self):
        t = sample()
        back = from_dict(json.loads(json.dumps(to_dict(t))))
        self.assertEqual(back.utterances, t.utterances)
        self.assertEqual(back.words, t.words)
        self.assertEqual(back.created, t.created)

    def test_write_and_read_back(self):
        with tempfile.TemporaryDirectory() as d:
            paths = write_transcript(sample(), Path(d))
            self.assertTrue(paths["markdown"].exists() and paths["json"].exists())
            self.assertIn("Hello there.", read_transcript_text(Path(d)))
            self.assertIn("Hello there.", read_transcript_text(paths["json"]))

    def test_empty_transcript(self):
        t = sample()
        t.utterances, t.words = [], []
        self.assertIn("No speech was detected", render_markdown(t))


if __name__ == "__main__":
    unittest.main()
