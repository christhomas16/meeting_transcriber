import tempfile
import unittest
from pathlib import Path
from unittest import mock

from transcriber import cli, summarize

HEADING = "# Meeting transcript — Tuesday, December 15, 2026, 2:30 PM\n\n**Speaker 1** (00:00)\nHello.\n"


class CleanTitle(unittest.TestCase):
    def test_keeps_a_good_answer(self):
        self.assertEqual(summarize.clean_title("Spring Launch Budget"), "Spring Launch Budget")

    def test_strips_quotes_labels_markdown_and_extra_lines(self):
        self.assertEqual(summarize.clean_title('"Budget Review"'), "Budget Review")
        self.assertEqual(summarize.clean_title("Title: **Q4 Roadmap Sync**\n\nThis meeting covered…"), "Q4 Roadmap Sync")
        self.assertEqual(summarize.clean_title("'Launch Plan'."), "Launch Plan")

    def test_safe_for_a_folder_name(self):
        self.assertEqual(summarize.clean_title("Billing / Payments: Status"), "Billing Payments Status")
        self.assertEqual(summarize.clean_title("R&D Check-in"), "R&D Check-in")

    def test_long_or_empty_answers(self):
        self.assertEqual(summarize.clean_title("One Two Three Four Five Six Seven"), "One Two Three Four Five")
        self.assertLessEqual(len(summarize.clean_title("Supercalifragilistic " * 5)), 48)
        self.assertIsNone(summarize.clean_title(""))
        self.assertIsNone(summarize.clean_title('  "" \n'))


class Excerpt(unittest.TestCase):
    def test_short_text_is_unchanged(self):
        self.assertEqual(summarize.excerpt("abc\ndef", 100), "abc\ndef")

    def test_long_text_is_sampled_from_start_to_end(self):
        text = "".join(f"line {i:05d}\n" for i in range(20000))
        out = summarize.excerpt(text, 6000)
        self.assertLessEqual(len(out), 6000)
        self.assertTrue(out.startswith("line 00000"))
        self.assertIn("line 19", out)  # reaches the end of the meeting
        for piece in out.split("\n…\n"):
            self.assertTrue(piece.startswith("line "))  # passages begin at a line


class FolderTitles(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def meeting(self, name, transcript=True):
        folder = self.root / name
        folder.mkdir()
        (folder / "audio.flac").write_bytes(b"")
        if transcript:
            (folder / "transcript.md").write_text(HEADING, encoding="utf-8")
        return folder

    def titled(self, answer="Spring Launch Budget"):
        return mock.patch.object(summarize, "title", return_value=(answer, "model"))

    def test_renames_the_folder_and_sets_the_heading(self):
        folder = self.meeting("2026-12-15_1430")
        with self.titled():
            new = cli.add_title(folder)
        self.assertEqual(new.name, "2026-12-15_1430 Spring Launch Budget")
        self.assertFalse(folder.exists())
        self.assertTrue((new / "audio.flac").exists())
        self.assertTrue((new / "transcript.md").read_text(encoding="utf-8").startswith(
            "# Spring Launch Budget — Tuesday, December 15, 2026, 2:30 PM"))

    def test_never_overwrites_another_folder(self):
        self.meeting("2026-12-15_1430 Spring Launch Budget")
        folder = self.meeting("2026-12-15_1430-2")
        with self.titled():
            self.assertEqual(cli.add_title(folder).name, "2026-12-15_1430-2 Spring Launch Budget")
        folder = self.meeting("2026-12-15_1430")
        with self.titled():
            self.assertEqual(cli.add_title(folder).name, "2026-12-15_1430 Spring Launch Budget 2")

    def test_keeps_the_date_name_when_titling_fails(self):
        folder = self.meeting("2026-12-15_1430")
        with mock.patch.object(summarize, "title", side_effect=summarize.OllamaError("Ollama isn't reachable")):
            self.assertEqual(cli.add_title(folder), folder)
        with self.titled(None):
            self.assertEqual(cli.add_title(folder), folder)
        self.assertTrue(folder.exists())
        self.assertTrue((folder / "transcript.md").read_text(encoding="utf-8").startswith("# Meeting transcript — "))

    def test_leaves_titled_and_unfinished_folders_alone(self):
        titled = self.meeting("2026-12-15_1430 Budget Review")
        recording = self.meeting("2026-12-15_1600", transcript=False)  # still recording
        other = self.meeting("my-call")  # from --file, named after the audio file
        with mock.patch.object(summarize, "title") as title:
            for folder in (titled, recording, other):
                self.assertEqual(cli.add_title(folder), folder)
        title.assert_not_called()

    def test_add_titles_names_only_finished_untitled_folders(self):
        self.meeting("2026-12-14_0900")
        self.meeting("2026-12-14_1100 Website Redesign")
        self.meeting("2026-12-15_1600", transcript=False)
        (self.root / "Icon\r").write_bytes(b"")  # Finder's custom-icon file
        with self.titled("Hiring Plan Review"), mock.patch.object(summarize, "pick_model", return_value="model"):
            self.assertEqual(cli.add_titles(self.root, None), 0)
        self.assertEqual(sorted(p.name for p in self.root.iterdir() if p.is_dir()), [
            "2026-12-14_0900 Hiring Plan Review",
            "2026-12-14_1100 Website Redesign",
            "2026-12-15_1600",
        ])


if __name__ == "__main__":
    unittest.main()
