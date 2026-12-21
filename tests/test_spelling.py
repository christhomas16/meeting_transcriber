import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

from transcriber import cli, spelling, summarize
from transcriber.transcript import Transcript, Utterance, Word

WORDS = """# comment
Akme -> Acme
Jon Smyth, John Smyth -> Jon Smith   # several wrong spellings
acme -> Acme                         # same word: ignored
no arrow here
"""


class Parse(unittest.TestCase):
    def setUp(self):
        self.fixes = spelling.parse(WORDS)

    def test_reads_rules_and_names(self):
        self.assertEqual(self.fixes.names, ["Acme", "Jon Smith"])
        self.assertEqual(len(self.fixes.rules), 3)
        self.assertFalse(spelling.parse("# nothing yet\n"))

    def test_whole_words_any_capitalization(self):
        self.assertEqual(self.fixes.text("akme and AKME, Akme's app."), "Acme and Acme, Acme's app.")
        self.assertEqual(self.fixes.text("Akmeville and Bakme"), "Akmeville and Bakme")
        self.assertEqual(self.fixes.text("Call John Smyth today"), "Call Jon Smith today")

    def test_counts_replacements(self):
        self.assertEqual(self.fixes.fix("Akme meets Akme")[1], 2)

    def test_fixes_words_and_utterances(self):
        t = Transcript(
            utterances=[Utterance("Speaker 1", 0, 2, "Welcome to Akme. I'm Jon Smyth.")],
            words=[Word("Akme.", 0, 1, "Speaker 1"), Word("Smyth.", 1, 2, "Speaker 1")],
            duration=2, created=datetime(2026, 12, 15, 14, 30), asr_model="m")
        self.assertEqual(self.fixes.apply(t), 2)
        self.assertEqual(t.utterances[0].text, "Welcome to Acme. I'm Jon Smith.")
        self.assertEqual(t.words[0].text, "Acme.")

    def test_missing_file_means_no_fixes(self):
        self.assertFalse(spelling.load(Path("/nonexistent/words.txt")))


class FixFolder(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.fixes = spelling.parse(WORDS)

    def tearDown(self):
        self.tmp.cleanup()

    def meeting(self, name):
        folder = self.root / name
        folder.mkdir()
        (folder / "transcript.md").write_text("# Akme Demo — Tuesday\n\n**Speaker 1** (00:00)\nWelcome to Akme.\n", encoding="utf-8")
        (folder / "transcript.json").write_text(json.dumps({
            "utterances": [{"speaker": "Speaker 1", "start": 0, "end": 1, "text": "Welcome to Akme."}],
            "words": [{"text": "Akme.", "start": 0, "end": 1, "speaker": "Speaker 1"}]}, indent=1) + "\n", encoding="utf-8")
        return folder

    def test_fixes_files_and_the_title_in_the_name(self):
        folder = self.meeting("2026-12-15_1430 Akme Demo")
        new, files = spelling.fix_folder(folder, self.fixes)
        self.assertEqual((new.name, files), ("2026-12-15_1430 Acme Demo", 2))
        self.assertIn("Welcome to Acme.", (new / "transcript.md").read_text(encoding="utf-8"))
        data = json.loads((new / "transcript.json").read_text(encoding="utf-8"))
        self.assertEqual((data["utterances"][0]["text"], data["words"][0]["text"]), ("Welcome to Acme.", "Acme."))
        self.assertEqual(spelling.fix_folder(new, self.fixes), (new, 0))  # nothing left to fix

    def test_never_overwrites_another_folder(self):
        self.meeting("2026-12-15_1430 Acme Demo")
        folder = self.meeting("2026-12-15_1430 Akme Demo")
        new, files = spelling.fix_folder(folder, self.fixes)
        self.assertEqual((new, files), (folder, 2))  # files fixed, name kept

    def test_command_creates_the_word_list_when_missing(self):
        words = self.root / "words.txt"
        with mock.patch.object(spelling, "WORDS_FILE", words), mock.patch.object(spelling, "load", return_value=spelling.Fixes()):
            self.assertEqual(cli.fix_spelling(self.root), 1)
        self.assertIn("wrong -> right", words.read_text(encoding="utf-8"))


class ModelSeesTheRightSpelling(unittest.TestCase):
    def test_title_prompt_and_answer_use_the_fixes(self):
        prompts = []

        def chat(model, prompt, **kw):
            prompts.append(prompt)
            return "Akme Launch Review"

        with mock.patch.object(spelling, "load", return_value=spelling.parse(WORDS)), \
             mock.patch.object(summarize, "pick_model", return_value="m"), \
             mock.patch.object(summarize, "_chat", side_effect=chat):
            title, _ = summarize.title("Speaker 1: the Akme launch is on track.")
        self.assertEqual(title, "Acme Launch Review")
        self.assertIn("the Acme launch", prompts[0])
        self.assertIn("spelled exactly like this: Acme, Jon Smith", prompts[0])


if __name__ == "__main__":
    unittest.main()
