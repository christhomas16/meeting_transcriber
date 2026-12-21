"""Your own spelling fixes for names the speech model gets wrong, such as a company name.

They live in words.txt in the project folder. Git ignores that file, so the names stay
on your Mac. One fix per line; matching is by whole word and ignores capitalization:

    # wrong -> right
    Akme -> Acme
    Jon Smyth, John Smyth -> Jon Smith

The fixes are applied to every new transcript, and the right spellings are given to the
local model that writes folder titles and summaries. `./run.sh --fix-spelling` applies
them to transcripts you already have.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from .transcript import Transcript

WORDS_FILE = Path(os.environ.get("MEETING_WORDS", Path(__file__).resolve().parent.parent / "words.txt"))

TEMPLATE = """# Spelling fixes for names the transcription gets wrong (this file stays private).
# One per line, as  wrong -> right . Whole words; capitalization doesn't matter.
# Several wrong spellings can share a line:  Akme, Acmee -> Acme
"""


@dataclass
class Fixes:
    rules: list[tuple[re.Pattern, str]] = field(default_factory=list)
    names: list[str] = field(default_factory=list)  # the right spellings

    def __bool__(self) -> bool:
        return bool(self.rules)

    def fix(self, s: str) -> tuple[str, int]:
        """The fixed text and how many replacements were made."""
        total = 0
        for pattern, right in self.rules:
            s, n = pattern.subn(right, s)
            total += n
        return s, total

    def text(self, s: str) -> str:
        return self.fix(s)[0]

    def apply(self, t: Transcript) -> int:
        """Fix a transcript in place. Returns how many replacements show in its text."""
        for w in t.words:
            w.text = self.text(w.text)
        changed = 0
        for u in t.utterances:
            u.text, n = self.fix(u.text)
            changed += n
        return changed


def parse(text: str) -> Fixes:
    fixes = Fixes()
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if "->" not in line:
            continue
        wrong, right = (part.strip() for part in line.split("->", 1))
        if not right:
            continue
        for w in (w.strip() for w in wrong.split(",")):
            if w and w.lower() != right.lower():
                fixes.rules.append((re.compile(rf"(?<!\w){re.escape(w)}(?!\w)", re.IGNORECASE), right))
        if right not in fixes.names:
            fixes.names.append(right)
    # Longest first, so "Jon Smyth" is fixed before a rule for "Smyth" alone.
    fixes.rules.sort(key=lambda rule: -len(rule[0].pattern))
    return fixes


def load(path: Path = WORDS_FILE) -> Fixes:
    try:
        return parse(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return Fixes()


def fix_folder(folder: Path, fixes: Fixes) -> tuple[Path, int]:
    """Apply the fixes to a meeting folder's files and to the title in its name.

    Returns (the folder's path, which may have changed; number of files changed).
    """
    changed = 0
    for name in ("transcript.md", "summary.md"):
        path = folder / name
        if path.exists():
            old = path.read_text(encoding="utf-8")
            new = fixes.text(old)
            if new != old:
                path.write_text(new, encoding="utf-8")
                changed += 1
    js = folder / "transcript.json"
    if js.exists():
        data = json.loads(js.read_text(encoding="utf-8"))
        before = json.dumps(data, ensure_ascii=False)
        for item in [*data.get("utterances", []), *data.get("words", [])]:
            item["text"] = fixes.text(item["text"])
        if json.dumps(data, ensure_ascii=False) != before:
            js.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
            changed += 1
    # The title in the folder name, e.g. "2026-12-15_1430 Akme Demo" -> "2026-12-15_1430 Acme Demo".
    fixed_name = fixes.text(folder.name)
    if fixed_name != folder.name and not (target := folder.with_name(fixed_name)).exists():
        folder.rename(target)
        folder = target
    return folder, changed
