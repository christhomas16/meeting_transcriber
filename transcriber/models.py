"""Model downloads: fetch once from Hugging Face, then always load from the local cache.

Recording starts immediately; any missing model downloads in the background
while the meeting is being recorded, so processing never waits on (or talks to)
the network once everything is cached.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

# Weights, configs and tokenizers only -- no code, no pickles.
ALLOW_PATTERNS = ["*.json", "*.safetensors", "*.model", "*.tiktoken", "*.txt", "*.jinja", "*.jsonl", "*.yaml"]


def cached_path(repo: str) -> Path | None:
    """Local folder for `repo` if it is fully downloaded, else None. Never uses the network."""
    local = Path(repo).expanduser()
    if local.exists():
        return local
    from huggingface_hub import snapshot_download

    try:
        path = Path(snapshot_download(repo, allow_patterns=ALLOW_PATTERNS, local_files_only=True))
    except Exception:
        return None
    has_weights = any(path.glob("*.safetensors"))
    return path if has_weights and (path / "config.json").exists() else None


def download(repo: str) -> Path:
    local = Path(repo).expanduser()
    if local.exists():
        return local
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo, allow_patterns=ALLOW_PATTERNS))


class Prefetch:
    """Make sure models are on disk, downloading any missing ones on a background thread."""

    def __init__(self, repos: list[str]):
        self.repos = list(dict.fromkeys(repos))
        self.paths: dict[str, Path] = {}
        self.missing = []
        for r in self.repos:
            p = cached_path(r)
            if p:
                self.paths[r] = p
            else:
                self.missing.append(r)
        self.errors: dict[str, Exception] = {}
        self._thread: threading.Thread | None = None

    def start(self) -> "Prefetch":
        if self.missing:
            self._thread = threading.Thread(target=self._run, name="model-download", daemon=True)
            self._thread.start()
        return self

    def _run(self) -> None:
        for r in self.missing:
            try:
                self.paths[r] = download(r)
            except Exception as e:  # reported when the model is needed
                self.errors[r] = e

    @property
    def downloading(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def wait(self) -> None:
        if self._thread is not None:
            self._thread.join()
            self._thread = None

    def path(self, repo: str) -> Path:
        """Block until `repo` is available and return its local folder."""
        self.wait()
        if repo in self.paths:
            return self.paths[repo]
        err = self.errors.get(repo)
        raise RuntimeError(f"Could not download model {repo}: {err}") from err
