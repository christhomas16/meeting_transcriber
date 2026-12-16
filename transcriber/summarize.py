"""Optional meeting summary with a local LLM served by Ollama (https://ollama.com)."""

from __future__ import annotations

import json
import os

import requests

OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
if not OLLAMA_URL.startswith("http"):
    OLLAMA_URL = "http://" + OLLAMA_URL

# Tried in order when --ollama-model isn't given; prefix match, so "gemma4:12b"
# also picks "gemma4:12b-it-qat". Sized for a 16 GB Mac.
PREFERRED_MODELS = ["qwen3.5:9b", "gemma4:12b", "gemma4:e4b", "qwen3.5:4b", "granite4.2:8b", "qwen3:8b", "gemma3:4b"]

MAX_CTX = 65536
CHARS_PER_TOKEN = 3.5  # rough, for sizing the context window

SYSTEM_PROMPT = """You summarize meeting transcripts accurately and concisely. Use only what is in the transcript; never invent names, numbers, dates, or commitments. Speakers are labeled "Speaker 1", "Speaker 2", etc. -- refer to them that way unless the transcript makes their names clear."""

SUMMARY_PROMPT = """Summarize this meeting transcript in Markdown with these sections:

## Overview
Two or three sentences on the purpose and outcome of the meeting.

## Key points
Bullets for the main topics, with important details (figures, dates, names).

## Decisions
Bullets, or "None recorded."

## Action items
Bullets as "Owner -- task (deadline if stated)", or "None recorded."

## Open questions
Bullets, or "None."

Transcript:
---
{transcript}
---"""

CHUNK_PROMPT = """Condense this part of a meeting transcript into tight bullet points. Keep every decision, action item, name, number, and date, and who said it. No preamble.

---
{transcript}
---"""


class OllamaError(RuntimeError):
    pass


def _tags() -> list[dict]:
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        r.raise_for_status()
    except requests.RequestException as e:
        raise OllamaError(f"Ollama isn't reachable at {OLLAMA_URL} ({e.__class__.__name__}). Start the Ollama app.") from e
    return r.json().get("models", [])


# 4-bit float formats built for NVIDIA GPUs. On an M1 Pro, an NVFP4 qwen3.5:4b ran at
# ~5 tokens/s (minutes per summary); GGUF builds like q4_K_M use the regular Metal path.
SLOW_FORMATS = ("nvfp4", "mxfp4")


def _is_slow(tag: dict) -> bool:
    return (tag.get("details") or {}).get("quantization_level", "").lower().startswith(SLOW_FORMATS)


def speed_warning(model: str) -> str | None:
    """A hint when `model` is stored in a format that is slow on Apple Silicon."""
    try:
        info = next((m for m in _tags() if m["name"] in (model, f"{model}:latest")), None)
    except OllamaError:
        return None
    if not info or not _is_slow(info):
        return None
    quant = info["details"]["quantization_level"].upper()
    base, _, tag = model.partition(":")
    size = tag.split("-")[0]
    better = f"{base}:{size}-q4_K_M" if size else f"{base}:q4_K_M"
    return (f"{model} is a {quant} build, which is very slow on this Mac. For much faster "
            f"summaries run: ollama pull {better}  (it is picked automatically once installed)")


def pick_model(requested: str | None = None) -> str:
    tags = _tags()
    names = [t["name"] for t in tags]
    if requested:
        if requested in names or f"{requested}:latest" in names:
            return requested
        raise OllamaError(f"Ollama model {requested!r} isn't installed. Run: ollama pull {requested}")
    chat = [t for t in tags if "embed" not in t["name"]]
    # Any preferred model in a fast format beats a slow (NVFP4) build of a preferred model.
    pools = ([t["name"] for t in chat if not _is_slow(t)], [t["name"] for t in chat if _is_slow(t)])
    for pool in pools:
        for pref in PREFERRED_MODELS:
            for m in pool:
                if m == pref or m.startswith(pref):
                    return m
    for pool in pools:
        if pool:
            return pool[0]
    raise OllamaError(f"No Ollama models installed. Run: ollama pull {PREFERRED_MODELS[0]}")


def _num_ctx(prompt: str) -> int:
    need = int(len(prompt) / CHARS_PER_TOKEN) + 2048  # room for the answer
    ctx = 8192
    while ctx < need and ctx < MAX_CTX:
        ctx *= 2
    return ctx


def _chat(model: str, prompt: str, stream_to=None) -> str:
    body = {
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
        "stream": True,
        "think": False,  # "thinking" makes summaries several times slower for little gain
        "options": {"num_ctx": _num_ctx(prompt), "temperature": 0.2},
    }
    try:
        r = requests.post(f"{OLLAMA_URL}/api/chat", json=body, stream=True, timeout=(10, 600))
        if r.status_code == 400 and "think" in r.text:
            body.pop("think")  # model without a thinking switch
            r = requests.post(f"{OLLAMA_URL}/api/chat", json=body, stream=True, timeout=(10, 600))
        r.raise_for_status()
    except requests.RequestException as e:
        raise OllamaError(f"Ollama request failed: {e}") from e
    parts = []
    for line in r.iter_lines():
        if not line:
            continue
        data = json.loads(line)
        if "error" in data:
            raise OllamaError(data["error"])
        token = data.get("message", {}).get("content", "")
        parts.append(token)
        if stream_to:
            stream_to(token)
    return "".join(parts).strip()


def summarize(transcript_text: str, model: str | None = None, stream_to=None) -> tuple[str, str]:
    """Return (summary_markdown, model_used). Very long transcripts are condensed in parts first."""
    model = pick_model(model)
    max_chars = int((MAX_CTX - 4096) * CHARS_PER_TOKEN)
    text = transcript_text
    if len(text) > max_chars:
        chunks = _split(text, max_chars // 2)
        text = "\n\n".join(_chat(model, CHUNK_PROMPT.format(transcript=c)) for c in chunks)
    return _chat(model, SUMMARY_PROMPT.format(transcript=text), stream_to=stream_to), model


def _split(text: str, size: int) -> list[str]:
    chunks, cur, n = [], [], 0
    for line in text.splitlines(keepends=True):
        if cur and n + len(line) > size:
            chunks.append("".join(cur))
            cur, n = [], 0
        cur.append(line)
        n += len(line)
    if cur:
        chunks.append("".join(cur))
    return chunks
