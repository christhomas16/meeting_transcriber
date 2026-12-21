# Meeting Transcriber

Record a meeting on your Mac and get a transcript that shows who said what. Speech
recognition and speaker detection run on the Mac's GPU. Your audio never leaves
the machine.

```bash
./run.sh          # start recording; press Ctrl+C when the meeting ends
```

You get a folder with the recording and a Markdown transcript you can read or paste
into any AI assistant. The folder is named after when the meeting started and, if
[Ollama](https://ollama.com) is running, a short title for what was discussed:

```
transcriptions/2026-12-15_1430 Launch Checklist Review/
├── audio.flac        the recording, written to disk while you record
├── transcript.md     speaker-labeled transcript
├── transcript.json   every word with its timing and speaker, for other tools
└── summary.md        only with --summary
```

```markdown
**Speaker 1** (00:12)
Let's start with the launch checklist. Is the new signup page ready?

**Speaker 2** (00:18)
Almost. Design signed off yesterday, and we're testing it on phones now.
```

## Models (December 2026)

| Stage | Model | Notes |
|---|---|---|
| Speech recognition | [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (2B) | Most accurate open model on the [Open ASR Leaderboard](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard). Word-level timestamps, rarely invents text during silence. Apache 2.0. |
| Speaker detection | [NVIDIA Nemotron 3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) | Up to 8 speakers. Runs at hundreds of times real time. |
| Fast mode (`--fast`) | [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (0.45B) | Several times faster. Slightly less accurate than the full model, but still more accurate than Parakeet v3, which this app used before. |
| Folder titles and summary (optional) | Any model in your [Ollama](https://ollama.com) | Picks the best one you have installed. |

All of them run through [mlx-audio](https://github.com/Blaizzy/mlx-audio) on Apple's
MLX framework. No PyTorch and no Hugging Face account are needed. The models
(about 4.5 GB) download automatically the first time, in the background while
your first meeting records.

## How the models were chosen

These are measurements on an M1 Pro with 16 GB of memory, from December 2026.

**Speech recognition.** The table shows word error rate (lower is better) on 150 random
utterances from each of two public test sets: AMI (meeting recordings) and Earnings-22
(earnings calls). Text was normalized the standard Whisper way. Speed is on short
utterances.

| Model | AMI meetings | Earnings calls | Speed (× real time) |
|---|---|---|---|
| **Cohere Transcribe 2** (default) | **4.95%** | 7.27% | 13× |
| Cohere Transcribe 2 Nano (`--fast`) | 5.47% | **7.19%** | 43–60× |
| Parakeet TDT 0.6B v3 (previous version) | 5.15% | 8.93% | 9–16× |

**Who said what.** The table shows the share of words credited to the wrong speaker
(lower is better) across three AMI meetings. The previous version chose one speaker
per sentence. This version chooses a speaker for each word, which handles quick
interjections and sentences cut off mid-way.

| Speaker model | One speaker per sentence (old) | One speaker per word (new) |
|---|---|---|
| pyannote community-1 (previous version) | 7.50% | 5.47% |
| **NVIDIA Nemotron 3** (this version) | 10.10% | 6.27% |

In a five-meeting test, Nemotron 3 misattributed 5.06% of words and pyannote 4.68%. Nemotron 3
won on two of the five meetings. It processed the 170 minutes of audio in 31 seconds,
where pyannote took 9½ minutes, and it needs no PyTorch or Hugging Face token.

**A real call.** A 14-minute call with 5 speakers takes 1–2½ minutes to process with the
default model, and 30–40 seconds with `--fast`. The default model slows down when other
apps are using most of the Mac's memory.

## Requirements

- A Mac with Apple Silicon (M1 or newer) and 16 GB of memory
- Python 3.12 or newer: `brew install python@3.13`
- Optional: `ffmpeg` (`brew install ffmpeg`) to transcribe m4a/mp4/webm files
- Optional: [Ollama](https://ollama.com) for folder titles and `--summary`, for example
  `ollama pull qwen3.5:4b-q4_K_M` (about 3 GB)

`run.sh` creates the Python environment in `.venv` on first run. It reinstalls
dependencies automatically whenever `requirements.txt` changes.

## Usage

| Task | Command |
|---|---|
| Record a meeting | `./run.sh` |
| Record and write an AI summary | `./run.sh --summary` |
| Record, then copy the transcript to the clipboard | `./run.sh --copy` |
| Transcribe an existing recording (wav, flac, mp3, m4a, mp4…) | `./run.sh --file path/to/call.m4a` |
| Faster processing, slightly less accurate | `./run.sh --fast` |
| One person talking (skip speaker detection) | `./run.sh --no-diarize` |
| Keep "uh", "um" and repeated words | `./run.sh --verbatim` |
| Another language (or detect it) | `./run.sh --language de` / `--language auto` |
| Summarize a transcript you already have | `./run.sh --summarize transcriptions/2026-12-15_1430` |
| Add titles to older meeting folders | `./run.sh --add-titles` |
| Keep the date-only folder name | `./run.sh --no-title` |
| Fix how names are spelled in transcripts you already have | `./run.sh --fix-spelling` |
| Choose the input device | `./run.sh --list-devices`, then `./run.sh --device "BlackHole"` |
| Download the models ahead of time | `./run.sh --download-models` |
| All options | `./run.sh --help` |

While recording, a status line shows the elapsed time and input level. It warns you
if the input stays silent for a minute (usually the wrong device), or if no call audio
arrives for two minutes. Recording stops automatically after 3 hours (`--max-minutes`
changes this). Closing the window also stops the recording, and the transcript is still
written.

If processing is interrupted or fails, the recording is already saved. Finish it with:

```bash
./run.sh --file transcriptions/2026-12-15_1430/audio.flac
```

### Capturing both sides of a call

To record other people on a Zoom, Teams or Meet call as well as yourself, record
from an **Aggregate Device** that combines your microphone with the call audio. By
default the app records from any input whose name contains "Aggregate". Set
`MEETING_DEVICE` or use `--device` to pick a different one. One-time setup:

1. `brew install blackhole-2ch`
2. In **Audio MIDI Setup**, create a **Multi-Output Device** with your speakers or
   headphones plus BlackHole 2ch, so the call plays for you and also goes to BlackHole.
3. Create an **Aggregate Device** with your microphone plus BlackHole 2ch.
4. Set the meeting app's speaker to the system output: **Same as System** in Zoom,
   the default device in Teams. Meet in a browser uses the system output already.

You don't need to change your sound output before each meeting. When recording
starts, the app switches the output to the Multi-Output Device that plays through
the speakers or headphones you're using, then switches it back when you stop. If no
Multi-Output Device includes your current speakers or headphones (for example,
AirPods), it leaves your sound alone and tells you what to add in Audio MIDI Setup.
It also warns, naming the app, if a meeting app plays to your speakers directly
(its own speaker setting), which skips the recording, and confirms once the call
audio comes through.
macOS volume keys don't work while a Multi-Output Device is the output, because
macOS gives that kind of device no volume control. Instead, press **↑ / ↓** (or
**+ / −**) in the recorder window. This turns your speakers or headphones up or
down, and the status line shows the level (🔊 50%). The recording level stays
the same: BlackHole is never changed.

If no Aggregate device is found, the app records from the system default
microphone and tells you so.

### Desktop shortcut

To start recording with a double-click, save this as `Record Meeting.command` on
your Desktop, using the path to this folder, and run `chmod +x` on it:

```bash
#!/bin/bash
cd "/path/to/meeting-transcriber" || exit 1
marker=$(mktemp)
./run.sh "$@"
transcript=$(find transcriptions -name transcript.md -newer "$marker" | sort | tail -n 1)
rm -f "$marker"
[ -n "$transcript" ] && open -R "$transcript"  # show it in Finder
```

Double-clicking it opens Terminal and starts recording. Press Ctrl+C when the meeting
ends, and the new transcript is shown in Finder. The first time, macOS asks whether
Terminal may use the microphone. Allow it.

### Folder titles

When a transcript is done, a local model reads it and adds a title of about three
words to the folder name and the transcript's heading: `2026-12-15_1430` becomes
`2026-12-15_1430 Spring Launch Budget`. The date stays first, so folders still
sort by date. This takes 15–40 seconds for an hour-long meeting. Longer meetings are
sampled from start to end. If Ollama isn't running, the folder keeps its date-only
name; run `./run.sh --add-titles` later to name every folder that is still missing a
title. You can rename any folder by hand.

### Fixing names the transcription gets wrong

Company and people's names are sometimes misheard, for example "Akme" for "Acme".
List the fixes in `words.txt` in the project folder, one per line:

```
Akme -> Acme
Jon Smyth, John Smyth -> Jon Smith
```

Matching is by whole word and ignores capitalization. The fixes are applied to every
new transcript, and the local model that writes folder titles and summaries is told the
right spellings. Run `./run.sh --fix-spelling` to apply them to the transcripts, summaries
and folder names you already have. Git ignores `words.txt`, so the names stay on your Mac.

## Privacy

After the one-time model download, transcription makes no network requests.
Hugging Face telemetry is turned off, and folder titles and summaries come from your
local Ollama.

## Limitations

- Speaker detection tells voices apart but does not know names. Speakers appear as
  "Speaker 1", "Speaker 2", … in order of first appearance.
- Up to 8 distinct speakers per recording. Larger meetings have some voices merged.
- Cohere Transcribe 2 supports 14 languages: English, German, French, Spanish,
  Italian, Portuguese, Dutch, Polish, Greek, Japanese, Korean, Chinese, Arabic and
  Vietnamese. For other European languages, use
  `--asr-model mlx-community/parakeet-tdt-0.6b-v3` (25 languages).

## Troubleshooting

| Problem | Fix |
|---|---|
| `No 'Aggregate' input found` | Create the Aggregate Device (above), or pass `--device`. |
| "no sound" warning while recording | Check the device with `--list-devices`. In an Aggregate Device, confirm the call output goes to BlackHole. |
| "The other people on the call won't be recorded" when recording starts | Follow the message. Usually your current speakers or headphones aren't part of the Multi-Output Device. |
| "no call audio" while recording, or only your side is in the transcript | The meeting app isn't using the system output. Set its speaker to **Same as System** (Zoom) or the default device (Teams). |
| "*App* is playing to MacBook Pro Speakers, so the call isn't recorded" | That meeting app has its own speaker setting. In its audio settings, set the speaker to your Multi-Output Device (or the system default). You don't need to stop recording; a ✅ line confirms when the call comes through. |
| "sound output changed" while recording | You plugged in headphones or picked another output. Switch back, or add that device to the Multi-Output Device. |
| Silent recording from the desktop shortcut | Allow Terminal in **System Settings → Privacy & Security → Microphone**. |
| `can't read …: install ffmpeg` | `brew install ffmpeg`, or convert the file to WAV. |
| `No summary: Ollama isn't reachable` | Start the Ollama app. |
| Summary is very slow, with an "NVFP4 build" warning | The Mac Ollama app can install NVFP4 builds, which ran at about 5 tokens per second on an M1 Pro. Run the `ollama pull …-q4_K_M` command it suggests. |
| Transcribing takes much longer than usual | Other apps are using most of the memory. Close some, or use `--fast`. |

Transcripts from older versions (`transcriptions/meeting-transcription-*.txt`) are
left as they are. `--summarize` works on them too.

## Development

```
meeting_transcriber.py   entry point (run.sh calls this)
transcriber/
  cli.py                 command line and recording session
  audio.py               recording to disk, device selection, file loading
  routing.py             sends the Mac's sound into the recording during a call
  asr.py                 speech recognition → timed words
  diarize.py             speaker detection → speaker turns
  align.py               word-level speaker assignment and grouping
  pipeline.py            audio file → transcript on disk
  export.py              Markdown / JSON output
  summarize.py           folder titles and optional summary (local Ollama)
  spelling.py            your spelling fixes from words.txt
  models.py              model download and cache handling
tests/                   unit tests
```

Run the tests with `.venv/bin/python -m unittest discover -s tests -t .`
