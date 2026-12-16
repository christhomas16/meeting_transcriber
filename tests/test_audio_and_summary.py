import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

from transcriber import audio, summarize


class LoadAudio(unittest.TestCase):
    def test_stereo_48k_flac_becomes_mono_16k(self):
        t = np.linspace(0, 1, 48000, endpoint=False)
        stereo = np.stack([np.sin(2 * np.pi * 440 * t), np.zeros_like(t)], axis=1).astype(np.float32) * 0.5
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.flac"
            sf.write(p, stereo, 48000)
            out = audio.load_audio(p)
        self.assertEqual(out.dtype, np.float32)
        self.assertEqual(out.ndim, 1)
        self.assertEqual(len(out), 16000)
        self.assertAlmostEqual(float(np.abs(out).max()), 0.25, delta=0.02)  # mono = mean of channels

    def test_resample_noop_at_target_rate(self):
        x = np.ones(100, dtype=np.float32)
        self.assertIs(audio.resample(x, 16000), x)

    def test_level_bar(self):
        self.assertEqual(audio.level_bar(-120, 4), "····")
        self.assertEqual(audio.level_bar(0, 4), "████")


class ResolveDevice(unittest.TestCase):
    DEVICES = [(0, {"name": "MacBook Pro Microphone", "max_input_channels": 1}),
               (6, {"name": "Aggregate Device", "max_input_channels": 3})]

    def test_by_name_fragment_index_and_default(self):
        with mock.patch.object(audio, "input_devices", return_value=self.DEVICES):
            self.assertEqual(audio.resolve_device("aggregate"), 6)
            self.assertEqual(audio.resolve_device("0"), 0)
            self.assertIsNone(audio.resolve_device(None))
            with self.assertRaises(LookupError):
                audio.resolve_device("BlackHole")
            with self.assertRaises(LookupError):
                audio.resolve_device("3")


def _installed(*names, slow=()):
    """Fake Ollama /api/tags entries; names in `slow` are NVFP4 builds."""
    quant = lambda n: "nvfp4" if n in slow else "Q4_K_M"
    tags = [{"name": n, "details": {"quantization_level": quant(n)}} for n in names]
    return mock.patch.object(summarize, "_tags", return_value=tags)


class PickModel(unittest.TestCase):
    def test_prefers_known_good_models_by_prefix(self):
        with _installed("nomic-embed-text:latest", "qwen3.5:4b", "gemma4:12b-it-qat"):
            self.assertEqual(summarize.pick_model(), "gemma4:12b-it-qat")

    def test_falls_back_to_any_chat_model(self):
        with _installed("nomic-embed-text:latest", "mistral:7b"):
            self.assertEqual(summarize.pick_model(), "mistral:7b")

    def test_avoids_slow_builds_when_a_fast_one_exists(self):
        with _installed("qwen3.5:9b", "qwen3.5:4b-q4_K_M", slow={"qwen3.5:9b"}):
            self.assertEqual(summarize.pick_model(), "qwen3.5:4b-q4_K_M")
        with _installed("qwen3.5:4b", slow={"qwen3.5:4b"}):
            self.assertEqual(summarize.pick_model(), "qwen3.5:4b")

    def test_requested_model_must_be_installed(self):
        with _installed("qwen3.5:4b"):
            self.assertEqual(summarize.pick_model("qwen3.5:4b"), "qwen3.5:4b")
            with self.assertRaises(summarize.OllamaError):
                summarize.pick_model("llama3.2")

    def test_speed_warning_flags_nvfp4_only(self):
        tags = [
            {"name": "qwen3.5:4b", "details": {"quantization_level": "nvfp4"}},
            {"name": "gemma4:12b-it-qat", "details": {"quantization_level": "Q4_0"}},
        ]
        with mock.patch.object(summarize, "_tags", return_value=tags):
            warning = summarize.speed_warning("qwen3.5:4b")
            self.assertIn("ollama pull qwen3.5:4b-q4_K_M", warning)
            self.assertIsNone(summarize.speed_warning("gemma4:12b-it-qat"))
            self.assertIsNone(summarize.speed_warning("not-installed"))
        with mock.patch.object(summarize, "_tags", side_effect=summarize.OllamaError("down")):
            self.assertIsNone(summarize.speed_warning("qwen3.5:4b"))

    def test_context_grows_with_transcript(self):
        self.assertEqual(summarize._num_ctx("x" * 1000), 8192)
        self.assertEqual(summarize._num_ctx("x" * 100_000), 32768)
        self.assertEqual(summarize._num_ctx("x" * 10_000_000), summarize.MAX_CTX)

    def test_split_keeps_lines_whole(self):
        text = "".join(f"line {i}\n" for i in range(100))
        parts = summarize._split(text, 60)
        self.assertEqual("".join(parts), text)
        self.assertTrue(all(len(p) <= 60 for p in parts))


if __name__ == "__main__":
    unittest.main()
