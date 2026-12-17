import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from transcriber import audio, routing
from transcriber.routing import Device

MIC, LOOP, SPEAKERS, HEADPHONES, AGGREGATE, MULTI, MONITOR = 1, 2, 3, 4, 5, 6, 7


def setup(**overrides) -> dict[int, Device]:
    """A typical Mac: mic + BlackHole aggregate for input, speakers + BlackHole multi-output."""
    devices = {
        MIC: Device(MIC, "MacBook Pro Microphone", "bltn", inputs=1, outputs=0),
        LOOP: Device(LOOP, "BlackHole 2ch", "virt", inputs=2, outputs=2),
        SPEAKERS: Device(SPEAKERS, "MacBook Pro Speakers", "bltn", inputs=0, outputs=2),
        HEADPHONES: Device(HEADPHONES, "AirPods", "blue", inputs=1, outputs=2),
        AGGREGATE: Device(AGGREGATE, "Aggregate Device", "grup", inputs=3, outputs=2, parts=[MIC, LOOP]),
        MULTI: Device(MULTI, "Multi-Output Device", "grup", inputs=0, outputs=2, parts=[LOOP, SPEAKERS]),
        MONITOR: Device(MONITOR, "Studio Display", "dprt", inputs=0, outputs=2),
    }
    devices.update(overrides)
    return devices



class Volume(unittest.TestCase):
    def test_turns_the_speakers_in_the_multi_output_never_blackhole(self):
        d = setup()
        loops = routing.loopback_ids(d[AGGREGATE], d)
        self.assertEqual([x.id for x in routing.listening_devices(d[MULTI], loops, d)], [SPEAKERS])
        self.assertEqual([x.id for x in routing.listening_devices(d[HEADPHONES], loops, d)], [HEADPHONES])
        self.assertEqual(routing.listening_devices(d[LOOP], loops, d), [])
        # Even when the recording input has no loopback, BlackHole's volume is left alone.
        self.assertEqual([x.id for x in routing.listening_devices(d[MULTI], set(), d)], [SPEAKERS])
        self.assertEqual(routing.listening_devices(None, loops, d), [])

    def test_steps_like_the_volume_keys_and_stays_in_range(self):
        self.assertEqual(routing.step_volume(0.5, 1), 0.5625)
        self.assertEqual(routing.step_volume(0.62, -1), 0.5625)  # snaps to the key grid
        self.assertEqual(routing.step_volume(0.97, 3), 1.0)
        self.assertEqual(routing.step_volume(0.05, -2), 0.0)

    def test_reads_arrow_and_plus_minus_keys(self):
        from transcriber.cli import volume_steps

        self.assertEqual(volume_steps(b"\x1b[A\x1b[A"), 2)
        self.assertEqual(volume_steps(b"\x1bOB-"), -2)
        self.assertEqual(volume_steps(b"+=_x\x1b[C q"), 1)
        self.assertEqual(volume_steps(b""), 0)

class Plan(unittest.TestCase):
    def test_call_channels_follow_the_aggregate_order(self):
        d = setup()
        self.assertEqual(routing.loopback_channels(d[AGGREGATE], d), [1, 2])
        d[AGGREGATE] = Device(AGGREGATE, "Aggregate Device", "grup", 3, 2, parts=[LOOP, MIC])
        self.assertEqual(routing.loopback_channels(d[AGGREGATE], d), [0, 1])
        self.assertEqual(routing.loopback_channels(d[LOOP], d), [0, 1])
        self.assertEqual(routing.loopback_channels(d[MIC], d), [])

    def test_switches_to_the_multi_output_with_the_current_speakers(self):
        d = setup()
        p = routing.plan(d[AGGREGATE], d, current_output=SPEAKERS)
        self.assertEqual((p.action, p.target.id), ("switch", MULTI))

    def test_nothing_to_do_when_already_routed_or_mic_only(self):
        d = setup()
        self.assertEqual(routing.plan(d[AGGREGATE], d, current_output=MULTI).action, "ok")
        self.assertEqual(routing.plan(d[AGGREGATE], d, current_output=LOOP).action, "ok")
        self.assertEqual(routing.plan(d[MIC], d, current_output=SPEAKERS).action, "none")

    def test_never_moves_sound_to_other_speakers(self):
        d = setup()
        for current in (HEADPHONES, MONITOR):
            p = routing.plan(d[AGGREGATE], d, current_output=current)
            self.assertEqual(p.action, "missing")
            self.assertIn("MacBook Pro Speakers", p.message)
            self.assertIn(d[current].name, p.message)

    def test_explains_when_no_multi_output_exists(self):
        d = setup()
        del d[MULTI]
        p = routing.plan(d[AGGREGATE], d, current_output=SPEAKERS)
        self.assertEqual(p.action, "missing")
        self.assertIn("Audio MIDI Setup", p.message)

    def test_aggregate_input_is_not_mistaken_for_a_multi_output(self):
        # The input aggregate also "outputs" to BlackHole, but plays through no speakers.
        d = setup()
        del d[MULTI]
        self.assertEqual(routing.speakers_of(d[AGGREGATE], {LOOP}, d), [])


class CallAudioLevel(unittest.TestCase):
    def test_recorder_notices_sound_on_the_call_channels_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = audio.Recorder(Path(tmp) / "a.flac")
            rec.watch_channels = [1, 2]
            block = np.zeros((160, 3), dtype=np.float32)
            block[:, 0] = 0.3  # only the mic is loud
            rec._callback(block, 160, None, None)
            self.assertIsNone(rec.last_call_sound)
            block[:, 2] = 0.1  # now the call is too
            before = time.monotonic()
            rec._callback(block, 160, None, None)
            self.assertGreaterEqual(rec.last_call_sound, before)


if __name__ == "__main__":
    unittest.main()
