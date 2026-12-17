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




class AppBypass(unittest.TestCase):
    """A meeting app with its own speaker setting can skip the loopback (seen with Teams)."""

    def setUp(self):
        self.d = setup()
        self.loops = routing.loopback_ids(self.d[AGGREGATE], self.d)
        self.good = {x.id for x in self.d.values() if routing.feeds_loopback(x, self.loops)}

    def flagged(self, *outputs):
        players = [routing.Player(pid=1, bundle_id="app", outputs=list(outputs))]
        return [[x.id for x in real] for _, real in routing.bypassing_players(players, self.loops, self.good, self.d)]

    def test_flags_an_app_playing_straight_to_the_speakers(self):
        self.assertEqual(self.flagged(SPEAKERS), [[SPEAKERS]])
        self.assertEqual(self.flagged(HEADPHONES), [[HEADPHONES]])

    def test_apps_that_reach_the_loopback_are_fine(self):
        self.assertEqual(self.flagged(LOOP, SPEAKERS), [])  # how a Multi-Output Device shows up
        self.assertEqual(self.flagged(MULTI), [])
        self.assertEqual(self.flagged(), [])

    def test_ignores_apps_using_only_virtual_devices(self):
        self.d[99] = Device(99, "ZoomAudioDevice", "virt", inputs=2, outputs=2)
        self.assertEqual(self.flagged(99), [])

    def test_names_helpers_after_their_app(self):
        self.assertEqual(routing.app_from_path(
            "/Applications/Microsoft Teams.app/Contents/Helpers/modulehost.app/Contents/MacOS/modulehost"),
            "Microsoft Teams")
        self.assertEqual(routing.app_from_path("/usr/libexec/coreaudiod"), None)


class BypassWarnings(unittest.TestCase):
    TEAMS = {"Microsoft Teams": routing.Bypass("Microsoft Teams", ["MacBook Pro Speakers"], "Use to record audio")}

    def setUp(self):
        from transcriber.cli import BypassWatch

        self.watch = BypassWatch()

    def test_warns_once_after_two_checks(self):
        self.assertEqual(self.watch.update(self.TEAMS, 0), [])  # could be a short notification sound
        [message] = self.watch.update(self.TEAMS, 2)
        self.assertIn("Microsoft Teams is playing to MacBook Pro Speakers", message)
        self.assertIn("set the speaker to 'Use to record audio'", message)
        self.assertTrue(self.watch.active)
        self.assertEqual(self.watch.update(self.TEAMS, 4), [])

    def test_a_short_sound_is_not_reported(self):
        self.watch.update(self.TEAMS, 0)
        self.watch.update({}, 2)
        self.assertEqual(self.watch.update(self.TEAMS, 4), [])
        self.assertFalse(self.watch.active)

    def test_confirms_the_fix_only_once_call_audio_arrives(self):
        self.watch.update(self.TEAMS, 0)
        self.watch.update(self.TEAMS, 2)
        self.watch.update({}, 10)
        self.assertFalse(self.watch.active)
        self.assertFalse(self.watch.fixed(None))
        self.assertFalse(self.watch.fixed(9.0))  # call audio from before the fix
        self.assertTrue(self.watch.fixed(11.0))
        self.assertFalse(self.watch.fixed(12.0))  # said once
        [line] = self.watch.summary(got_call_audio=True)
        self.assertIn("For part of the meeting Microsoft Teams played to MacBook Pro Speakers", line)
        self.assertNotIn("set the speaker", line)  # already fixed

    def test_summary_when_the_call_never_reached_the_recording(self):
        self.watch.update(self.TEAMS, 0)
        self.watch.update(self.TEAMS, 2)
        [line] = self.watch.summary(got_call_audio=False)
        self.assertIn("No call audio reached the recording: Microsoft Teams played to MacBook Pro Speakers", line)
        self.assertIn("set the speaker to 'Use to record audio'", line)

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
