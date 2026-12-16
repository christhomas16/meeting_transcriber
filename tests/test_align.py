import unittest

from transcriber.align import align, assign_speakers, group_utterances, relabel
from transcriber.transcript import SpeakerTurn, Word


def words(*spec):
    """words(("Hello", 0.0, 0.4), ...)"""
    return [Word(t, s, e) for t, s, e in spec]


class AssignSpeakers(unittest.TestCase):
    def test_word_goes_to_speaker_with_most_overlap(self):
        ws = words(("hi", 0.0, 1.0))
        turns = [SpeakerTurn(0.0, 0.3, "A"), SpeakerTurn(0.3, 1.0, "B")]
        assign_speakers(ws, turns)
        self.assertEqual(ws[0].speaker, "B")

    def test_quick_exchange_keeps_each_word_on_its_speaker(self):
        ws = words(("Ready?", 0.0, 0.5), ("Yes.", 0.7, 1.0), ("Go.", 1.2, 1.5))
        turns = [SpeakerTurn(0.0, 0.6, "A"), SpeakerTurn(0.6, 1.1, "B"), SpeakerTurn(1.1, 1.6, "A")]
        assign_speakers(ws, turns)
        self.assertEqual([w.speaker for w in ws], ["A", "B", "A"])

    def test_word_in_a_gap_uses_nearby_turn(self):
        ws = words(("a", 0.0, 0.5), ("b", 1.1, 1.3))
        turns = [SpeakerTurn(0.0, 0.6, "A"), SpeakerTurn(1.5, 3.0, "B")]
        assign_speakers(ws, turns)
        self.assertEqual(ws[1].speaker, "B")  # 0.2 s from B's turn, 0.5 s from A's

    def test_far_from_any_turn_inherits_previous_speaker(self):
        ws = words(("a", 0.0, 0.5), ("b", 10.0, 10.3))
        assign_speakers(ws, [SpeakerTurn(0.0, 0.6, "A"), SpeakerTurn(20.0, 21.0, "B")])
        self.assertEqual(ws[1].speaker, "A")

    def test_overlap_tie_prefers_current_speaker(self):
        ws = words(("one", 0.0, 0.5), ("two", 1.0, 1.5))
        turns = [SpeakerTurn(0.0, 2.0, "B"), SpeakerTurn(0.9, 2.0, "A")]
        assign_speakers(ws, turns)
        self.assertEqual([w.speaker for w in ws], ["B", "B"])

    def test_no_turns_means_single_speaker(self):
        ws = words(("a", 0, 1), ("b", 1, 2))
        assign_speakers(ws, [])
        self.assertEqual({w.speaker for w in ws}, {"0"})


class Grouping(unittest.TestCase):
    def test_relabel_by_first_appearance(self):
        ws = words(("a", 0, 1), ("b", 1, 2), ("c", 2, 3))
        for w, s in zip(ws, ["7", "2", "7"]):
            w.speaker = s
        relabel(ws)
        self.assertEqual([w.speaker for w in ws], ["Speaker 1", "Speaker 2", "Speaker 1"])

    def test_group_on_speaker_change_and_long_pause(self):
        ws = words(("a", 0, 1), ("b", 1, 2), ("c", 2, 3), ("d", 20, 21))
        for w, s in zip(ws, "AABB"):
            w.speaker = s
        us = group_utterances(ws, max_pause=5.0)
        self.assertEqual([(u.speaker, u.text) for u in us], [("A", "a b"), ("B", "c"), ("B", "d")])

    def test_align_end_to_end(self):
        ws = words(("Hello", 0.0, 0.4), ("there.", 0.4, 0.8), ("Hi!", 1.0, 1.3))
        turns = [SpeakerTurn(0.0, 0.9, "spk3"), SpeakerTurn(0.9, 1.5, "spk0")]
        us = align(ws, turns)
        self.assertEqual([(u.speaker, u.text) for u in us], [("Speaker 1", "Hello there."), ("Speaker 2", "Hi!")])


if __name__ == "__main__":
    unittest.main()
