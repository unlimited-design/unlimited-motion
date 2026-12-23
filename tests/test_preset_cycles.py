import unittest
from motion import classic, presets
from motion.score import Score

class PresetTests(unittest.TestCase):
    def test_all_takes_are_valid_and_return_to_rest(self):
        for kind, actions in presets.PRESETS.items():
            for name, label in actions.items():
                for duration in range(1, 16):
                    with self.subTest(kind=kind, name=name, duration=duration):
                        plan = presets.choreography(kind, name, duration, 300)
                        score = self._score(plan)
                        self.assertEqual(score.duration, duration)
                        self.assertEqual(score.at(0)["lift"], score.at(duration)["lift"])
                        self.assertTrue(all(v == 0 for v in score.angles(duration).values()))
                        self.assertTrue(score.channels or any(row["lift"] for row in plan["score"]))

    def test_contact_phases_and_timing(self):
        for duration in range(1, 16):
            plan = presets.choreography("animal", "hop", duration, 300, seated=True)
            score = self._score(plan)
            track = [score.at(i/30)["lift"] for i in range(duration*30)]
            i = track.index(max(track))
            self.assertLess(min(track[:i]), -20)
            self.assertGreater(track[i], 25)
            self.assertLess(min(track[i:]), -20)
            self.assertEqual(track[-1], 0)
            self.assertEqual(sum(a <= 0 < b for a,b in zip(track, track[1:])), 1)
            self.assertNotIn("actor_scale", plan)

    @staticmethod
    def _score(plan):
        return Score(dict(version=1, width=540, height=960, fps=30, actor_height=300,
                          ground=450, foot_anchor=1, transparent_bg=True, **plan))
