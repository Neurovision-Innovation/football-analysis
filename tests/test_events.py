"""Football event detection tests."""
import unittest

from backend import events


class BallOutTests(unittest.TestCase):
    def test_ball_outside_pitch_is_flagged(self):
        frames = [
            {"t": 0, "ball": {"pitch": [110, 34], "image": [], "speed": 0}},
            {"t": 1000, "ball": {"pitch": [50, 34], "image": [], "speed": 5}},
        ]
        ev = events.detect_ball_out(frames, [105, 68], True)
        self.assertEqual(len(ev), 1)
        self.assertEqual(ev[0]["kind"], "ball_out")
        self.assertEqual(ev[0]["confidence"], events.BALL_OUT_CONFIDENCE)

    def test_no_ball_out_when_inside(self):
        frames = [
            {"t": 0, "ball": {"pitch": [50, 34], "image": [], "speed": 5}},
        ]
        ev = events.detect_ball_out(frames, [105, 68], True)
        self.assertEqual(ev, [])


class GoalTests(unittest.TestCase):
    def test_ball_in_goal_mouth_is_flagged(self):
        frames = [
            {"t": 0, "ball": {"pitch": [104, 34], "image": [], "speed": 8}},
        ]
        ev = events.detect_goals(frames, [105, 68], True)
        self.assertEqual(len(ev), 1)
        self.assertEqual(ev[0]["kind"], "goal")


class KickOffTests(unittest.TestCase):
    def test_ball_at_center_circle_at_start_is_kickoff(self):
        frames = [
            {"t": 0, "ball": {"pitch": [52.5, 34], "image": [], "speed": 0}},
            {"t": 1000, "ball": {"pitch": [52.5, 34], "image": [], "speed": 0}},
            {"t": 2000, "ball": {"pitch": [52.5, 34], "image": [], "speed": 0}},
        ]
        ev = events.detect_kick_off(frames, [105, 68], True)
        self.assertGreaterEqual(len(ev), 1)
        self.assertEqual(ev[0]["kind"], "kick_off")


class CornerKickTests(unittest.TestCase):
    def test_ball_near_corner_is_flagged(self):
        frames = [
            {"t": 0, "ball": {"pitch": [2, 2], "image": [], "speed": 0}},
        ]
        ev = events.detect_corner_kick(frames, [105, 68], True)
        self.assertEqual(len(ev), 1)
        self.assertEqual(ev[0]["kind"], "corner_kick")


class OffsideTests(unittest.TestCase):
    def test_attacker_beyond_last_defender_is_offside(self):
        # Defending team 'a', attacking team 'b'
        teams = [{"id": "a", "name": "A", "color": "#101923"},
                 {"id": "b", "name": "B", "color": "#f9d45f"}]
        frames = [
            {"t": 0, "ball": {"pitch": [50, 34], "image": [], "speed": 5}},
            {"t": 1000, "ball": {"pitch": [80, 34], "image": [], "speed": 8},
             "players": {
                 "d1": {"team": "a", "pitch": [70, 30]},
                 "d2": {"team": "a", "pitch": [72, 38]},
                 "a1": {"team": "b", "pitch": [78, 34]},
             }},
        ]
        ev = events.detect_offside(frames, [105, 68], teams, True)
        # Attacker at x=78 beyond last defender at x=72
        self.assertGreaterEqual(len(ev), 1)
        self.assertEqual(ev[0]["kind"], "offside")


class FreeKickTests(unittest.TestCase):
    def test_stationary_ball_with_wall_is_free_kick(self):
        frames = []
        for i in range(5):
            players = {}
            for j in range(4):
                players[f"p{j}"] = {"team": "a", "pitch": [50 + j, 34 + j]}
            frames.append({
                "t": i * 1000,
                "ball": {"pitch": [50, 34], "image": [], "speed": 0.5},
                "players": players,
            })
        ev = events.detect_free_kick(frames, [105, 68], True)
        self.assertGreaterEqual(len(ev), 1)
        self.assertEqual(ev[0]["kind"], "free_kick")


class DetectEventsTests(unittest.TestCase):
    def test_detect_events_returns_sorted_list(self):
        frames = [
            {"t": 0, "ball": {"pitch": [110, 34], "image": [], "speed": 0}},
            {"t": 1000, "ball": {"pitch": [52.5, 34], "image": [], "speed": 0}},
            {"t": 2000, "ball": {"pitch": [2, 2], "image": [], "speed": 0}},
        ]
        teams = [{"id": "a", "name": "A", "color": "#101923"},
                 {"id": "b", "name": "B", "color": "#f9d45f"}]
        ev = events.detect_events(frames, [105, 68], teams, True)
        self.assertGreaterEqual(len(ev), 2)
        times = [e["start_ms"] for e in ev]
        self.assertEqual(times, sorted(times))


if __name__ == "__main__":
    unittest.main()
