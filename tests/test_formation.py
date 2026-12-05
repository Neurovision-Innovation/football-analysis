"""Formation and block analysis tests."""
import unittest

from backend import formation


class RoleClassificationTests(unittest.TestCase):
    def test_goalkeeper_near_own_goal(self):
        # Team attacking left-to-right, goalkeeper near x=0
        role = formation.classify_formation_role(3, 34, 105, True)
        self.assertEqual(role, "goalkeeper")

    def test_defender_in_defensive_third(self):
        role = formation.classify_formation_role(20, 34, 105, True)
        self.assertEqual(role, "defender")

    def test_attacker_in_attacking_third(self):
        role = formation.classify_formation_role(80, 34, 105, True)
        self.assertEqual(role, "attacker")

    def test_winger_wide_position(self):
        role = formation.classify_formation_role(60, 5, 105, True)
        self.assertEqual(role, "winger")

    def test_pivot_in_center(self):
        role = formation.classify_formation_role(40, 34, 105, True)
        self.assertEqual(role, "pivot")

    def test_midfielder_in_center_third(self):
        role = formation.classify_formation_role(50, 34, 105, True)
        self.assertEqual(role, "midfielder")

    def test_unknown_position_returns_none(self):
        role = formation.classify_formation_role(999, 999, 105, True)
        self.assertIsNone(role)

    def test_mirrored_for_right_to_left_attack(self):
        # Team attacking right-to-left: goalkeeper near x=105
        role = formation.classify_formation_role(102, 34, 105, False)
        self.assertEqual(role, "goalkeeper")


class ClassifyFormationRolesTests(unittest.TestCase):
    def test_classifies_all_players(self):
        pitch = [105, 68]
        teams = [{"id": "a", "name": "A", "color": "#101923"},
                 {"id": "b", "name": "B", "color": "#f9d45f"}]
        players = {
            "gk": {"team": "a", "pitch": [3, 34]},
            "df": {"team": "a", "pitch": [20, 34]},
            "at": {"team": "a", "pitch": [85, 34]},
        }
        roles = formation.classify_formation_roles(players, pitch, teams)
        self.assertEqual(roles["gk"], "goalkeeper")
        self.assertEqual(roles["df"], "defender")
        self.assertEqual(roles["at"], "attacker")


class BlockDetectionTests(unittest.TestCase):
    def test_detects_attacking_block(self):
        pitch = [105, 68]
        frames = []
        for i in range(10):
            players = {}
            # Most players in attacking third
            for j in range(7):
                players[f"p{j}"] = {"team": "a", "pitch": [75 + j, 34 + j]}
            for j in range(3):
                players[f"d{j}"] = {"team": "a", "pitch": [15 + j, 34 + j]}
            frames.append({"t": i * 1000, "players": players, "ball": None})
        blocks = formation.detect_blocks(frames, pitch)
        self.assertGreaterEqual(len(blocks), 1)
        self.assertEqual(blocks[0]["kind"], "attacking_block")

    def test_detects_defense_block(self):
        pitch = [105, 68]
        frames = []
        for i in range(10):
            players = {}
            for j in range(7):
                players[f"d{j}"] = {"team": "a", "pitch": [10 + j, 34 + j]}
            for j in range(3):
                players[f"p{j}"] = {"team": "a", "pitch": [85 + j, 34 + j]}
            frames.append({"t": i * 1000, "players": players, "ball": None})
        blocks = formation.detect_blocks(frames, pitch)
        self.assertGreaterEqual(len(blocks), 1)
        self.assertEqual(blocks[0]["kind"], "defense_block")


class TransitionDetectionTests(unittest.TestCase):
    def test_detects_transition_between_blocks(self):
        blocks = [
            {"id": "b0", "kind": "defense_block", "label": "Defense Block",
             "start_ms": 0, "end_ms": 5000, "actors": [], "pitch_positions": {}},
            {"id": "b1", "kind": "attacking_block", "label": "Attacking Block",
             "start_ms": 5000, "end_ms": 10000, "actors": [], "pitch_positions": {}},
        ]
        transitions = formation.detect_transitions(blocks)
        self.assertEqual(len(transitions), 1)
        self.assertEqual(transitions[0]["kind"], "transition")
        self.assertEqual(transitions[0]["from_block"], "defense_block")
        self.assertEqual(transitions[0]["to_block"], "attacking_block")


if __name__ == "__main__":
    unittest.main()
