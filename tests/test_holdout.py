import unittest
from types import SimpleNamespace

from scripts.validate_holdout import evidence_supports, validate


class HoldoutTests(unittest.TestCase):
    def test_labels_match_snapshot(self):
        self.assertEqual(validate()["n"], 48)

    def test_alternative_rollup_must_match_both_player_and_game(self):
        fact = {"target": "player_game|Jalen Williams|101", "metric": "points", "value": 11}
        chunk = SimpleNamespace(
            chunk_type="game-level", game_id="101",
            text="Jaylin Williams (Thunder): 11 PTS, 6 REB; Jalen Williams (Thunder): 3 PTS, 5 REB.",
        )
        self.assertFalse(evidence_supports(fact, chunk))
        chunk.text = "Jalen Williams (Thunder): 11 PTS, 5 REB."
        self.assertTrue(evidence_supports(fact, chunk))
        chunk.game_id = "100"
        self.assertFalse(evidence_supports(fact, chunk))
