import unittest
from unittest.mock import patch

from scripts.improved_retrieval import retrieve_evidence
from scripts.query_understanding import understand_query
from scripts.rag_with_FT import generate_answer


CURRY_LAST_GAME = "How did Stephen Curry play in his last game?"
CURRY_JANUARY_4 = "How did Stephen Curry play on 2026-01-04?"


class PlayerGameLookupTests(unittest.TestCase):
    def test_curry_last_game_returns_his_latest_box_score(self):
        intent = understand_query(CURRY_LAST_GAME)
        self.assertTrue(intent.recent)
        self.assertEqual(intent.date, "2026-01-03")

        self.assertEqual(
            [(row.player, row.date, row.game_id, row.chunk_type)
             for row in retrieve_evidence(CURRY_LAST_GAME, k=5)],
            [("Stephen Curry", "2026-01-03", "22500492", "player-game")],
        )

        with patch("scripts.rag_with_FT._generate_with_context") as generate:
            answer = generate_answer(CURRY_LAST_GAME)
        generate.assert_not_called()
        self.assertIn("Warriors against Jazz on 2026-01-03", answer)
        self.assertIn("31 points, 2 rebounds, 5 assists", answer)
        self.assertIn("game 22500492", answer)
        self.assertIn("Source: box_score (10441637907f0202).", answer)

    def test_curry_explicit_missing_date_never_uses_another_game(self):
        intent = understand_query(CURRY_JANUARY_4)
        self.assertFalse(intent.recent)
        self.assertEqual(intent.date, "2026-01-04")
        self.assertIsNone(intent.season)
        self.assertEqual(retrieve_evidence(CURRY_JANUARY_4, k=5), [])

        with patch("scripts.rag_with_FT._generate_with_context") as generate:
            answer = generate_answer(CURRY_JANUARY_4)
        generate.assert_not_called()
        self.assertEqual(
            answer,
            "No matching game record for Stephen Curry on 2026-01-04 in the local data.",
        )

    def test_explicit_date_accepts_the_correct_opponent(self):
        question = "Show me Stephen Curry's stats against the Jazz on 2026-01-03."
        self.assertEqual(
            [row.game_id for row in retrieve_evidence(question, k=5)],
            ["22500492"],
        )
        self.assertEqual(retrieve_evidence(question.replace("Jazz", "Heat"), k=5), [])

    def test_player_relative_recency_uses_each_players_own_logs(self):
        for player, date in (
            ("Nikola Jokic", "2025-12-29"),
            ("LeBron James", "2026-01-04"),
        ):
            with self.subTest(player=player):
                question = f"How did {player} play in his most recent game?"
                self.assertEqual(understand_query(question).date, date)
                self.assertEqual(
                    [(row.player, row.date) for row in retrieve_evidence(question, k=5)],
                    [(player, date)],
                )

    def test_season_question_still_passes_evidence_to_the_model(self):
        question = "What were Stephen Curry's 2025-26 season averages?"
        with (
            patch("scripts.improved_retrieval.psycopg2", None),
            patch("scripts.rag_with_FT._generate_with_context", return_value="model answer") as generate,
        ):
            self.assertEqual(generate_answer(question), "model answer")
        generate.assert_called_once()
        self.assertEqual(generate.call_args.args[0], question)
        self.assertIn("Season-summary evidence. In 2025-26, Stephen Curry", generate.call_args.args[1])

    def test_empty_general_retrieval_skips_the_model(self):
        with (
            patch("scripts.rag_with_FT.retrieve_evidence", return_value=[]),
            patch("scripts.rag_with_FT._generate_with_context") as generate,
        ):
            self.assertEqual(
                generate_answer("How are the Warriors doing?"),
                "I couldn't find matching evidence in the NBA data.",
            )
        generate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
