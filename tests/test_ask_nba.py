import json
import unittest
from unittest.mock import patch

from scripts import ask_nba
from scripts.improved_retrieval import load_chunks


class AskNBATests(unittest.TestCase):
    def test_monthly_paraphrases_use_every_box_score_without_ranked_search(self):
        questions = (
            "What did Curry average in December 2025?",
            "For Dec. 2025, what did Steph put up per game?",
            "How many games did Stephen Curry log in 2025-12?",
        )
        with (
            patch.object(ask_nba, "_complete") as model,
            patch.object(ask_nba, "retrieve_evidence") as search,
        ):
            for question in questions:
                with self.subTest(question=question):
                    evidence = ask_nba.collect_evidence(question, ask_nba.plan_question(question))
                    stats = evidence["summary"]
                    self.assertEqual(stats["count"], 9)
                    self.assertEqual(len({row["game_id"] for row in stats["sources"]}), 9)
                    self.assertEqual(stats["averages"], {"points": 30.11, "rebounds": 4.44, "assists": 4.78})
                    self.assertEqual(stats["highs"]["points"], {
                        "value": 48, "games": [{"date": "2025-12-14", "opponent": "Trail Blazers",
                                               "game_id": "22501221", "chunk_id": "bf480f9909794b05"}],
                    })
                    self.assertIn({"date": "2025-12-31", "opponent": "Hornets", "game_id": "22500462",
                                   "chunk_id": "84e88fff485411dd"}, stats["sources"])
            model.assert_not_called()
            search.assert_not_called()

    def test_date_window_and_opponent_filter_preserve_box_score_provenance(self):
        question = "Give me Curry’s numbers against Charlotte between 2025-12-01 and 2025-12-31."
        evidence = ask_nba.collect_evidence(question, ask_nba.plan_question(question))
        summary = evidence["summary"]
        self.assertEqual(summary["count"], 1)
        self.assertEqual(summary["averages"], {"points": 26, "rebounds": 2, "assists": 4})
        self.assertEqual(summary["sources"][0]["game_id"], "22500462")

    def test_open_question_plans_once_and_dispatches_at_most_two_tools(self):
        question = "Give me a breakdown for Curry in the final nine days of 2025."
        raw = json.dumps([
            {"tool": "search_evidence"},
            {"tool": "summarize_player_games", "player": "Stephen Curry",
             "start": "2025-12-23", "end": "2025-12-31"},
        ])
        with (
            patch.object(ask_nba, "_complete", return_value=raw) as model,
            patch.object(ask_nba, "search_evidence", return_value={"matches": []}) as search,
            patch.object(ask_nba, "summarize_player_games", wraps=ask_nba.summarize_player_games) as stats,
        ):
            plan = ask_nba.plan_question(question)
            evidence = ask_nba.collect_evidence(question, plan)
            model.assert_called_once()
            search.assert_called_once_with("Give me a breakdown for Stephen Curry in the final nine days of 2025.")
            stats.assert_called_once_with("Stephen Curry", "2025-12-23", "2025-12-31", None)
        self.assertEqual(evidence["summary"]["count"], 4)

    def test_invalid_plans_fall_back_to_search_once(self):
        question = "Break down Curry's performance lately."
        summary = {"tool": "summarize_player_games", "player": "Stephen Curry",
                   "start": "2025-12-01", "end": "2025-12-31"}
        search = {"tool": "search_evidence"}
        cases = [
            "Here is my plan", json.dumps([]), json.dumps([search, search]),
            json.dumps([search, summary, search]),
            json.dumps([{"tool": "run_python", "code": "print(1)"}]),
            json.dumps([{"tool": "search_evidence", "query": "changed input"}]),
            json.dumps([dict(summary, player="Another player")]),
            json.dumps([dict(summary, start="2025-02-30")]),
            json.dumps([dict(summary, start="2026-01-01")]),
            json.dumps([dict(summary, opponent="Lakers")]),
        ]
        for raw in cases:
            with self.subTest(raw=raw), patch.object(ask_nba, "_complete", return_value=raw):
                self.assertEqual(json.loads(ask_nba.plan_question(question)), [search])

    def test_planner_failure_searches_open_question_and_cites_evidence(self):
        question = "Show the Lakers scoring leaders."
        load_chunks()
        with (
            patch.object(ask_nba, "_complete", side_effect=ask_nba.AnswerUnavailable("Rate limited")) as model,
            patch("scripts.improved_retrieval._tfidf_index") as full_index,
        ):
            evidence = ask_nba.collect_evidence(question, ask_nba.plan_question(question))
            report = ask_nba.format_answer(question, evidence)
            self.assertEqual(model.call_count, 2)
            full_index.assert_not_called()
        self.assertIn("Rate limited", report)
        self.assertIn("Lakers", report)
        self.assertIn("game ", report)
        self.assertIn("chunk ", report)
        self.assertIn("Retrieved evidence", report)

    def test_unsupported_coach_reason_abstains_after_search(self):
        question = "Why did the coach sub Steph in his last game?"
        with (
            patch.object(ask_nba, "search_evidence", wraps=ask_nba.search_evidence) as search,
            patch.object(ask_nba, "_complete") as model,
        ):
            report = ask_nba.format_answer(question, ask_nba.collect_evidence(question, ask_nba.plan_question(question)))
            search.assert_called_once()
            model.assert_not_called()
        self.assertIn("do not establish why", report)
        self.assertIn("game 22500492, chunk 10441637907f0202", report)

    def test_unknown_question_attempts_retrieval_and_abstains_without_evidence(self):
        question = "Quuxlor or Xandovar?"
        with (
            patch.object(ask_nba, "_complete", return_value='[{"tool":"search_evidence"}]') as model,
            patch.object(ask_nba, "retrieve_evidence", wraps=ask_nba.retrieve_evidence) as search,
        ):
            report = ask_nba.format_answer(question, ask_nba.collect_evidence(question, ask_nba.plan_question(question)))
            search.assert_called_once()
            model.assert_called_once()
        self.assertIn("does not contain enough evidence", report)
        self.assertNotIn("AI answer", report)

    def test_ai_receives_aggregate_and_site_displays_verified_sources(self):
        question = "Curry in December 2025: how many points per game?"
        evidence = ask_nba.collect_evidence(question, ask_nba.plan_question(question))
        with patch.object(ask_nba, "_complete", return_value="Curry averaged 30.11 points.") as model:
            report = ask_nba.format_answer(question, evidence)
        self.assertIn("AI answer\n\nCurry averaged 30.11 points.", report)
        self.assertIn("30.11 points, 4.44 rebounds, 4.78 assists", model.call_args.args[1])
        self.assertIn("Source coverage (9 player-game box scores)", report)
