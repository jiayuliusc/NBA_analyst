import subprocess
import sys
import unittest
from unittest.mock import MagicMock, patch

from scripts.benchmark_retrieval import paired_effects, record
from scripts.improved_retrieval import EvidenceResult, dense_candidates, rank_candidates
from scripts.query_understanding import QueryIntent


class RetrievalBenchmarkTests(unittest.TestCase):
    def test_metadata_only_changes_the_candidate_where_clause(self):
        driver = MagicMock()
        connection = driver.connect.return_value
        cursor = connection.cursor.return_value.__enter__.return_value
        cursor.__iter__.return_value = []
        intent = QueryIntent("example", date="2026-01-04")
        with patch("scripts.improved_retrieval.psycopg2", driver):
            dense_candidates([1.0], intent, metadata=False, limit=80)
            dense_candidates([1.0], intent, metadata=True, limit=80)
        baseline, filtered = [call.args for call in cursor.execute.call_args_list]
        self.assertNotIn("AND date = ", baseline[0])
        self.assertIn("AND date = ", filtered[0])
        self.assertEqual(baseline[1], [[1.0], 80])
        self.assertEqual(filtered[1], [[1.0], "2026-01-04", 80])

    def test_rerank_reorders_the_fixed_candidates_without_mutating_scores(self):
        candidates = [
            EvidenceResult("b", "player-game", "game", 0.5),
            EvidenceResult("a", "season-summary", "average", 0.4),
        ]
        intent = QueryIntent("season averages", intent="season averages")
        self.assertEqual(rank_candidates(candidates, intent, rerank=False, k=1)[0].chunk_id, "b")
        ranked = rank_candidates(candidates, intent, rerank=True, k=2)
        self.assertEqual([row.chunk_id for row in ranked], ["a", "b"])
        self.assertEqual(candidates[1].score, 0.4)

    def test_metrics_deduplicate_and_exclude_unanswerable_rows(self):
        item = {
            "id": "one", "question": "q", "category": "multi_evidence", "answerable": True,
            "relevant_chunk_ids": ["a", "b"],
            "reference_facts": [{"supporting_chunk_ids": ["a"]}, {"supporting_chunk_ids": ["b"]}],
        }
        evidence = EvidenceResult("a", "player-game", "text", 1)
        result = record(item, "dense", [evidence, evidence], [evidence, evidence], None)
        self.assertEqual(result["recall@5"], 0.5)
        self.assertFalse(result["all_fact_groups@5"])
        self.assertEqual(result["retrieved_chunk_ids"], ["a"])
        self.assertNotIn("recall@5", record({**item, "answerable": False}, "dense", [], [], None))

    def test_paired_interaction_uses_the_four_cells(self):
        rows = [
            {"id": "q", "config": name, "answerable": True, "recall@5": value}
            for name, value in {"dense": 0.25, "dense_filter": 0.50, "dense_rerank": 0.25, "dense_filter_rerank": 1}.items()
        ]
        self.assertEqual(paired_effects(rows)["interaction"]["delta_pp"], 50)

    def test_strict_cli_exits_when_preflight_fails(self):
        program = """
from unittest.mock import patch
from scripts.evaluate_retrieval import main
with patch("scripts.benchmark_retrieval.preflight", side_effect=RuntimeError("DB unavailable")):
    main()
"""
        result = subprocess.run(
            [sys.executable, "-B", "-c", program, "--benchmark", "--output-dir", "must-not-be-created"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("Benchmark failed: RuntimeError: DB unavailable", result.stderr)


if __name__ == "__main__":
    unittest.main()
