import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import call, patch

from scripts import postgame_report
from scripts.postgame_report import RetrievalTimeoutExhausted, run_report


class PostgameReportTests(unittest.TestCase):
    def test_retry_after_missing_evidence_keeps_the_resolved_date(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "report.sqlite"
            with patch("scripts.postgame_report.retrieve_evidence", return_value=[]) as retrieve:
                with self.assertRaisesRegex(ValueError, "No local box score"):
                    run_report(database, "curry", "Stephen Curry", "latest")
                retrieve.assert_called_once_with(
                    "How did Stephen Curry play on 2026-01-03?", k=2, use_db=False,
                )

            with closing(sqlite3.connect(database)) as db:
                self.assertEqual(
                    db.execute(
                        "SELECT resolved_query, evidence_json, report FROM postgame_jobs"
                    ).fetchone(),
                    ("How did Stephen Curry play on 2026-01-03?", None, None),
                )

            with patch("scripts.postgame_report.resolve_game_query") as resolve:
                report = run_report(database, "curry", "Stephen Curry", "latest")
            resolve.assert_not_called()
            self.assertIn("31 points, 2 rebounds, 5 assists", report)
            self.assertIn("game 22500492, chunk 10441637907f0202.", report)

            with patch("scripts.postgame_report.retrieve_evidence") as retrieve:
                self.assertEqual(run_report(database, "curry", "Stephen Curry", "latest"), report)
                with self.assertRaisesRegex(ValueError, "already has different inputs"):
                    run_report(database, "curry", "Stephen Curry", "2026-01-04")
            retrieve.assert_not_called()

    def test_retrieval_succeeds_after_one_timeout(self):
        real_retrieve = postgame_report.retrieve_evidence
        lookup = call("How did Stephen Curry play on 2026-01-03?", k=2, use_db=False)

        def timeout_once(*args, **kwargs):
            if retrieve.call_count == 1:
                raise TimeoutError("simulated retrieval timeout")
            return real_retrieve(*args, **kwargs)

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(postgame_report, "retrieve_evidence", side_effect=timeout_once) as retrieve,
            patch.object(
                postgame_report, "resolve_game_query", wraps=postgame_report.resolve_game_query,
            ) as resolve,
            patch.object(postgame_report, "sleep") as wait,
            self.assertLogs(postgame_report.LOGGER, level="WARNING"),
        ):
            database = Path(directory) / "report.sqlite"
            report = run_report(database, "curry", "Stephen Curry", "latest")
            self.assertEqual(retrieve.call_args_list, [lookup, lookup])
            resolve.assert_called_once_with("Stephen Curry", "latest")
            wait.assert_called_once_with(0.1)
            self.assertIn("31 points, 2 rebounds, 5 assists", report)
            self.assertIn("game 22500492, chunk 10441637907f0202.", report)

    def test_retrieval_exhaustion_keeps_only_the_resolved_query(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "report.sqlite"
            with (
                patch.object(
                    postgame_report, "retrieve_evidence",
                    side_effect=TimeoutError("simulated retrieval timeout"),
                ) as retrieve,
                patch.object(
                    postgame_report, "resolve_game_query", wraps=postgame_report.resolve_game_query,
                ) as resolve,
                patch.object(postgame_report, "sleep") as wait,
                self.assertLogs(postgame_report.LOGGER, level="WARNING"),
                self.assertRaisesRegex(
                    RetrievalTimeoutExhausted,
                    r"^Evidence retrieval timed out after 3 attempts\. No report was generated\.$",
                ),
            ):
                run_report(database, "curry", "Stephen Curry", "latest")

            lookup = call("How did Stephen Curry play on 2026-01-03?", k=2, use_db=False)
            self.assertEqual(retrieve.call_args_list, [lookup] * 3)
            self.assertEqual(wait.call_args_list, [call(0.1), call(0.1)])
            resolve.assert_called_once_with("Stephen Curry", "latest")
            with closing(sqlite3.connect(database)) as db:
                self.assertEqual(
                    db.execute(
                        "SELECT resolved_query, evidence_json, report FROM postgame_jobs"
                    ).fetchone(),
                    ("How did Stephen Curry play on 2026-01-03?", None, None),
                )

    def test_unrelated_retrieval_error_is_propagated_without_retry(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(postgame_report, "retrieve_evidence", side_effect=OSError("disk error"))
            as retrieve,
            patch.object(postgame_report, "sleep") as wait,
            self.assertRaisesRegex(OSError, "disk error"),
        ):
            run_report(Path(directory) / "report.sqlite", "curry", "Stephen Curry", "latest")

        retrieve.assert_called_once()
        wait.assert_not_called()
