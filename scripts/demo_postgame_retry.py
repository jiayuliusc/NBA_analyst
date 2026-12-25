"""Demonstrate postgame retrieval retries with simulated TimeoutError exceptions."""
from __future__ import annotations

import logging
import sqlite3
import tempfile
from contextlib import closing, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from . import postgame_report


JOB_ID = "curry-retry-demo"
RESOLVED_QUERY = "How did Stephen Curry play on 2026-01-03?"
SOURCE = "Source: box_score, game 22500492, chunk 10441637907f0202."
EXHAUSTED_MESSAGE = "Evidence retrieval timed out after 3 attempts. No report was generated."


def read_checkpoint(database: Path) -> tuple[str | None, str | None, str | None]:
    with closing(sqlite3.connect(database)) as db:
        return db.execute(
            "SELECT resolved_query, evidence_json, report FROM postgame_jobs WHERE job_id = ?",
            (JOB_ID,),
        ).fetchone()


def run_case(database: Path, label: str, simulated_timeouts: int) -> str:
    real_retrieve = postgame_report.retrieve_evidence
    stdout, stderr = StringIO(), StringIO()

    def retrieve_with_timeouts(query: str, **kwargs):
        if read_checkpoint(database) != (RESOLVED_QUERY, None, None):
            raise RuntimeError("Expected a committed game query before each retrieval attempt.")
        if retrieve.call_count <= simulated_timeouts:
            raise TimeoutError("simulated retrieval timeout")
        return real_retrieve(query, **kwargs)

    exit_code = 0
    with (
        patch.object(
            postgame_report, "resolve_game_query", wraps=postgame_report.resolve_game_query,
        ) as resolve,
        patch.object(postgame_report, "retrieve_evidence", side_effect=retrieve_with_timeouts)
        as retrieve,
        redirect_stdout(stdout),
        redirect_stderr(stderr),
    ):
        try:
            postgame_report.main([
                "--db", str(database), "--job-id", JOB_ID, "--player", "Stephen Curry",
            ])
        except SystemExit as error:
            exit_code = error.code

    resolved_query, evidence, report = read_checkpoint(database)
    report_output = stdout.getvalue()
    terminal_error = stderr.getvalue()
    expected = {
        "recover": (1, 2, 0),
        "exhaust": (1, 3, 1),
        "resume": (0, 1, 0),
    }[label]
    observed = (resolve.call_count, retrieve.call_count, exit_code)
    if observed != expected or resolved_query != RESOLVED_QUERY:
        raise RuntimeError(f"Unexpected stage counts or exit code for {label}: {observed}.")

    if exit_code == 1:
        if (evidence, report, report_output, terminal_error) != (
            None, None, "", EXHAUSTED_MESSAGE + "\n",
        ):
            raise RuntimeError("Expected the CLI error and no evidence or report after exhaustion.")
    elif (
        evidence is None or report is None or report_output != report + "\n"
        or SOURCE not in report or "31 points, 2 rebounds, 5 assists" not in report
        or terminal_error
    ):
        raise RuntimeError("Expected the persisted Curry report and its exact citation on stdout.")

    print(
        f"{label}: parsing={resolve.call_count}, retrievals={retrieve.call_count}, "
        f"exit={exit_code}, resolved_query=committed, "
        f"evidence={'yes' if evidence is not None else 'no'}, "
        f"report={'yes' if report is not None else 'no'}",
        flush=True,
    )
    if exit_code == 1:
        print(f"stdout={report_output!r}", flush=True)
        print(f"stderr: {terminal_error.rstrip()}", flush=True)
    return report_output


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    with tempfile.TemporaryDirectory(prefix="nba-postgame-retry-") as directory:
        recovered = run_case(Path(directory) / "recover.sqlite", "recover", simulated_timeouts=1)
        exhausted_db = Path(directory) / "exhaust.sqlite"
        run_case(exhausted_db, "exhaust", simulated_timeouts=3)
        resumed = run_case(exhausted_db, "resume", simulated_timeouts=0)
        if recovered != resumed:
            raise RuntimeError("The recovered and resumed reports must match.")
        print(recovered, end="")


if __name__ == "__main__":
    main()
