"""Generate a source-cited single-player postgame report with SQLite checkpoints."""
from __future__ import annotations

import argparse
import json
import logging
import sqlite3
from collections.abc import Callable
from contextlib import closing
from datetime import date
from pathlib import Path
from threading import Event
from time import sleep

from .improved_retrieval import retrieve_evidence
from .query_understanding import understand_query


LOGGER = logging.getLogger(__name__)
MAX_RETRIEVAL_ATTEMPTS = 3
RETRIEVAL_RETRY_DELAY_SECONDS = 0.1


class RetrievalTimeoutExhausted(RuntimeError):
    """The retrieval attempts for this run all timed out."""

CREATE_JOBS = """
CREATE TABLE IF NOT EXISTS postgame_jobs (
    job_id TEXT PRIMARY KEY NOT NULL,
    player_request TEXT NOT NULL,
    date_request TEXT NOT NULL,
    resolved_query TEXT,
    evidence_json TEXT,
    report TEXT,
    CHECK (evidence_json IS NULL OR resolved_query IS NOT NULL),
    CHECK (report IS NULL OR evidence_json IS NOT NULL)
)
"""


def validate_game_date(requested_date: str) -> None:
    if requested_date == "latest":
        return
    try:
        if date.fromisoformat(requested_date).isoformat() == requested_date:
            return
    except ValueError:
        pass
    raise ValueError("Use YYYY-MM-DD or latest for the game date.")


def resolve_game_query(player: str, requested_date: str) -> str:
    validate_game_date(requested_date)

    game = "in his last game" if requested_date == "latest" else f"on {requested_date}"
    intent = understand_query(f"How did {player} play {game}?")
    if not intent.is_player_game_lookup or intent.players[0].casefold() != player.casefold():
        raise ValueError("Use the full name of one player in the local game logs.")

    return f"How did {intent.players[0]} play on {intent.date}?"


def retrieve_box_score(query: str) -> dict:
    intent = understand_query(query)
    for attempt in range(1, MAX_RETRIEVAL_ATTEMPTS + 1):
        LOGGER.info("Retrieving evidence")
        try:
            results = retrieve_evidence(query, k=2, use_db=False)
        except TimeoutError as error:
            if attempt == MAX_RETRIEVAL_ATTEMPTS:
                raise RetrievalTimeoutExhausted(
                    f"Evidence retrieval timed out after {attempt} attempts. No report was generated."
                ) from error
            LOGGER.warning(
                "Evidence retrieval timed out (attempt %d/%d). Retrying in %.1f s.",
                attempt, MAX_RETRIEVAL_ATTEMPTS, RETRIEVAL_RETRY_DELAY_SECONDS,
            )
            sleep(RETRIEVAL_RETRY_DELAY_SECONDS)
        else:
            break

    if not results:
        raise ValueError(f"No local box score for {intent.players[0]} on {intent.date}.")
    if len(results) != 1:
        raise ValueError(f"Expected one local box score for {intent.players[0]} on {intent.date}.")

    row = results[0]
    if (
        row.player != intent.players[0]
        or row.date != intent.date
        or row.chunk_type != "player-game"
        or row.source_type != "box_score"
        or not (row.game_id and row.chunk_id and row.text)
    ):
        raise ValueError("The retrieved evidence does not match the requested player and game.")
    return {
        "player": row.player,
        "date": row.date,
        "game_id": row.game_id,
        "text": row.text,
        "chunk_id": row.chunk_id,
        "source_type": row.source_type,
    }


def create_job(db: sqlite3.Connection, job_id: str, player: str, requested_date: str) -> None:
    db.execute(
        """
        INSERT INTO postgame_jobs (job_id, player_request, date_request)
        VALUES (?, ?, ?) ON CONFLICT (job_id) DO NOTHING
        """,
        (job_id, player, requested_date),
    )


def format_box_score(evidence: dict) -> str:
    return (
        f"# Postgame report — {evidence['player']} ({evidence['date']})\n\n"
        f"{evidence['text']}\n\n"
        f"Source: {evidence['source_type']}, game {evidence['game_id']}, "
        f"chunk {evidence['chunk_id']}."
    )


def run_report(
    database: Path,
    job_id: str,
    player: str,
    requested_date: str,
    *,
    pause_after_evidence: bool = False,
    on_evidence_committed: Callable[[], None] | None = None,
    format_report: Callable[[dict], str] = format_box_score,
    resolve_query: Callable[[str, str], str] | None = None,
    retrieve: Callable[[str], dict] | None = None,
) -> str:
    with closing(sqlite3.connect(database)) as db:
        db.execute("PRAGMA synchronous = FULL")
        db.execute(CREATE_JOBS)
        with db:
            create_job(db, job_id, player, requested_date)

        saved_player, saved_date, resolved_query, evidence_json, report = db.execute(
            """
            SELECT player_request, date_request, resolved_query, evidence_json, report
            FROM postgame_jobs WHERE job_id = ?
            """,
            (job_id,),
        ).fetchone()
        if (saved_player, saved_date) != (player, requested_date):
            raise ValueError(f"Job {job_id!r} already has different inputs.")
        if report is not None:
            return report

        # A non-NULL payload marks the stage complete in the same write.
        if resolved_query is None:
            resolved_query = (resolve_query or resolve_game_query)(player, requested_date)
            with db:
                db.execute(
                    "UPDATE postgame_jobs SET resolved_query = ? WHERE job_id = ?",
                    (resolved_query, job_id),
                )

        if evidence_json is None:
            evidence_json = json.dumps((retrieve or retrieve_box_score)(resolved_query), ensure_ascii=False)
            with db:
                db.execute(
                    "UPDATE postgame_jobs SET evidence_json = ? WHERE job_id = ?",
                    (evidence_json, job_id),
                )
            LOGGER.info("Evidence committed")
            if pause_after_evidence:
                Event().wait()
            if on_evidence_committed is not None:
                on_evidence_committed()
        else:
            LOGGER.info("Reusing committed evidence")

        report = format_report(json.loads(evidence_json))
        with db:
            db.execute(
                "UPDATE postgame_jobs SET report = ? WHERE job_id = ?", (report, job_id)
            )
        return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True, help="Path to the local SQLite database")
    parser.add_argument("--job-id", required=True, help="Reuse the same ID and inputs to resume")
    parser.add_argument("--player", required=True, help="Full player name from the local data")
    parser.add_argument("--date", default="latest", help="Game date (YYYY-MM-DD) or latest")
    parser.add_argument(
        "--pause-after-evidence", action="store_true",
        help="Demo only: pause immediately after the evidence transaction commits",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        report = run_report(
            args.db, args.job_id, args.player.strip(), args.date,
            pause_after_evidence=args.pause_after_evidence,
        )
    except (ValueError, sqlite3.Error, RetrievalTimeoutExhausted) as error:
        parser.exit(1, f"{error}\n")

    print(report)


if __name__ == "__main__":
    main()
