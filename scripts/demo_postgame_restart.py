"""Compare a cold restart with checkpoint recovery after killing a real worker."""
from __future__ import annotations

import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
from contextlib import closing
from pathlib import Path


JOB_ID = "curry-postgame-demo"
RETRIEVAL_EVENT = "Retrieving evidence"
COMMIT_EVENT = "Evidence committed"
TIMEOUT = 45


def read_job(database: Path) -> tuple:
    with closing(sqlite3.connect(database)) as db:
        return db.execute(
            "SELECT evidence_json, report FROM postgame_jobs WHERE job_id = ?", (JOB_ID,)
        ).fetchone()


def worker_command(database: Path) -> list[str]:
    return [
        sys.executable, "-B", "-m", "scripts.postgame_report",
        "--db", str(database), "--job-id", JOB_ID, "--player", "Stephen Curry",
    ]


def interrupt_after_commit(database: Path) -> tuple[str, int]:
    log = database.with_suffix(".log")
    command = worker_command(database) + ["--pause-after-evidence"]
    with log.open("wb") as output:
        worker = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + TIMEOUT
            while COMMIT_EVENT not in log.read_text().splitlines():
                if worker.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError(f"Worker did not reach the checkpoint:\n{log.read_text()}")
                time.sleep(0.05)

            evidence, report = read_job(database)
            if evidence is None or report is not None:
                raise RuntimeError("Expected committed evidence with no published report.")
        finally:
            if worker.poll() is None:
                worker.kill()
            return_code = worker.wait(timeout=5)

    if return_code != -signal.SIGKILL:
        raise RuntimeError(f"Expected SIGKILL, got process exit code {return_code}.")
    if read_job(database) != (evidence, None):
        raise RuntimeError("Expected only the evidence to survive SIGKILL.")
    return log.read_text(), return_code


def compare_restarts(directory: Path) -> str:
    reports = []
    for label in ("cold", "checkpoint"):
        initial_db = directory / f"{label}.sqlite"
        first_log, return_code = interrupt_after_commit(initial_db)
        # Model a from-scratch restart by discarding intermediate state.
        restart_db = directory / "cold-restart.sqlite" if label == "cold" else initial_db
        result = subprocess.run(
            worker_command(restart_db), capture_output=True, text=True, timeout=TIMEOUT,
        )
        if result.returncode:
            raise RuntimeError(f"Restart failed with exit code {result.returncode}:\n{result.stderr}")

        evidence, report = read_job(restart_db)
        if evidence is None or report is None or result.stdout != report + "\n":
            raise RuntimeError("Restart did not publish the persisted report.")

        before = first_log.splitlines().count(RETRIEVAL_EVENT)
        after = result.stderr.splitlines().count(RETRIEVAL_EVENT)
        if (before, after) != (1, int(label == "cold")):
            raise RuntimeError(f"Unexpected retrieval counts for {label}: {before} + {after}.")
        print(
            f"{label}: exit={return_code}, evidence_before_restart=yes, "
            f"report_before_restart=no, retrievals={before}+{after}={before + after}, "
            "report_after_restart=yes"
        )
        reports.append(report)

    if reports[0] != reports[1] or "chunk 10441637907f0202." not in reports[1]:
        raise RuntimeError("The reports must match and cite the expected Curry box score.")
    return reports[1]


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="nba-postgame-") as directory:
        print(compare_restarts(Path(directory)))


if __name__ == "__main__":
    main()
