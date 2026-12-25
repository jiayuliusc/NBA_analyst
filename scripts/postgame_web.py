"""Serve the local postgame report with reloadable, read-only status polling."""
from __future__ import annotations

import argparse
import json
import logging
import re
import sqlite3
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import partial
from html import escape
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

from . import ask_nba, postgame_report


LOGGER = logging.getLogger(__name__)
JOB_PATH = re.compile(r"/jobs/([0-9a-f]{32})(/status)?")
MAX_FORM_BYTES = 2048
CREATE_FAILURES = """
CREATE TABLE IF NOT EXISTS postgame_web_failures (
    job_id TEXT PRIMARY KEY NOT NULL REFERENCES postgame_jobs(job_id),
    message TEXT NOT NULL
)
"""

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NBA Postgame Report</title>
<style>
  body { font: 1rem/1.5 system-ui, sans-serif; color: #171d2d; background: #f6f7fb;
         margin: 0; }
  main { max-width: 42rem; margin: 3rem auto; padding: 1.5rem; background: white;
         border: 1px solid #dfe3eb; border-radius: .75rem; }
  h1 { margin: 0 0 1.25rem; }
  section + section { border-top: 1px solid #dfe3eb; margin-top: 1.75rem; padding-top: 1rem; }
  h2 { margin: 0 0 .5rem; }
  #question { box-sizing: border-box; width: 100%; }
  [role=alert] { color: #962617; }
  label, input, button { display: block; }
  input, button { font: inherit; padding: .55rem .7rem; margin: .25rem 0 1rem;
                  border: 1px solid #767d8a; border-radius: .35rem; }
  button { background: #17396d; color: white; cursor: pointer; margin-bottom: 0; }
  code, pre { overflow-wrap: anywhere; }
  pre { white-space: pre-wrap; padding: 1rem; background: #f6f7fb; }
  @media (max-width: 46rem) { main { margin: 1rem; } }
</style>
</head>
<body><main><h1>NBA Postgame Report</h1>
__BODY__
</main></body></html>
"""

FORM = f"""<p>NBA game data through January 4, 2026.</p>
<section aria-labelledby="box-score-heading">
<h2 id="box-score-heading">Box Score</h2>
<p>Choose <strong>latest</strong> for that player's latest game in the snapshot.</p>
<form action="/jobs" method="post">
  <label for="player">Player full name</label>
  <input id="player" name="player" value="Stephen Curry" maxlength="120" required>
  <label for="date">Game date (YYYY-MM-DD or latest)</label>
  <input id="date" name="date" value="latest" maxlength="10" required>
  <button type="submit">Generate report</button>
</form>
</section>
<section aria-labelledby="ask-heading">
<h2 id="ask-heading">Ask NBA</h2>
<form action="/ask" method="post">
  <label for="question">Ask a question about NBA games or stats</label>
  <input id="question" name="question" aria-describedby="ask-examples"
    value="How did Stephen Curry play in his last game?"
    maxlength="{ask_nba.MAX_QUESTION_CHARS}" required>
  <p id="ask-examples">Try “What did Curry average in December 2025?”
    or “Who led the Lakers in scoring on 2026-01-04?” Answers use the local game snapshot.</p>
  <button type="submit">Ask NBA</button>
</form>
</section>"""

JOB_PAGE = """<a href="/">New report</a>
<p>Job ID <code id="job-id">__JOB_ID__</code></p>
<p id="stage" role="status">Checking report status…</p>
<p id="connection" role="status" hidden></p>
<pre id="report" hidden></pre>
<script>
  const stage = document.querySelector("#stage");
  const connection = document.querySelector("#connection");
  const report = document.querySelector("#report");
  const labels = {
    parsing: "Resolving request",
    retrieving: "Gathering evidence",
    writing: "Evidence saved. Preparing report",
    complete: "Report complete"
  };
  const interval = 750;
  let retryDelay = interval;

  async function poll() {
    try {
      const response = await fetch(location.pathname + "/status", {
        cache: "no-store",
        signal: AbortSignal.timeout(4000)
      });
      if (response.status === 404) {
        stage.textContent = "This report is unavailable. The demo may have restarted. Select New report to run it again.";
        connection.hidden = true;
        return;
      }
      if (!response.ok) throw new Error("Status request failed");

      const job = await response.json();
      connection.hidden = true;
      stage.textContent = job.error || labels[job.stage];
      if (job.stage === "complete") {
        report.textContent = job.report;
        report.hidden = false;
        return;
      }
      if (job.stage === "failed") return;
      retryDelay = interval;
      setTimeout(poll, interval);
    } catch {
      connection.textContent = "Status connection interrupted. Retrying…";
      connection.hidden = false;
      setTimeout(poll, retryDelay);
      retryDelay = Math.min(retryDelay * 2, 5000);
    }
  }

  poll();
</script>"""


class AskBusy(RuntimeError):
    """The Ask NBA worker is currently handling another job."""


class ReportJobs:
    def __init__(
        self,
        database: Path,
        executor: ThreadPoolExecutor,
        *,
        on_evidence_committed: Callable[[], None] | None = None,
        ask_executor: ThreadPoolExecutor | None = None,
    ) -> None:
        self.database = database.resolve()
        self.executor = executor
        self.ask_executor = ask_executor
        self.ask_active = False
        self.on_evidence_committed = on_evidence_committed
        self.active: set[str] = set()
        self.lock = Lock()
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute(postgame_report.CREATE_JOBS)
            db.execute(CREATE_FAILURES)

    def create(self, player: str, requested_date: str, *, question: str | None = None) -> str:
        job_id = uuid4().hex
        executor = self.ask_executor if question is not None else self.executor
        if executor is None:
            raise RuntimeError("Ask NBA worker is unavailable.")
        with self.lock:
            if question is not None and self.ask_active:
                raise AskBusy
            with closing(sqlite3.connect(self.database)) as db, db:
                postgame_report.create_job(db, job_id, player, requested_date)
            self.active.add(job_id)
            try:
                executor.submit(self.run, job_id, player, requested_date, question)
            except RuntimeError:
                self.active.remove(job_id)
                raise
            if question is not None:
                self.ask_active = True
        return job_id

    def run(self, job_id: str, player: str, requested_date: str, question: str | None) -> None:
        report_options = {}
        if question is not None:
            report_options = {
                "resolve_query": ask_nba.plan_question,
                "retrieve": partial(ask_nba.collect_evidence, question),
                "format_report": partial(ask_nba.format_answer, question),
            }
        try:
            postgame_report.run_report(
                self.database, job_id, player, requested_date,
                on_evidence_committed=self.on_evidence_committed,
                **report_options,
            )
        except (ValueError, postgame_report.RetrievalTimeoutExhausted) as error:
            self.save_failure(job_id, str(error))
        except Exception:
            LOGGER.exception("Postgame job %s failed", job_id)
            self.save_failure(job_id, "Report generation failed. Select New report to try again.")
        finally:
            with self.lock:
                self.active.remove(job_id)
                if question is not None:
                    self.ask_active = False

    def save_failure(self, job_id: str, message: str) -> None:
        try:
            with closing(sqlite3.connect(self.database)) as db, db:
                db.execute(
                    "INSERT INTO postgame_web_failures (job_id, message) VALUES (?, ?)",
                    (job_id, message),
                )
        except sqlite3.Error:
            LOGGER.exception("Could not save failure for postgame job %s", job_id)

    def status(self, job_id: str) -> dict | None:
        with self.lock, closing(sqlite3.connect(self.database.as_uri() + "?mode=ro", uri=True)) as db:
            row = db.execute(
                """
                SELECT resolved_query IS NOT NULL, evidence_json IS NOT NULL, report, message
                FROM postgame_jobs LEFT JOIN postgame_web_failures USING (job_id)
                WHERE job_id = ?
                """,
                (job_id,),
            ).fetchone()
            active = job_id in self.active

        if row is None:
            return None
        resolved, evidence, report, error = row
        if report is not None:
            return {"job_id": job_id, "stage": "complete", "report": report}
        if error is not None:
            return {"job_id": job_id, "stage": "failed", "error": error}
        if not active:
            return {
                "job_id": job_id, "stage": "failed",
                "error": "The report stopped before it finished. Select New report to try again.",
            }
        stage = "parsing"
        if evidence:
            stage = "writing"
        elif resolved:
            stage = "retrieving"
        return {"job_id": job_id, "stage": stage}


class Handler(BaseHTTPRequestHandler):
    server: PostgameServer

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/":
            self.send_page(HTTPStatus.OK, FORM)
            return
        match = JOB_PATH.fullmatch(path)
        if match is None:
            self.send_text(HTTPStatus.NOT_FOUND, "Page not found.")
            return
        job_id, status_suffix = match.groups()
        if not status_suffix:
            self.send_page(HTTPStatus.OK, JOB_PAGE.replace("__JOB_ID__", job_id))
            return
        try:
            job = self.server.jobs.status(job_id)
        except sqlite3.Error:
            LOGGER.exception("Could not read postgame job %s", job_id)
            self.send_text(HTTPStatus.SERVICE_UNAVAILABLE, "Status temporarily unavailable.")
            return
        if job is None:
            self.send_text(HTTPStatus.NOT_FOUND, "Report job not found.")
            return
        self.send_text(HTTPStatus.OK, json.dumps(job), "application/json")

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        if path not in {"/jobs", "/ask"}:
            self.send_text(HTTPStatus.NOT_FOUND, "Page not found.")
            return
        if self.headers.get_content_type() != "application/x-www-form-urlencoded":
            self.send_text(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Submit the report form.")
            return

        is_ask = path == "/ask"
        question = None
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_FORM_BYTES:
                raise ValueError("Invalid report form size.")
            fields = parse_qs(
                self.rfile.read(size).decode("ascii"), keep_blank_values=True,
                max_num_fields=1 if is_ask else 2, errors="strict",
            )
            if is_ask:
                question, = fields.get("question", [""])
                question = question.strip()
                ask_nba.validate_question(question)
                player, requested_date = question, ""
            else:
                player, = fields.get("player", [""])
                requested_date, = fields.get("date", [""])
                player, requested_date = player.strip(), requested_date.strip()
                if not 1 <= len(player) <= 120 or not player.isprintable():
                    raise ValueError("Enter the player's full name.")
                postgame_report.validate_game_date(requested_date)
        except ValueError:
            if is_ask:
                self.send_form_error(HTTPStatus.BAD_REQUEST, ask_nba.QUESTION_HELP)
            else:
                self.send_text(
                    HTTPStatus.BAD_REQUEST,
                    "Enter the player's full name and a date in YYYY-MM-DD format or latest.",
                )
            return
        try:
            job_id = self.server.jobs.create(player, requested_date, question=question)
        except AskBusy:
            self.send_form_error(HTTPStatus.SERVICE_UNAVAILABLE, "Ask NBA is busy. Try again shortly.")
            return
        except (sqlite3.Error, RuntimeError):
            LOGGER.exception("Could not create postgame job")
            self.send_text(HTTPStatus.SERVICE_UNAVAILABLE, "Could not start a report job.")
            return

        self.send_response(HTTPStatus.SEE_OTHER)
        self.send_header("Location", f"/jobs/{job_id}")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def send_form_error(self, status: HTTPStatus, message: str) -> None:
        self.send_page(status, f'<p role="alert">{escape(message)}</p>{FORM}')

    def send_page(self, status: HTTPStatus, body: str) -> None:
        self.send_text(status, PAGE.replace("__BODY__", body), "text/html")

    def send_text(self, status: HTTPStatus, text: str, content_type: str = "text/plain") -> None:
        body = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


class PostgameServer(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int], jobs: ReportJobs) -> None:
        self.jobs = jobs
        super().__init__(address, Handler)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True, help="Path to the local SQLite database")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    with (
        ThreadPoolExecutor(max_workers=1) as executor,
        ThreadPoolExecutor(max_workers=1) as ask_executor,
    ):
        jobs = ReportJobs(args.db, executor, ask_executor=ask_executor)
        with PostgameServer((args.host, args.port), jobs) as server:
            print(f"NBA postgame report at http://{args.host}:{server.server_port}", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
