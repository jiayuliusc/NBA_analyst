"""Verify a real Chrome reload while a postgame report worker is still running."""
from __future__ import annotations

import argparse
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from unittest.mock import patch

from . import postgame_report
from .postgame_web import PostgameServer, ReportJobs


SOURCE = "Source: box_score, game 22500492, chunk 10441637907f0202."
WRITING = "Evidence saved. Preparing report"


def verify(browser, base_url, database, release, resolve, retrieve) -> None:
    from playwright.sync_api import expect

    page = browser.new_page()
    status_requests = []
    page.on(
        "request",
        lambda request: status_requests.append(request) if request.url.endswith("/status") else None,
    )
    page.goto(base_url + "/")
    page.get_by_label("Player full name").fill("Stephen Curry")
    page.get_by_role("button", name="Generate report").click()
    stage = page.locator("#stage")
    expect(stage).to_have_text(WRITING, timeout=20000)

    job_url = page.url
    job_id = page.locator("#job-id").inner_text()
    assert job_url == f"{base_url}/jobs/{job_id}"
    status_url = job_url + "/status"

    def checkpoint():
        with closing(sqlite3.connect(database)) as db:
            return db.execute(
                """
                SELECT resolved_query, evidence_json, report
                FROM postgame_jobs WHERE job_id = ?
                """,
                (job_id,),
            ).fetchone()

    before = checkpoint()
    assert before[0] == "How did Stephen Curry play on 2026-01-03?"
    assert json.loads(before[1])["chunk_id"] == "10441637907f0202"
    assert before[2] is None
    resolve.assert_called_once_with("Stephen Curry", "latest")
    retrieve.assert_called_once_with(before[0], k=2, use_db=False)
    print(
        f"before reload: job_id={job_id}, stage=writing, parsing=1, retrievals=1, "
        "evidence=committed, report=pending",
        flush=True,
    )

    page.route(status_url, lambda route: route.abort(), times=1)
    with page.expect_response(lambda response: response.url == status_url and response.ok) as polled:
        page.reload(wait_until="domcontentloaded")
        expect(page.locator("#connection")).to_have_text("Status connection interrupted. Retrying…")
        expect(page.locator("#connection")).to_be_visible()
    assert page.evaluate("performance.getEntriesByType('navigation')[0].type") == "reload"
    expect(page).to_have_url(job_url)
    expect(page.locator("#job-id")).to_have_text(job_id)
    expect(stage).to_have_text(WRITING)
    expect(page.locator("#connection")).to_be_hidden()
    assert polled.value.json() == {"job_id": job_id, "stage": "writing"}
    expect(page.locator("#report")).to_be_hidden()
    assert checkpoint() == before
    resolve.assert_called_once_with("Stephen Curry", "latest")
    retrieve.assert_called_once_with(before[0], k=2, use_db=False)
    print(
        f"after reload: job_id={job_id}, stage=writing, parsing=1, retrievals=1, "
        "recovered from one aborted status request",
        flush=True,
    )

    release.set()
    expect(stage).to_have_text("Report complete")
    report = page.locator("#report")
    expect(report).to_be_visible()
    expect(report).to_contain_text("31 points, 2 rebounds, 5 assists")
    expect(report).to_contain_text(SOURCE)
    assert report.inner_text() == checkpoint()[2]
    expect(page).to_have_url(job_url)

    def assert_polling_stopped():
        count = len(status_requests)
        # Give a stray poll more than two normal polling intervals to appear.
        page.wait_for_timeout(1750)
        assert len(status_requests) == count

    assert_polling_stopped()
    page.reload(wait_until="domcontentloaded")
    expect(stage).to_have_text("Report complete")
    expect(report).to_contain_text(SOURCE)
    expect(page.locator("#job-id")).to_have_text(job_id)
    assert_polling_stopped()
    assert all(request.url == status_url and request.method == "GET" for request in status_requests)
    resolve.assert_called_once_with("Stephen Curry", "latest")
    retrieve.assert_called_once_with(before[0], k=2, use_db=False)
    print(
        f"complete: job_id={job_id}, parsing=1, retrievals=1, "
        f"status_GETs={len(status_requests)}, polling=stopped",
        flush=True,
    )
    print(report.inner_text(), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel", default="chrome", help="Playwright Chromium channel")
    args = parser.parse_args()
    from playwright.sync_api import sync_playwright

    release = Event()

    def hold_report() -> None:
        if not release.wait(timeout=60):
            raise RuntimeError("Browser demo did not release the worker.")

    with (
        TemporaryDirectory(prefix="nba-browser-") as directory,
        ThreadPoolExecutor(max_workers=1) as executor,
        patch.object(
            postgame_report, "resolve_game_query", wraps=postgame_report.resolve_game_query,
        ) as resolve,
        patch.object(
            postgame_report, "retrieve_evidence", wraps=postgame_report.retrieve_evidence,
        ) as retrieve,
    ):
        database = Path(directory) / "postgame.sqlite"
        jobs = ReportJobs(database, executor, on_evidence_committed=hold_report)
        with PostgameServer(("127.0.0.1", 0), jobs) as server:
            service = Thread(target=server.serve_forever, daemon=True)
            service.start()
            try:
                with sync_playwright() as playwright:
                    with playwright.chromium.launch(channel=args.channel, headless=True) as browser:
                        print(f"browser={args.channel} {browser.version}", flush=True)
                        verify(
                            browser, f"http://127.0.0.1:{server.server_port}", database,
                            release, resolve, retrieve,
                        )
            finally:
                release.set()
                server.shutdown()
                service.join()


if __name__ == "__main__":
    main()
