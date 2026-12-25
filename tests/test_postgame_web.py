import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep
from unittest.mock import patch
from urllib.parse import urlencode

from scripts import postgame_report
from scripts.postgame_web import PostgameServer, ReportJobs


class PostgameWebTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        executor = self.enterContext(ThreadPoolExecutor(max_workers=1))
        self.release = Event()
        self.evidence_committed = Event()

        def hold_report():
            self.evidence_committed.set()
            if not self.release.wait(timeout=10):
                raise RuntimeError("Test did not release the worker.")

        self.jobs = ReportJobs(
            Path(directory) / "postgame.sqlite", executor, on_evidence_committed=hold_report,
        )
        server = self.enterContext(PostgameServer(("127.0.0.1", 0), self.jobs))
        self.port = server.server_port
        service = Thread(target=server.serve_forever, daemon=True)
        service.start()
        self.addCleanup(service.join)
        self.addCleanup(server.shutdown)
        self.addCleanup(self.release.set)

    def request(self, method, path, data=None):
        connection = HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            headers = {"Content-Type": "application/x-www-form-urlencoded"} if data else {}
            connection.request(method, path, urlencode(data) if data else None, headers)
            response = connection.getresponse()
            return response.status, response.headers, response.read().decode()
        finally:
            connection.close()

    def status(self, location):
        code, headers, body = self.request("GET", f"{location}/status")
        self.assertEqual(code, 200)
        self.assertEqual(headers["Cache-Control"], "no-store")
        return json.loads(body)

    def wait_for_stage(self, location, stages):
        deadline = monotonic() + 5
        while monotonic() < deadline:
            job = self.status(location)
            if job["stage"] in stages:
                return job
            sleep(0.01)
        self.fail(f"Expected one of {stages}; last status was {job}")

    def test_status_reconnect_does_not_start_another_worker(self):
        with (
            patch.object(postgame_report, "run_report", wraps=postgame_report.run_report) as run,
            patch.object(
                postgame_report, "resolve_game_query", wraps=postgame_report.resolve_game_query,
            ) as resolve,
            patch.object(
                postgame_report, "retrieve_evidence", wraps=postgame_report.retrieve_evidence,
            ) as retrieve,
        ):
            missing = f"/jobs/{'0' * 32}/status"
            self.assertEqual(self.request("GET", missing)[0], 404)
            run.assert_not_called()
            code, headers, _ = self.request(
                "POST", "/jobs", {"player": "Stephen Curry", "date": "latest"},
            )
            self.assertEqual(code, 303)
            location = headers["Location"]
            self.assertTrue(self.evidence_committed.wait(timeout=5))
            try:
                for _ in range(3):
                    code, _, page = self.request("GET", location)
                    self.assertEqual(code, 200)
                    self.assertIn(location.split("/")[-1], page)
                    self.assertEqual(
                        self.status(location),
                        {"job_id": location.split("/")[-1], "stage": "writing"},
                    )
            finally:
                self.release.set()

            job = self.wait_for_stage(location, {"complete", "failed"})
            self.assertEqual(job["stage"], "complete")
            self.assertIn("game 22500492, chunk 10441637907f0202.", job["report"])
            self.assertEqual(self.status(location), job)
            run.assert_called_once()
            resolve.assert_called_once()
            retrieve.assert_called_once()

    def test_invalid_date_is_rejected_and_missing_box_score_is_a_terminal_failure(self):
        with patch.object(
            postgame_report, "run_report", wraps=postgame_report.run_report,
        ) as run:
            code, headers, _ = self.request(
                "POST", "/jobs", {"player": "Stephen Curry", "date": "2026-02-30"},
            )
            self.assertEqual(code, 400)
            self.assertIsNone(headers["Location"])
            run.assert_not_called()

            code, headers, _ = self.request(
                "POST", "/jobs", {"player": "Stephen Curry", "date": "2026-01-04"},
            )
            self.assertEqual(code, 303)
            location = headers["Location"]
            job = self.wait_for_stage(location, {"complete", "failed"})
            self.assertEqual(job, {
                "job_id": location.split("/")[-1],
                "stage": "failed",
                "error": "No local box score for Stephen Curry on 2026-01-04.",
            })
            self.assertEqual(self.status(location), job)
            run.assert_called_once()
