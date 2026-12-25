import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from html import unescape
from http.client import HTTPConnection
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep
from unittest.mock import patch
from urllib.parse import urlencode

from scripts import ask_nba, postgame_report
from scripts.postgame_web import PostgameServer, ReportJobs


class PostgameWebTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        executor = self.enterContext(ThreadPoolExecutor(max_workers=1))
        ask_executor = self.enterContext(ThreadPoolExecutor(max_workers=1))
        self.release = Event()
        self.evidence_committed = Event()

        def hold_report():
            self.evidence_committed.set()
            if not self.release.wait(timeout=10):
                raise RuntimeError("Test did not release the worker.")

        self.jobs = ReportJobs(
            Path(directory) / "postgame.sqlite", executor, on_evidence_committed=hold_report,
            ask_executor=ask_executor,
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


    def submit_question(self, question):
        code, headers, _ = self.request("POST", "/ask", {"question": question})
        self.assertEqual(code, 303)
        return headers["Location"]

    def test_ask_answers_with_exact_evidence_and_keeps_box_score_available(self):
        self.release.set()
        question = "How many points did LeBron James score on 2026-01-04?"
        answer = "LeBron James scored 26 points on January 4, 2026."
        provider_entered = Event()
        provider_release = Event()
        self.addCleanup(provider_release.set)

        def read_answer(_):
            provider_entered.set()
            if not provider_release.wait(timeout=10):
                raise TimeoutError
            return json.dumps({"choices": [{
                "finish_reason": "stop", "message": {"content": answer},
            }]}).encode()

        with (
            patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-secret"}, clear=True),
            patch.object(ask_nba, "HTTPSConnection") as connect,
        ):
            response = connect.return_value.getresponse.return_value.__enter__.return_value
            response.status = 200
            response.read.side_effect = read_answer
            home_status, _, page = self.request("GET", "/")
            self.assertEqual(home_status, 200)
            self.assertIn("Ask NBA", page)
            self.assertIn("Box Score", page)

            location = self.submit_question(question)
            self.assertTrue(provider_entered.wait(timeout=5))
            try:
                self.assertEqual(self.status(location)["stage"], "writing")
                code, _, busy = self.request("POST", "/ask", {"question": question})
                self.assertEqual(code, 503)
                self.assertIn("Ask NBA is busy", busy)
                code, headers, _ = self.request(
                    "POST", "/jobs", {"player": "Stephen Curry", "date": "latest"},
                )
                self.assertEqual(code, 303)
                box = self.wait_for_stage(headers["Location"], {"complete", "failed"})
                self.assertEqual(box["stage"], "complete")
                self.assertIn("game 22500492, chunk 10441637907f0202.", box["report"])
            finally:
                provider_release.set()

            job = self.wait_for_stage(location, {"complete", "failed"})
            self.assertEqual(job["stage"], "complete")
            self.assertIn(answer, job["report"])
            self.assertIn("26 points", job["report"].split("Postgame report")[1])
            self.assertIn("game 22500501, chunk d0a9292ddead3ffc.", job["report"])
            self.assertNotIn("test-secret", job["report"])
            connect.assert_called_once_with("openrouter.ai", timeout=ask_nba.REQUEST_TIMEOUT)
            request = connect.return_value.request
            self.assertEqual(request.call_args.args, ("POST", "/api/v1/chat/completions"))
            self.assertEqual(request.call_args.kwargs["headers"]["Authorization"], "Bearer test-secret")
            payload = json.loads(request.call_args.kwargs["body"])
            self.assertEqual(payload["model"], "liquid/lfm-3-1.7b:free")
            self.assertEqual(payload["reasoning"], {"max_tokens": 192, "exclude": True})
            self.assertEqual(
                payload["provider"]["max_price"], {"prompt": 0, "completion": 0, "request": 0},
            )
            self.assertIn(question, payload["messages"][1]["content"])
            self.assertIn("game 22500501", payload["messages"][1]["content"])
            self.assertNotIn("test-secret", json.dumps(payload))

    def test_ask_skips_provider_for_invalid_questions_and_missing_evidence(self):
        self.release.set()
        with (
            patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-secret"}, clear=True),
            patch.object(ask_nba, "HTTPSConnection") as connect,
        ):
            for question in (
                "",
                "Curry\x00",
                "x" * (ask_nba.MAX_QUESTION_CHARS + 1),
            ):
                with self.subTest(question=question):
                    code, headers, page = self.request("POST", "/ask", {"question": question})
                    self.assertEqual(code, 400)
                    self.assertIsNone(headers["Location"])
                    self.assertIn(ask_nba.QUESTION_HELP, unescape(page))

            location = self.submit_question("How did Stephen Curry play on 2026-01-04?")
            job = self.wait_for_stage(location, {"complete", "failed"})
            self.assertEqual(job["stage"], "complete")
            self.assertEqual(job["report"], "No local box score for Stephen Curry on 2026-01-04.")

            invalid_date = self.submit_question("How did Stephen Curry play on 2026-02-30?")
            job = self.wait_for_stage(invalid_date, {"complete", "failed"})
            self.assertEqual(job["stage"], "complete")
            self.assertIn("That date is invalid", job["report"])
            connect.assert_not_called()

    def test_ask_without_key_returns_verified_evidence(self):
        self.release.set()
        with patch.dict(os.environ, clear=True), patch.object(ask_nba, "HTTPSConnection") as connect:
            location = self.submit_question("How did Stephen Curry play in his last game?")
            job = self.wait_for_stage(location, {"complete", "failed"})
            self.assertEqual(job["stage"], "complete")
            self.assertIn("until the site configures OpenRouter", job["report"])
            self.assertIn("31 points, 2 rebounds, 5 assists", job["report"])
            self.assertIn("game 22500492, chunk 10441637907f0202.", job["report"])
            connect.assert_not_called()

    def test_provider_failures_keep_verified_evidence(self):
        evidence = {
            "player": "Stephen Curry", "date": "2026-01-03", "text": "31 points",
            "source_type": "box_score", "game_id": "22500492", "chunk_id": "10441637907f0202",
        }
        cases = [
            ({"OPENROUTER_MODEL": "openai/gpt-5"}, None, None, "no free model is configured"),
            ({}, None, TimeoutError("private details"), "timed out"),
            ({}, 429, b"private details", "rate limited"),
            ({}, 200, b"private details", "unusable answer"),
            ({}, 200, b'{"choices":[]}', "unusable answer"),
            ({}, 200, b'{"choices":[{"finish_reason":"length","message":{"content":"partial"}}]}',
             "did not finish its answer"),
        ]
        for config, status, body, message in cases:
            with (
                self.subTest(message=message, body=body),
                patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-secret", **config}, clear=True),
                patch.object(ask_nba, "HTTPSConnection") as connect,
            ):
                response = connect.return_value.getresponse.return_value.__enter__.return_value
                response.status = status
                if isinstance(body, Exception):
                    connect.return_value.getresponse.side_effect = body
                else:
                    response.read.return_value = body
                report = ask_nba.format_answer(
                    "How did Stephen Curry play in his last game?", {"search": {"box_score": evidence}},
                )
                self.assertIn(message, report)
                self.assertIn("31 points", report)
                self.assertIn("game 22500492, chunk 10441637907f0202.", report)
                self.assertNotIn("private details", report)
                self.assertNotIn("test-secret", report)
                if config:
                    connect.assert_not_called()


    def test_open_monthly_question_completes_and_reloads_with_verified_fallback(self):
        self.release.set()
        with patch.dict(os.environ, clear=True):
            location = self.submit_question("For Dec. 2025, what did Steph put up per game?")
            job = self.wait_for_stage(location, {"complete", "failed"})
            self.assertEqual(job["stage"], "complete")
            self.assertIn("Games logged: 9", job["report"])
            self.assertIn("30.11 points, 4.44 rebounds, 4.78 assists", job["report"])
            self.assertIn("game 22501221, chunk bf480f9909794b05", job["report"])
            self.assertIn("game 22500462, chunk 84e88fff485411dd", job["report"])
            self.assertIn("until the site configures OpenRouter", job["report"])
            code, _, page = self.request("GET", location)
            self.assertEqual(code, 200)
            self.assertIn(job["job_id"], page)
            self.assertEqual(self.status(location), job)
