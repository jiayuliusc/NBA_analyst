import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.answer_scoring import parse_generation, score_answer
from scripts.improved_retrieval import EvidenceResult
from scripts.rag_with_FT import adapter_fingerprints


class AnswerScoringTests(unittest.TestCase):
    def setUp(self):
        self.item = {"answerable": True, "reference_facts": [
            {"subject": "Stephen Curry", "scope": "2026-01-03", "metric": "points", "value": 31,
             "tolerance": 0, "supporting_chunk_ids": ["a", "b"]},
            {"subject": "Stephen Curry", "scope": "2026-01-03", "metric": "rebounds", "value": 2,
             "tolerance": 0, "supporting_chunk_ids": ["a"]},
        ]}
        self.exact = EvidenceResult(
            "a", "player-game", "He recorded 31 points and 2 rebounds.", 1,
            player="Stephen Curry", date="2026-01-03", game_id="101",
        )
        self.alternative = EvidenceResult(
            "b", "game-level", "Leading player lines: Stephen Curry (Warriors): 31 PTS, 2 REB, 5 AST.", 1,
            date="2026-01-03", game_id="101",
        )

    def claim(self, metric, value, source):
        return {"subject": "Steph Curry", "scope": "2026-01-03", "metric": metric,
                "value": value, "source_ids": [source]}

    def test_partial_answer_and_alternative_citation(self):
        score = score_answer(self.item, [self.claim("points", 31, "b")], False,
                             [self.exact, self.alternative], "ok")
        self.assertFalse(score["answer_accuracy"])
        self.assertEqual(score["reference_facts_found"], 1)
        self.assertEqual(score["supported_cited_claims"], 1)

    def test_wrong_game_citation_independent_of_answer_accuracy(self):
        wrong = EvidenceResult("wrong", "player-game", "31 points.", 1,
                               player="Stephen Curry", date="2026-01-02", game_id="100")
        claims = [self.claim("points", 31, "wrong"), self.claim("rebounds", 2, "a")]
        score = score_answer(self.item, claims, False, [self.exact, wrong], "ok")
        self.assertTrue(score["answer_accuracy"])
        self.assertEqual(score["supported_cited_claims"], 1)
        self.assertEqual(score["claims"][0]["unsupported_cited_ids"], ["wrong"])

    def test_refusal_is_not_a_success_on_answerable_or_failed_requests(self):
        self.assertTrue(score_answer(self.item, [], True, [], "ok")["false_refusal"])
        unanswerable = {"answerable": False, "reference_facts": []}
        self.assertTrue(score_answer(unanswerable, [], True, [], "ok")["task_success"])
        self.assertFalse(score_answer(unanswerable, [], True, [], "timeout")["task_success"])

    def test_parser_keeps_format_errors_visible(self):
        claims, refused, errors = parse_generation(
            "Stephen Curry | 2026-01-03 | PTS | 31 | [10441637907f0202]\nI guess the rest."
        )
        self.assertFalse(refused)
        self.assertEqual(claims[0]["metric"], "points")
        self.assertEqual(claims[0]["source_ids"], ["10441637907f0202"])
        self.assertEqual(errors, ["I guess the rest."])


class AdapterProvenanceTests(unittest.TestCase):
    def test_string_adapter_path_produces_digests(self):
        path = Path(__file__).resolve().parents[1] / "adapters_smoke"
        with patch("scripts.rag_with_FT._resolve_adapter_path", return_value=str(path)):
            self.assertEqual(set(adapter_fingerprints()), {"adapter_config.json", "adapters.safetensors"})
