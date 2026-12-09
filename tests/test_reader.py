"""Boundary tests for passage selection and extractive QA; no MLX required."""
import json
import unittest
from unittest.mock import Mock, patch

from src.reader import extract
from src.solution import best_span, solve


class ExtractTests(unittest.TestCase):
    passages = [{"text": "The name is Jane Doe."}, {"text": "Born in Zürich in 1984."}]

    def test_exact_span_and_one_based_source(self):
        raw = '  {"source": 2, "answer": " Zürich "}\n'
        self.assertEqual(extract(raw, self.passages), ("Zürich", 2))
        self.assertEqual(extract('{"source":1,"answer":"Jane Doe"}', self.passages), ("Jane Doe", 1))

    def test_answer_length_boundary(self):
        evidence = [{"text": "x" * 141}]
        for length in (0, 140, 141):
            with self.subTest(length=length):
                text = "x" * length
                raw = json.dumps({"source": 1, "answer": text})
                self.assertEqual(extract(raw, evidence), (text, 1) if length == 140 else ("", None))

    def test_invalid_source_including_bool(self):
        for source in (-1, 0, 3, True, 1.0, "1", None, [1]):
            with self.subTest(source=source):
                raw = json.dumps({"source": source, "answer": "Jane Doe"})
                self.assertEqual(extract(raw, self.passages), ("", None))

    def test_wrong_passage_paraphrase_and_malformed_response(self):
        for raw in (None, "", "not JSON", "[]", "null", "{}",
                    '{"source": 1, "answer": null}', '{"source": 1, "answer": 12}',
                    '{"source": 1, "answer": "Zürich"}', '{"source": 1, "answer": "JANE DOE"}',
                    '{"source": 1, "answer": "   "}', '{"source": 1, "answer": "Jane ... Doe"}'):
            with self.subTest(raw=raw):
                self.assertEqual(extract(raw, self.passages), ("", None))

    def test_missing_evidence(self):
        for evidence in ([], [{}], [{"text": None}], None):
            with self.subTest(evidence=evidence):
                self.assertEqual(extract('{"source":1,"answer":"Jane"}', evidence), ("", None))


class WindowTests(unittest.TestCase):
    def test_minimum_quote_length(self):
        for length in (0, 19, 20):
            with self.subTest(length=length):
                text = "字" * length
                self.assertEqual(best_span(text, {}), (0, 0, text) if length == 20 else None)

    def test_unicode_offsets_and_tail_window(self):
        text = "文" * 720 + " amber"
        score, offset, excerpt = best_span(text, {"amber": 3.5})
        self.assertEqual((score, offset), (3.5, 360))
        self.assertEqual(excerpt, text[offset:])
        self.assertIn("amber", excerpt)

    def test_each_term_counts_once_and_ties_use_earliest_window(self):
        first = "Cat cat CAT".ljust(20)
        text = first + "cat".ljust(20)
        self.assertEqual(best_span(text, {"cat": 2}, width=20, stride=20), (2, 0, first))


class SolveTests(unittest.TestCase):
    config = {"limits": {"max_doc_ids": 10, "max_evidence_quotes": 5}, "model": "mock"}

    @patch("src.reader.answer")
    @patch("src.solution.search")
    def test_no_valid_quotes_returns_empty_ranking_without_calling_model(self, search, answer):
        for hits in ([], [{"doc_id": "short", "score": 4}]):
            with self.subTest(hits=hits):
                tools = Mock()
                tools.corpus.text.return_value = "x" * 19
                search.return_value = hits, {}
                result = solve({"question": "Unknown"}, tools, self.config)
                self.assertEqual(result["status"], "no_answer")
                self.assertEqual(result["answer"], "")
                self.assertEqual(result["doc_ids"], [])
                self.assertEqual(result["evidence"], [])
                self.assertTrue(tools.record_retrieval.called)
                answer.assert_not_called()

    @patch("src.solution.search")
    def test_retrieval_failure_is_not_silently_converted_to_no_answer(self, search):
        search.side_effect = ValueError("Corpus mismatch")
        with self.assertRaisesRegex(ValueError, "Corpus mismatch"):
            solve({"question": "Any"}, Mock(), self.config)
