"""Synthetic boundary cases. Run with .venv/bin/python -m unittest discover -s tests."""
import contextlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from src.passages import windows

try:
    import numpy as np
except ModuleNotFoundError as exc:
    if exc.name != "numpy":
        raise
    np = None
else:
    from src import ranking, sparse

NEEDS_NUMPY = "Ranking tests require NumPy. Use .venv/bin/python -m unittest discover -s tests -v"


class PassageTests(unittest.TestCase):
    def test_empty_exact_width_and_invalid_overlap(self):
        self.assertEqual(list(windows("")), [])
        self.assertEqual(list(windows("字" * 1000)), [(0, 1000)])
        for overlap in (-1, 500, 1000):
            with self.subTest(overlap=overlap), self.assertRaises(ValueError):
                list(windows("text", overlap=overlap))

    def test_sentence_break_and_unicode_overlap(self):
        text = "月" * 78 + ". " + "語" * 43
        self.assertEqual(list(windows(text, 100, 12)), [(0, 79), (67, len(text))])

    def test_whole_document_coverage_at_window_boundaries(self):
        for text in ("a" * 1001, "a" * 9999, "é" * 909 + "\n" + "🙂 and text " * 260):
            spans = list(windows(text))
            self.assertEqual((spans[0][0], spans[-1][1]), (0, len(text)))
            for a, b in spans:
                self.assertTrue(0 < b - a <= 1000)
            for (a, b), (c, d) in zip(spans, spans[1:]):
                self.assertTrue(a < c < b < d)
                self.assertEqual(b - c, 160)
            self.assertEqual(text, "".join(text[a if i == 0 else a + 160:b]
                                          for i, (a, b) in enumerate(spans)))


@unittest.skipIf(np is None, NEEDS_NUMPY)
class SparseTests(unittest.TestCase):
    def setUp(self):
        # A real temporary index with 20 equal-length passages and 19 documents.
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "docs").mkdir()
        mapping = root / "passages.jsonl"
        parts = ["alpha filler common", "beta beta common", "beta filler common",
                 "alpha filler common", "alpha filler filler"] + ["filler filler filler"] * 15
        spans = []
        for i, text in enumerate(parts):
            doc_id = str(max(i, 1))
            path = root / "docs" / f"{doc_id}.txt"
            prefix = path.read_text() + "\n" if path.exists() else ""
            path.write_text(prefix + text)
            spans.append([doc_id, len(prefix), len(prefix + text)])
        mapping.write_text("".join(json.dumps(row) + "\n" for row in spans))
        self.mapping = mapping
        paths = patch.multiple(sparse, CORPUS=root, PATH=mapping, DB=root / "index.sqlite")
        paths.start()
        self.addCleanup(paths.stop)
        with contextlib.redirect_stdout(io.StringIO()):
            sparse.build()
        self.index = sparse.Sparse()
        self.addCleanup(self.index.db.close)

    def test_df_cutoff_query_deduplication_and_unknown_terms(self):
        # Three hits equal the 15% cutoff. Four hits exceed it.
        index = self.index
        scores = index.scores("ALPHA alpha missing")
        np.testing.assert_array_equal(scores, index.scores("alpha"))
        self.assertEqual(np.flatnonzero(scores).tolist(), [0, 3, 4])
        self.assertAlmostEqual(float(scores[0]), math.log(21 / 3.5), places=5)
        for query in ("common", "", "未知", "absent"):
            self.assertEqual(index.best(index.scores(query)), [])

    def test_max_over_passages_and_top_windows(self):
        index = self.index
        scores = index.scores("beta")
        hits = index.best(scores)
        self.assertEqual([d["doc_id"] for d in hits], ["1", "2"])
        self.assertAlmostEqual(hits[0]["score"], math.log(21 / 2.5) * 4.4 / 3.2, places=5)
        self.assertEqual(index.best(scores, 1), hits[:1])
        self.assertEqual(index.best(scores, 0), [])
        a, b, value = index.windows(scores, "1", 1)[0]
        text = (self.mapping.parent / "docs/1.txt").read_text()
        self.assertEqual(text[a:b], "beta beta common")
        self.assertEqual(value, hits[0]["score"])

    def test_stable_ties_and_stale_mapping(self):
        scores = self.index.scores("alpha")
        self.assertEqual([r["doc_id"] for r in self.index.best(scores)], ["1", "3", "4"])
        self.mapping.write_text(self.mapping.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "mapping"):
            sparse.Sparse()


def hits(*ids):
    return [{"doc_id": doc, "score": 1000 - i} for i, doc in enumerate(ids)]


@unittest.skipIf(np is None, NEEDS_NUMPY)
class RankingTests(unittest.TestCase):
    first = "The author lived in a distant country."
    second = "She published the book in the following year."

    def test_clause_boundaries_merge_and_cap(self):
        self.assertEqual(ranking.clauses(""), [])
        self.assertEqual(ranking.clauses("Who? " + self.first), [])
        self.assertEqual(ranking.clauses(self.first + " " + self.first), [])
        self.assertEqual(ranking.clauses(self.first + " " + self.second), [self.first, self.second])
        many = " ".join(f"The first scientist won award number {i}." for i in range(7))
        parts = ranking.clauses(many)
        self.assertEqual(len(parts), 4)
        self.assertEqual(" ".join(parts), many)

    def test_rrf_missing_routes_ties_and_limits(self):
        self.assertEqual(ranking.fuse([]), [])
        fused = ranking.fuse([(1, hits("c", "b")), (1, hits("a", "b")), (1, [])])
        self.assertEqual(ranking.ids(fused), ["b", "a", "c"])
        self.assertAlmostEqual(fused[0]["score"], 2 * 61 / 62)
        self.assertEqual(ranking.ids(ranking.fuse([(1, hits("z", "a"))], 1)), ["z"])

    def run_sparse(self, variant, query):
        engine = Mock()
        engine.scores.side_effect = lambda q: q
        engine.best.side_effect = lambda q: hits("base") if q == query else hits("new")
        engine.windows.return_value = [(0, 20, 1)]
        log = Mock()
        with patch.object(ranking, "Sparse", return_value=engine), patch.object(
                ranking, "search", return_value=(hits("base"), {})):
            ranker = ranking.Ranker(variant)
            docs, _, _ = ranker.rank(query, log)
        stages = [c.args for c in log.stage.call_args_list]
        for name, _, output, doc_ids, _ in stages:
            self.assertEqual(doc_ids, [h["doc_id"] for h in output["hits"]], name)
        return docs, stages

    def test_q2_isolates_clause_route_and_shares_its_weight(self):
        query = self.first + " " + self.second
        q1, stages1 = self.run_sparse("q1", query)
        q2, stages2 = self.run_sparse("q2", query)
        self.assertEqual(q1, ["base"])
        self.assertEqual(q2, ["base", "new"])
        self.assertNotIn("clause_bm25", [s[0] for s in stages1])
        self.assertEqual([s[1]["query"] for s in stages2 if s[0] == "clause_bm25"],
                         [self.first, self.second])
        pool = next(s[2]["hits"] for s in stages2 if s[0] == "candidates")
        self.assertEqual([h["score"] for h in pool], [2, 1])

    def test_unsplit_q2_and_q1_have_identical_ranking(self):
        self.assertEqual(self.run_sparse("q1", self.first)[0], self.run_sparse("q2", self.first)[0])

    def test_no_hits_and_top_ten_limit(self):
        for candidates in ([], hits(*(str(i) for i in range(130)))):
            with patch.object(ranking, "Sparse") as sparse_cls, patch.object(
                    ranking, "search", return_value=(candidates, {})):
                sparse_cls.return_value.best.return_value = []
                sparse_cls.return_value.windows.return_value = [(0, 25, 1)]
                docs, spans, _ = ranking.Ranker("q1").rank(self.first, Mock())
                self.assertEqual(docs, ranking.ids(candidates[:10]))
                self.assertEqual(list(spans), ranking.ids(candidates[:50]))

    def test_evidence_skips_short_windows_and_uses_original_offsets(self):
        log = Mock()
        log.text.side_effect = lambda d: "⭐" + d * 21
        docs = list("abcdefgh")
        spans = {d: [(1, 20 if d == "a" else 21)] for d in docs}
        with patch.object(ranking, "Sparse"):
            quotes = ranking.Ranker("q1").evidence(docs, spans, None, log)
        self.assertEqual(quotes, [{"doc_id": d, "text": d * 20} for d in "bcdef"])
        self.assertEqual(log.stage.call_args.args[3], list("bcdef"))
