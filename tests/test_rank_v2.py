"""CPU checks for the second retrieval study. No model or course files needed."""
import contextlib
import io
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import Mock, patch

try:
    import numpy as np
    from experiments import clues, entity_rank, learn_rank, links
except ModuleNotFoundError as exc:
    if exc.name not in {"numpy", "sklearn", "scipy"}:
        raise
    raise unittest.SkipTest("Install experiments/requirements-rank.txt in the project venv") from exc


class ClueTests(unittest.TestCase):
    def test_only_development_splits(self):
        with patch.object(clues, "DATA", Mock()) as root:
            with self.assertRaises(ValueError):
                clues.rows("unavailable")
            self.assertFalse(root.mock_calls)

    def test_parts_are_bounded_and_keep_original(self):
        sentences = [f"Clue {i} gives us six more words." for i in range(18)]
        question = " ".join(sentences)
        fragments = clues.parts(question)
        self.assertEqual(fragments[0], question)
        self.assertLessEqual(len(fragments), 10)
        self.assertEqual(" ".join(fragments[1:]), question)
        self.assertEqual(clues.parts("A short question?"), ["A short question?"])

    def test_score_columns_and_ties(self):
        # These four rank columns are addressed directly by the supervised model.
        scores = np.array([[2., 2., 0.], [0., 1., 2.], [0., 3., 1.]])
        x = np.concatenate([clues.views(scores), clues.views(scores[::-1])]).T
        np.testing.assert_array_equal(x[:, 1], [1, 2, 4])
        np.testing.assert_array_equal(x[:, 4], [4, 1, 1])
        np.testing.assert_array_equal(x[:, 13], [4, 1, 2])
        np.testing.assert_array_equal(x[:, 16], [1, 2, 1])
        flat = clues.views(np.zeros((1, 7)))
        self.assertTrue(np.isfinite(flat).all())
        np.testing.assert_array_equal(flat[1], np.full(7, 8))


class GraphTests(unittest.TestCase):
    def test_sqlite_graph_discards_nonwords_singletons_and_self(self):
        with tempfile.TemporaryDirectory() as temp:
            db_path, graph = Path(temp)/"db", Path(temp)/"graph.npz"
            db = sqlite3.connect(db_path)
            with db:
                db.execute("CREATE TABLE docs (id TEXT, i INTEGER)")
                db.execute("CREATE TABLE terms (word TEXT, postings BLOB)")
                db.executemany("INSERT INTO docs VALUES (?,?)", [(f"d{i}", i) for i in range(5)])
                for word, ids in [("alps", [0, 1]), ("2080", [0, 2]), ("hay", [0, 3]),
                                  ("single", [0]), ("fjord", [2, 3])]:
                    blob = np.array([(j, 1) for j in ids], dtype=np.uint32).tobytes()
                    db.execute("INSERT INTO terms VALUES (?, ?)", (word, blob))
            db.close()
            with patch.object(links, "INDEX", db_path), patch.object(links, "GRAPH", graph), \
                    contextlib.redirect_stdout(io.StringIO()):
                links.build(k=3)
            with np.load(graph) as g:
                self.assertEqual(g["docs"].tolist(), ["d0", "d1", "d2", "d3", "d4"])
                np.testing.assert_array_equal(g["links"][:4, 0], [1, 0, 3, 2])
                np.testing.assert_allclose(g["sim"][:4, 0], 1)
                np.testing.assert_array_equal(g["sim"][:, 1:], 0)
                np.testing.assert_array_equal(g["sim"][4], 0)

    def test_online_and_offline_ties_include_the_same_documents(self):
        scores = np.random.default_rng(0).integers(0, 5, 100)
        rank = entity_rank.EntityRank.__new__(entity_rank.EntityRank)
        rank.docs = [str(i) for i in range(100)]
        rank.features = Mock(return_value=scores)
        rank.score = Mock(return_value=scores)
        predicted = entity_rank.measure(rank, [{"id": "q"}], [scores], ())
        self.assertEqual(predicted["q"], rank.rank("query", ()))
        self.assertEqual(predicted["q"], [str(i) for i in np.flatnonzero(scores == 4)[:10]])

    def test_propagation_moves_evidence_to_a_distinct_document(self):
        rank = entity_rank.EntityRank.__new__(entity_rank.EntityRank)
        n = 110
        rank.docs = [str(i) for i in range(n)]
        rank.size = rank.source = rank.wiki = np.zeros(n)
        rank.title_docs = {"clue": [3]}
        rank.src, rank.dst, rank.edge = np.array([2, 4]), np.array([7, 8]), np.ones(2)
        rank.sparse = Mock(first=np.arange(n))
        rank.sparse.scores.return_value = np.eye(1, n, 2).ravel()
        p, c, t, g = rank.features("clue")
        np.testing.assert_array_equal(c, p)
        self.assertEqual(np.flatnonzero(t).tolist(), [3])
        self.assertEqual(np.flatnonzero(g).tolist(), [7])
        self.assertEqual(rank.rank("clue", (0, .1, .6, .1, .05, 0), limit=3), ["2", "7", "3"])
        rank.sparse.scores.return_value = np.zeros(n)
        np.testing.assert_array_equal(rank.features("missing"), 0)


class SupervisionTests(unittest.TestCase):
    def test_reject_unknown_split_before_opening_data(self):
        with patch.object(learn_rank, "DATA", Mock()) as folder, patch.object(np, "load") as load:
            with self.assertRaises(ValueError):
                learn_rank.labels("unavailable")
            with self.assertRaises(ValueError):
                learn_rank.dataset(Mock(), "unavailable")
            self.assertFalse(folder.mock_calls)
            load.assert_not_called()

    def test_reject_misordered_query_or_document_cache(self):
        rank = Mock(docs=["b", "a"])
        rank.features.return_value = np.zeros((4, 2))
        questions = [{"id": str(i), "question": f"clue {i}"} for i in range(2)]
        with tempfile.TemporaryDirectory() as tmp, patch.object(entity_rank, "ROOT", Path(tmp)), \
                patch.object(learn_rank, "ROOT", Path(tmp)):
            (Path(tmp)/".local").mkdir()
            entity_rank.cache_features(rank, questions, "train")
            for order, docs in [(questions[::-1], rank.docs), (questions, rank.docs[::-1])]:
                with patch.object(learn_rank, "rows", return_value=order), \
                        self.assertRaisesRegex(ValueError, "order"):
                    learn_rank.dataset(Mock(docs=docs), "train")

    def test_pool_retains_remote_semantic_and_graph_hits(self):
        n = 500
        f = learn_rank.Features.__new__(learn_rank.Features)
        f.size = f.source = np.zeros(n)
        f.static = [np.zeros(n) for _ in range(6)]
        f.links = np.zeros((n, 2), dtype=int)
        f.sim = np.zeros((n, 2))
        x = np.full((n, 24), n+1., dtype=float)
        x[-1, 13] = 1
        x[-2, 1] = 1
        features = np.zeros((4, n))
        features[3, -3] = 1.
        with patch.object(learn_rank, "labels", side_effect=AssertionError("label read")):
            matrix, pool, base, hybrid = f.transform(x, features)
        self.assertTrue({n-1, n-2, n-3}.issubset(pool))
        self.assertEqual(len(pool), len(set(pool)))
        self.assertEqual(matrix.shape[0], len(pool))
        self.assertTrue(np.isfinite(matrix).all())
        self.assertEqual(pool[np.argmax(base)], n-3)
        self.assertGreater(np.max(hybrid), 0.)

    def test_fit_aligns_rows_by_id_and_uses_only_fold_members(self):
        docs = np.array(["a", "b", "c"])
        train = [("second", np.array([[4], [6]]), np.array([2, 0])),
                 ("first", np.array([[9]]), np.array([1]))]
        truth = {"first": {"gold_doc_ids": ["b"]}, "second": {"gold_doc_ids": ["a"]},
                 "heldout": {"gold_doc_ids": ["c"]}}
        with patch.object(learn_rank, "HistGradientBoostingClassifier") as constructor:
            learn_rank.fit(train, docs, "gold_doc_ids", truth)
        args, kwargs = constructor.return_value.fit.call_args
        np.testing.assert_array_equal(args[0].ravel(), [4, 6, 9])
        np.testing.assert_array_equal(args[1], [False, True, True])
        self.assertGreater(kwargs["sample_weight"][1], kwargs["sample_weight"][0])

    def test_predict_uses_candidate_indices_and_no_labels(self):
        model = Mock()
        model.predict_proba.return_value = np.array([[.6, .4], [.1, .9], [.1, .9]])
        data = [("query", np.ones((3, 2)), np.array([3, 0, 2]), np.ones(3), np.ones(3))]
        with patch.object(learn_rank, "labels", side_effect=AssertionError("label read")):
            out = learn_rank.predict([model, model], data, np.array(["a", "b", "c", "d"]))
        self.assertEqual(out["query"]["joint"], ["a", "c", "d"])
        for ranking in out["query"].values():
            self.assertCountEqual(ranking, ["a", "c", "d"])

    def test_hit_and_recall_have_different_denominators(self):
        pred = {"one": {"blend": ["a", "b"]}, "two": {"blend": ["d"]}}
        truth = {"two": {"gold_doc_ids": ["q"], "evidence_doc_ids": ["d", "m", "n", "q"]},
                 "one": {"gold_doc_ids": ["b"], "evidence_doc_ids": ["a", "b"]}}
        metrics = learn_rank.metrics(pred, truth)["blend"]
        self.assertEqual((metrics["1"], metrics["10"]), (0, 1))
        self.assertAlmostEqual(metrics["recall"], .625)
        entity_pred = {i: p["blend"] for i, p in pred.items()}
        entity_truth = [dict(row, id=i) for i, row in truth.items()]
        self.assertEqual(entity_rank.evaluate(entity_pred, entity_truth), (1, .625))


if __name__ == "__main__":
    unittest.main()
