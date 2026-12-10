"""CPU checks for graph ranking. The artifact audit runs when dev_bridge_gold exists."""
from contextlib import ExitStack, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import statistics
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "output/dev_bridge_gold"

try:
    import numpy as np
    from experiments import balanced, bridge, context_rank
except ModuleNotFoundError as exc:
    if exc.name not in {"numpy", "scipy", "sklearn", "joblib"}:
        raise
    raise unittest.SkipTest("Requires experiments/requirements-rank.txt") from exc


def predictor():
    model = Mock()
    model.predict_proba.side_effect = lambda x: np.column_stack([1-x[:, 0], x[:, 0]])
    return model


def example(qid, values, pool):
    return qid, np.array(values)[:, None], np.array(pool), np.ones(len(pool)), np.ones(len(pool))


class GraphTests(unittest.TestCase):
    def test_variable_batch_sizes_stable_ties_and_no_label_reads(self):
        docs = np.array(["z", "w", "y", "x"])
        data = [example("one", [.2, .5, .5], [2, 3, 0]), example("two", [.9, .4], [0, 1])]
        for module, count in [(bridge, 4), (context_rank, 2), (balanced, 3)]:
            with self.subTest(module=module.__name__), patch.object(
                    module, "labels", side_effect=AssertionError("labels in predict")):
                models = [predictor() for _ in range(count)]
                result = module.predict(models, data, docs)
                joint = "j" if module is bridge else "joint"
                self.assertEqual(result["one"][joint], ["x", "z", "y"])
                self.assertEqual(result["two"][joint], ["z", "w"])
                for row in data:
                    self.assertEqual(module.predict(models, [row], docs)[row[0]], result[row[0]])

    def test_balancing_never_adds_positives_and_uses_per_query_mass(self):
        truth = dict(gold_doc_ids=["a", "c", "not-in-pool"], evidence_doc_ids=["a", "b", "c"])
        docs = np.array(["a", "b", "c", "x"])
        for subset in [docs, docs[:2], docs[3:]]:
            mask, wt = balanced.weights(subset, truth, "balanced")
            self.assertEqual(wt[mask].sum(), 20 if mask.any() else 0)
            np.testing.assert_array_equal(wt[~mask], 1)
        mask, wt = balanced.weights(docs, truth, "weak")
        np.testing.assert_array_equal(mask, [True, True, True, False])
        np.testing.assert_array_equal(wt, [12, 3, 12, 1])
        with self.assertRaises(ValueError):
            balanced.weights(docs, truth, "unsupported")

    def test_all_folds_disjoint_and_dev_labels_only_after_predictions(self):
        # Exercise all three drivers with real KFold, mock features and no disk data.
        for module, cls, load, fit in [(bridge, "Bridge", "dataset", "fit"),
                                        (context_rank, "Context", "dataset", "train_models"),
                                        (balanced, "Balanced", "make_data", "fit")]:
            with self.subTest(module=module.__name__), ExitStack() as stack:
                tmp = Path(stack.enter_context(tempfile.TemporaryDirectory()))
                (tmp/"output").mkdir()
                stack.enter_context(patch.object(module, "ROOT", tmp))
                stack.enter_context(patch.object(module, cls, return_value=Mock(docs=["x"])))
                stack.enter_context(patch("joblib.dump"))
                stack.enter_context(redirect_stdout(StringIO()))
                train = [f"q{i}" for i in range(10)]
                dev = ["heldout"]
                seen = []
                def get_labels(split):
                    if split == "dev":
                        self.assertEqual(seen, dev)
                    else:
                        self.assertEqual(split, "train")
                    return {q: dict(gold_doc_ids=["x"], evidence_doc_ids=["x"])
                            for q in (train if split == "train" else dev)}
                def fit_fold(batch, docs, truth):
                    self.assertEqual(set(truth), set(train))
                    self.assertTrue(set(batch) <= set(train))
                    return set(batch)
                def predict(fitted, batch, docs):
                    self.assertFalse(fitted.intersection(batch))
                    if batch == dev:
                        self.assertEqual(fitted, set(train))
                        seen.extend(batch)
                    else:
                        self.assertEqual(fitted.union(batch), set(train))
                    return {q: {"gold": ["x"]} for q in batch}
                stack.enter_context(patch.object(module, load, side_effect=lambda _, s: {"train": train, "dev": dev}[s]))
                stack.enter_context(patch.object(module, "labels", side_effect=get_labels))
                stack.enter_context(patch.object(module, fit, side_effect=fit_fold))
                stack.enter_context(patch.object(module, "predict", side_effect=predict))
                module.main()
                self.assertEqual(seen, dev)


@unittest.skipUnless((ROOT/".local/course/ir2026.py").exists(), "Requires the staged course runner")
class RuntimeTests(unittest.TestCase):
    def test_timer_covers_retrieval_evidence_and_reader_before_evaluation(self):
        from experiments import validate_graph as runner
        clock = [1.]
        def timed(seconds, result):
            def act(*args):
                clock[0] += seconds
                return result
            return act
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            out = Path(tmp)/"dev"
            engine = stack.enter_context(patch.object(runner, "GraphRun")).return_value
            engine.rank.side_effect = timed(2., ["d"])
            engine.evidence.side_effect = timed(3., [{"doc_id":"d", "text":"x"*30}])
            stack.enter_context(patch.object(runner, "Generator"))
            stack.enter_context(patch.object(runner, "read_answer", side_effect=timed(4., "x")))
            stack.enter_context(patch.object(runner.time, "monotonic", side_effect=lambda: clock[0]))
            stack.enter_context(patch.object(runner, "rows", return_value=[dict(id="q", question="clue")]))
            def check_after_write(cmd, **kwargs):
                row = json.loads((out/"results.jsonl").read_text())
                self.assertEqual(row["usage"]["elapsed_seconds"], 9.)
                self.assertEqual(row["answer"], "x")
            proc = stack.enter_context(patch.object(runner.subprocess, "run", side_effect=check_after_write))
            runner.run("bridge_gold", out, True)
            self.assertTrue(any("evaluate.py" in str(c) for c in proc.call_args_list))


@unittest.skipUnless(DEV.exists(), "Requires the optional full dev_bridge_gold run")
class ArtifactTests(unittest.TestCase):
    def test_official_run_matches_offline_top_100_and_includes_trace_time(self):
        offline = json.loads((ROOT/"output/bridge.json").read_text())
        official = json.loads((DEV/"metrics.json").read_text())
        results = list(map(json.loads, (DEV/"results.jsonl").read_text().splitlines()))
        self.assertEqual(official["split"], "dev")
        self.assertEqual(official["method"], "ir-graph-bridge_gold")
        self.assertEqual(len(results), 50)
        self.assertEqual({r["id"] for r in results}, set(offline["predictions"]))
        durations = []
        for row in results:
            q = row["id"]
            top = offline["predictions"][q]["gold"]
            events = list(map(json.loads, (DEV/"traces"/f"{q}.jsonl").read_text().splitlines()))
            graph, = [e for e in events if e["tool"] == "graph_ranking"]
            self.assertEqual(graph["doc_ids"], top)
            self.assertEqual(row["doc_ids"], top[:10])
            elapsed = row["usage"]["elapsed_seconds"]
            self.assertGreater(elapsed, 0.)
            self.assertLessEqual(elapsed, 600.)
            self.assertGreaterEqual(elapsed + 1e-5, sum(e["elapsed_ms"] for e in events)/1000)
            durations.append(elapsed)
        self.assertAlmostEqual(statistics.mean(durations), official["mean_elapsed_seconds"])
        self.assertEqual(offline["dev"]["gold"]["10"], round(official["gold_hit_at_10"]*50))
        self.assertAlmostEqual(offline["dev"]["gold"]["recall"], official["evidence_recall_at_10"])


if __name__ == "__main__":
    unittest.main()
