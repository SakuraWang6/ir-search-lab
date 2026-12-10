"""Train-only checks for V3. Never open validation or test inputs or artifacts."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import joblib
    import numpy as np
    from experiments import v3_oof
except ModuleNotFoundError as exc:
    if exc.name not in {"numpy", "scipy", "joblib", "sklearn"}:
        raise
    raise unittest.SkipTest("Install experiments/requirements-rank.txt") from exc


def read(path):
    return json.loads(path.read_text())


class TrainIsolation(unittest.TestCase):
    def check_partition(self, folds, expected_ids):
        self.assertEqual(len(folds), 5)
        held = []
        for fold in folds:
            fit, leave = fold["fit"], fold["heldout"]
            self.assertEqual((len(fit), len(leave)), (80,20))
            self.assertTrue(set(fit).isdisjoint(leave))
            self.assertEqual(set(fit+leave), expected_ids)
            held.extend(leave)
        self.assertCountEqual(held, expected_ids)

    def test_fold_labels_features_and_stable_candidate_order(self):
        docs = np.array([f"d{i}" for i in range(120)])
        # Give each query a distinct row marker and one positive. Reverse the
        # candidate order so confusing pool indices and doc indices is observable.
        pool = np.arange(len(docs))[::-1]
        data = [(f"q{i}", np.full((len(pool),3),i), pool, None, None) for i in range(100)]
        truth = {f"q{i}":{"gold_doc_ids":[f"d{i}"]} for i in range(100)}
        primary_seen, secondary_seen = [], []
        case = self

        def train_only(split):
            case.assertEqual(split,"train")
            return truth

        class Primary:
            def __init__(self, **kwargs):
                pass

            def fit(self,x,y,sample_weight):
                self.members = set(x[:,0])
                case.assertEqual(len(self.members),80)
                case.assertEqual(x.shape,(80*120,2))
                np.testing.assert_array_equal(y, x[:,0] == np.tile(pool,80))
                np.testing.assert_array_equal(sample_weight, np.where(y,10.,1.))

            def predict_proba(self,x):
                case.assertEqual(x.shape,(120,2))
                case.assertTrue(self.members.isdisjoint(x[:,0]))
                primary_seen.append(x[0,0])
                return np.zeros((len(x),2))

        def secondary_fit(batch,ids,y):
            self.assertEqual(set(y), {r[0] for r in batch})
            self.assertEqual(len(y),80)
            return {r[1][0,0] for r in batch}

        def secondary_score(members,x):
            self.assertTrue(members.isdisjoint(x[:,0]))
            secondary_seen.append(x[0,0])
            return {"joint": np.zeros(len(x))}

        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()), patch.multiple(
            v3_oof, OUT=Path(tmp), Semantic=lambda: SimpleNamespace(docs=docs),
            make_data=lambda f,split: data if split=="train" else self.fail(split),
            labels=train_only, HistGradientBoostingClassifier=Primary,
            fit=secondary_fit, score=secondary_score,
        ), patch.object(joblib,"load",return_value=([SimpleNamespace(n_features_in_=2)],None)):
            v3_oof.main()
            self.check_partition(read(Path(tmp)/"folds.json"), set(truth))
            actual = read(Path(tmp)/"train_base.json")
        self.assertCountEqual(primary_seen,range(100))
        self.assertCountEqual(secondary_seen,range(100))
        self.assertEqual(actual,{q:docs[pool[:100]].tolist() for q in truth})

    @unittest.skipUnless((v3_oof.OUT/"train_base.json").exists(),"Generate train OOF first")
    def test_train_artifacts_cover_all_questions_without_shared_evidence(self):
        data = v3_oof.ROOT/".local/course/datas"
        questions = [json.loads(s)["id"] for s in (data/"train.jsonl").read_text().splitlines()]
        truth = v3_oof.labels("train")
        self.assertCountEqual(questions,truth.keys())
        docs = {json.loads(s)["doc_id"] for s in
                (data.parent/"corpus/documents.jsonl").read_text().splitlines()}
        folds = read(v3_oof.OUT/"folds.json")
        self.check_partition(folds,set(questions))
        for fold in folds:
            for target in ("gold_doc_ids","evidence_doc_ids"):
                seen = {d for i in fold["fit"] for d in truth[i][target]}
                held = {d for i in fold["heldout"] for d in truth[i][target]}
                self.assertTrue(seen.isdisjoint(held))
        base = read(v3_oof.OUT/"train_base.json")
        self.assertEqual(set(base),set(questions))
        for qid,ranking in base.items():
            self.assertEqual((len(ranking),len(set(ranking))),(100,100),qid)
            self.assertTrue(set(ranking)<=docs,qid)


if __name__ == "__main__":
    unittest.main()
