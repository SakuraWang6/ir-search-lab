"""CPU protocol tests. Every question, document, prediction and label is synthetic."""
from contextlib import ExitStack, redirect_stdout
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

try:
    import numpy as np
    from experiments import v3_fusion as fusion, v3_rerank as point, v3_select as choice
except ModuleNotFoundError as exc:
    if exc.name not in {"numpy", "scipy", "sklearn", "joblib"}:
        raise
    raise unittest.SkipTest("Install experiments/requirements-rank.txt") from exc

DOCS = [f"d{i}" for i in range(100)]
HOPS = {"history":[{"hits":["d1","A","A","B"]},{"hits":["A","C","d1"]}]}
POOL = DOCS + ["A","B","C"]
SCORED = {"docs":POOL, "logits":list(range(len(POOL)))}


def write_rows(path, records):
    path.write_text("".join(json.dumps(r)+"\n" for r in records))


class PoolChecks(unittest.TestCase):
    def test_per_hop_budget_only_charges_new_docs(self):
        x = [str(i) for i in range(20)]
        history = [{"hits":DOCS[:8]+x[:2]*4+x}, {"hits":DOCS+x}]
        self.assertEqual(point.candidates(DOCS+["unused"], {"history":history}), DOCS+x[:12])
        self.assertEqual(point.candidates(DOCS,HOPS),POOL)
        self.assertEqual(point.candidates(DOCS,{"history":[]}),DOCS)

    def test_pointwise_order_keeps_original_ties_and_logical_tokens(self):
        reranker = object.__new__(point.Reranker)
        reranker.inputs = Mock(return_value=([0,1,2], [[1,2],[4],[5,6,7,8]]))
        reranker.logits = Mock(return_value=np.array([-5.,3.,3.]))
        row = reranker.score("question",["a","b","c"])
        self.assertEqual((row["prefix"],row["suffix_tokens"],row["logical_tokens"]),(3,7,16))
        self.assertEqual(fusion.order(row),["b","c","a"])

    def test_all_fusions_distinct_and_final_quota(self):
        for mode in fusion.CONFIGS:
            with self.subTest(mode=mode):
                a = fusion.fuse(DOCS,HOPS,SCORED,mode)
                self.assertGreaterEqual(len(a),10)
                self.assertEqual(len(set(a)),len(a))
                self.assertTrue(set(a)<=set(POOL))
                result = fusion.final(a,[a[0],"U","V","ignored"])[:10]
                self.assertEqual(result,a[:7]+["U","V",a[7]])
        with self.assertRaises(ValueError):
            fusion.fuse(DOCS,HOPS,SCORED,"unsupported")


class LockChecks(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        out = root/"output/v3"
        out.mkdir(parents=True)
        data = root/".local/course/datas"
        data.mkdir(parents=True)
        self.lock = out/"frozen.json"
        self.out = out
        self.ids = [f"q{i}" for i in range(100)]
        self.folds = []
        for first in range(0,100,20):
            held = self.ids[first:first+20]
            self.folds.append(dict(fit=[i for i in self.ids if i not in held],heldout=held))
        (out/"folds.json").write_text(json.dumps(self.folds))
        (out/"train_base.json").write_text(json.dumps(dict.fromkeys(self.ids,DOCS)))
        (out/"train_hop.json").write_text(json.dumps(dict.fromkeys(self.ids,HOPS)))
        (out/"train_citation_trace.json").write_text(json.dumps({"base":dict.fromkeys(self.ids,[])}))
        self.scored = [dict(id=i,**SCORED) for i in self.ids]
        write_rows(out/"train_rerank.jsonl",self.scored)
        write_rows(data/"train_labels.jsonl",[dict(id=i,gold_doc_ids=["d0"],
                                                   evidence_doc_ids=["d0","C"]) for i in self.ids])
        # A complete synthetic tree, so direct label access outside train fails.
        stack.enter_context(patch.multiple(choice,ROOT=root,OUT=out,LOCK=self.lock))
        self.signatures = stack.enter_context(patch.object(choice,"signatures",return_value={"source":"v1"}))
        stack.enter_context(redirect_stdout(io.StringIO()))

    def test_train_only_selection_and_immutable_lock(self):
        choice.select()
        saved = self.lock.read_bytes()
        method = choice.check()
        self.assertIn(method,choice.CHALLENGERS)
        with self.assertRaises(FileExistsError):
            choice.select()
        self.assertEqual(self.lock.read_bytes(),saved)
        self.signatures.return_value = {"source":"v2"}
        with self.assertRaises(ValueError):
            choice.check()
        self.signatures.return_value = {"source":"v1"}
        manifest = json.loads(saved)
        manifest["selected"] = next(m for m in choice.CHALLENGERS if m!=method)
        self.lock.write_text(json.dumps(manifest))
        with self.assertRaises(ValueError):
            choice.check()

    def test_overlapping_fold_is_rejected_before_freeze(self):
        self.folds[0]["fit"][0] = self.folds[0]["heldout"][0]
        (self.out/"folds.json").write_text(json.dumps(self.folds))
        with self.assertRaises(ValueError):
            choice.select()
        self.assertFalse(self.lock.exists())

    def test_stale_duplicate_or_nonfinite_score_is_rejected(self):
        for override in [dict(docs=POOL[::-1]),dict(id=self.ids[1]),dict(logits=[float("nan")]*len(POOL)),
                         dict(logits=SCORED["logits"][:-1])]:
            rows = [dict(self.scored[0],**override)]+self.scored[1:]
            write_rows(self.out/"train_rerank.jsonl",rows)
            with self.assertRaises(ValueError):
                choice.select()
            self.assertFalse(self.lock.exists())


@unittest.skipUnless((choice.ROOT/".local/course/ir2026.py").exists(),"Staged course runner required")
class ValidationChecks(unittest.TestCase):
    def setUp(self):
        from experiments import v3_validate as run
        self.run = run
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        (root/"output").mkdir()
        self.folder = root/"output/synthetic_results"
        self.rows = [{"id":f"q{i}","question":"synthetic"} for i in range(50)]
        self.votes = [dict(id=q["id"],candidates=DOCS[:25],raw="1, 24, 25",
                           chosen=["d0","d23","d24"],elapsed=7.,input_tokens=51,
                           output_tokens=6) for q in self.rows]
        write_rows(root/"output/list_judgments.jsonl",self.votes)
        clock = [0.]
        self.check = Mock(return_value="hop_light")
        def rank(question,log):
            clock[0] += 1
            log.input_tokens += 9
            log.stage("graph_fusion",{},dict(doc_ids=DOCS,primary=DOCS),DOCS,clock[0])
        def hop(question,seed):
            self.assertEqual(seed,DOCS)
            clock[0] += 2
        def score(question,docs):
            self.assertEqual(docs,POOL)
            clock[0] += 3
            return dict(SCORED,logical_tokens=500)
        def evidence(question,docs,log):
            clock[0] += 4
            return []
        def answer(question,quotes,reader,log):
            clock[0] += 5
            log.input_tokens += 11
            log.output_tokens += 2
            return ""
        def after(cmd,check):
            self.assertTrue(check)
            self.assertEqual(len(self.results()),50)
        self.proc = Mock(side_effect=after)
        self.load = Mock(return_value=self.rows)
        stack.enter_context(patch.multiple(run,ROOT=root,FOLDER=self.folder,rows=self.load,
            check=self.check,GraphRun=lambda name: SimpleNamespace(rank=rank,evidence=evidence),
            HopSearch=lambda:SimpleNamespace(search=hop,history=HOPS["history"]),
            CitationHop=lambda:SimpleNamespace(search=lambda *_:[],history=[]),
            Reranker=lambda:SimpleNamespace(score=score),Generator=lambda name:None,
            read_answer=answer,subprocess=SimpleNamespace(run=self.proc),
            time=SimpleNamespace(monotonic=lambda:clock[0])))
        stack.enter_context(redirect_stdout(io.StringIO()))

    def results(self):
        return list(map(json.loads,(self.folder/"results.jsonl").read_text().splitlines()))

    def test_lock_failure_precedes_question_access(self):
        self.check.side_effect = ValueError("changed source")
        with self.assertRaises(ValueError):
            self.run.run()
        self.load.assert_not_called()
        self.proc.assert_not_called()

    def test_vote_requires_order_and_parse_parity(self):
        record = self.votes[0]
        for override in [dict(elapsed=0),dict(raw="2,4"),dict(candidates=DOCS[:25][::-1])]:
            with self.assertRaises(ValueError):
                self.run.validate_vote(dict(record,**override),DOCS)

    def test_live_order_cost_and_uninterrupted_evaluation(self):
        self.run.run()
        self.load.assert_called_once_with("dev")
        self.assertEqual(self.proc.call_count,3)
        prefix = fusion.fuse(DOCS,HOPS,SCORED,"hop_light")
        expected = fusion.final(prefix,self.votes[0]["chosen"])[:10]
        for row in self.results():
            self.assertEqual(row["doc_ids"],expected)
            usage = row["usage"]
            self.assertEqual(usage["elapsed_seconds"],1+2+3+4+5+7)
            self.assertEqual(usage["model_input_tokens"],9+500+51+11)
            self.assertEqual(usage["model_output_tokens"],6+2)
        write_rows(self.folder/"results.jsonl",self.results()[1:])
        with self.assertRaises(ValueError):
            self.run.run(resume=True)
        self.assertEqual(self.proc.call_count,3)


if __name__ == "__main__":
    unittest.main()
