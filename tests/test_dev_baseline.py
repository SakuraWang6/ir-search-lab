"""Independent acceptance tests for the full, model-free BM25 dev run.

Run after generating and officially evaluating output/dev_baseline. The test
intentionally fails if the full run is missing. Labels are read only here,
after retrieval. No application modules or official metric helpers are imported.
"""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import unicodedata
import unittest


ROOT = Path(__file__).resolve().parents[1]
COURSE = Path(os.environ.get("IR_PROJECT", ROOT.parent / "IR_2026_Project"))
STAGED = ROOT / ".local" / "course" / "corpus"
CORPUS = Path(os.environ.get("IR_CORPUS", STAGED if STAGED.is_dir() else COURSE / "corpus"))
RUN = ROOT / "output" / "dev_baseline"

# Reference counts from the separate full-document, unique-query-term BM25 probe.
PROBE_HITS = {1: 5, 5: 8, 10: 10}
PROBE_RECALL = 0.0969126984126984


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def normalize(text):
    folded = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(folded.split()).strip('"“”')


class DevBaselineAcceptance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (RUN / "metrics.json").is_file():
            raise AssertionError(f"Generate and evaluate the complete BM25 dev run first: {RUN}")
        cls.info = read_json(RUN / "run_info.json")
        cls.results = rows(RUN / "results.jsonl")
        cls.config = read_json(COURSE / "configs" / "default.json")
        cls.docs = {d["doc_id"]: d for d in rows(COURSE / "corpus" / "documents.jsonl")}

    def test_complete_dev_run(self):
        for key in ("release", "protocol_version", "limits"):
            self.assertEqual(self.info[key], self.config[key])
        self.assertEqual(self.info["split"], "dev")
        self.assertEqual(self.info["mode"], "coursework")
        self.assertEqual(self.info["method_type"], "retrieval")
        self.assertTrue(self.info["method"].strip())
        self.assertIsNone(self.info["model"])
        self.assertFalse((self.info.get("agent_module") or "").startswith("examples."))
        self.assertEqual(len(self.docs), 10_000)
        ids = {q["id"] for q in rows(COURSE / "datas" / "dev.jsonl")}
        self.assertEqual(len(ids), 50)
        self.assertCountEqual([r["id"] for r in self.results], ids)
        self.assertEqual({p.stem for p in (RUN / "traces").glob("*.jsonl")}, ids)

    def test_ranked_documents_and_literal_quotes(self):
        limits = self.config["limits"]
        for row in self.results:
            with self.subTest(query=row["id"]):
                self.assertIn(row["status"], {"ok", "no_answer"})
                self.assertIsInstance(row["answer"], str)
                if row["status"] == "ok":
                    self.assertTrue(row["answer"].strip())
                docs = row["doc_ids"]
                self.assertIsInstance(docs, list)
                # Regression check for this specific run: all dev queries have 10+ matches.
                self.assertEqual(len(docs), limits["max_doc_ids"])
                self.assertEqual(len(set(docs)), len(docs))
                self.assertTrue(set(docs) <= self.docs.keys())
                quotes = row["evidence"]
                self.assertTrue(1 <= len(quotes) <= limits["max_evidence_quotes"])
                for quote in quotes:
                    doc_id, text = quote["doc_id"], quote["text"]
                    self.assertIn(doc_id, docs)
                    self.assertTrue(limits["min_quote_chars"] <= len(text) <= limits["max_quote_chars"])
                    meta = self.docs[doc_id]
                    raw = (CORPUS / meta["path"]).read_bytes()
                    self.assertEqual(hashlib.sha256(raw).hexdigest(), meta["sha256"], doc_id)
                    original = raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
                    self.assertTrue(text in original, f"Non-verbatim evidence in {doc_id}")

    def test_trace_and_usage(self):
        for row in self.results:
            qid = row["id"]
            with self.subTest(query=qid):
                usage = row["usage"]
                self.assertTrue(0 <= usage["elapsed_seconds"] <= self.config["limits"]["max_seconds"])
                for key in ("tool_calls", "model_input_tokens", "model_output_tokens"):
                    self.assertIs(type(usage[key]), int)
                    self.assertEqual(usage[key], 0)
                self.assertIs(usage.get("tool_calls_complete", True), True)
                events = rows(RUN / "traces" / f"{qid}.jsonl")
                self.assertTrue(events)
                self.assertEqual(usage["trace_events"], len(events))
                seen = set()
                for index, event in enumerate(events, 1):
                    self.assertEqual((event["id"], event["seq"]), (qid, index))
                    self.assertEqual(event["event_type"], "retrieval")
                    self.assertTrue(event["tool"].strip())
                    self.assertIsInstance(event["arguments"], dict)
                    self.assertTrue(math.isfinite(event["elapsed_ms"]) and event["elapsed_ms"] >= 0)
                    output = json.dumps(event["output"], ensure_ascii=False,
                                        separators=(",", ":"), allow_nan=False)
                    self.assertEqual(event["output_chars"], len(output))
                    self.assertIsInstance(event["doc_ids"], list)
                    self.assertTrue(set(event["doc_ids"]) <= self.docs.keys())
                    seen.update(event["doc_ids"])
                self.assertTrue(set(row["doc_ids"]) <= seen)

    def test_official_scores_and_probe_agree(self):
        labels = {r["id"]: r for r in rows(COURSE / "datas" / "dev_labels.jsonl")}
        metrics = read_json(RUN / "metrics.json")
        self.assertEqual(metrics["evaluation_scope"], "full_split")
        self.assertEqual(metrics["queries"], 50)
        self.assertEqual(metrics["method"], self.info["method"])
        with (RUN / "per_query.csv").open(encoding="utf-8", newline="") as stream:
            report = list(csv.DictReader(stream))
        self.assertCountEqual([r["id"] for r in report], labels.keys())
        by_id = {r["id"]: r for r in report}
        totals = {}
        for row in self.results:
            qid, docs = row["id"], row["doc_ids"]
            gold = set(labels[qid]["gold_doc_ids"])
            evidence = set(labels[qid]["evidence_doc_ids"])
            scores = {f"gold_hit_at_{k}": int(bool(gold.intersection(docs[:k]))) for k in PROBE_HITS}
            scores["evidence_recall_at_10"] = len(evidence.intersection(docs[:10])) / len(evidence)
            answer = row["answer"]
            scores["answer_em"] = int(bool(answer.strip()) and normalize(answer) == normalize(labels[qid]["answer"]))
            self.assertEqual(by_id[qid]["status"], row["status"])
            for name, value in scores.items():
                self.assertAlmostEqual(float(by_id[qid][name]), value, msg=f"{qid} {name}")
                totals[name] = totals.get(name, 0) + value
        for name, total in totals.items():
            self.assertAlmostEqual(metrics[name], total / 50, msg=name)
        for k, count in PROBE_HITS.items():
            self.assertEqual(totals[f"gold_hit_at_{k}"], count)
        self.assertAlmostEqual(metrics["evidence_recall_at_10"], PROBE_RECALL)
        self.assertAlmostEqual(metrics["effect_points_out_of_6"], 6 * PROBE_HITS[10] / 50)
        self.assertAlmostEqual(metrics["completion_rate"], sum(r["status"] == "ok" for r in self.results) / 50)
