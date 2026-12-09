"""Run manually after dev_reader, dev_baseline, and both QLoRA smoke phases.

Uses only the standard library. Verifies exported records and adapter bytes,
without loading the MLX model or claiming that an answer is semantically correct.
"""
import hashlib
import json
import math
from pathlib import Path
import random
import struct
import unittest

ROOT = Path(__file__).resolve().parents[1]
COURSE = ROOT / ".local/course"
READER = ROOT / "output/dev_reader"
BASE = ROOT / "output/dev_baseline"
SMOKE = ROOT / "output/qlora_smoke"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def accepted_span(raw, quotes):
    try:
        response = json.loads(raw)
    except ValueError:
        return None, ""
    if not isinstance(response, dict):
        return None, ""
    index, answer = response.get("source"), response.get("answer")
    if type(index) is int and 1 <= index <= len(quotes) and isinstance(answer, str):
        answer = answer.strip()
        if 1 <= len(answer) <= 140 and answer in quotes[index - 1]["text"]:
            return index, answer
    return None, ""


class ReaderRun(unittest.TestCase):
    def test_dev_reader(self):
        info = load(READER / "run_info.json")
        self.assertEqual((info["split"], info["mode"], info["method_type"]),
                         ("dev", "coursework", "retrieval"))
        self.assertTrue(info["model"].strip())
        ids = {q["id"] for q in rows(COURSE / "datas/dev.jsonl")}
        self.assertEqual(len(ids), 50)
        baseline = rows(BASE / "results.jsonl")
        predictions = rows(READER / "results.jsonl")
        for group in (baseline, predictions):
            self.assertCountEqual([r["id"] for r in group], ids)
        self.assertEqual({p.stem for p in (READER / "traces").glob("*.jsonl")}, ids)
        by_id = {r["id"]: r for r in baseline}
        corpus = {d["doc_id"]: d["path"] for d in rows(COURSE / "corpus/documents.jsonl")}
        for row in predictions:
            qid = row["id"]
            with self.subTest(query=qid):
                self.assertEqual(row["doc_ids"], by_id[qid]["doc_ids"])
                quotes = row["evidence"]
                self.assertEqual(quotes, by_id[qid]["evidence"])
                self.assertTrue(1 <= len(quotes) <= 5)
                for quote in quotes:
                    self.assertIn(quote["doc_id"], row["doc_ids"])
                    self.assertTrue(20 <= len(quote["text"]) <= 1200)
                    source = COURSE / "corpus" / corpus[quote["doc_id"]]
                    self.assertTrue(quote["text"] in source.read_text(encoding="utf-8"))
                usage = row["usage"]
                for name in ("model_input_tokens", "model_output_tokens"):
                    self.assertIs(type(usage[name]), int)
                    self.assertGreater(usage[name], 0)
                self.assertLessEqual(usage["model_output_tokens"], 64)
                self.assertEqual(usage["tool_calls"], 0)
                self.assertTrue(0 < usage["elapsed_seconds"] <= 600)
                events = rows(READER / "traces" / f"{qid}.jsonl")
                self.assertEqual(usage["trace_events"], len(events))
                self.assertEqual([e["tool"] for e in events], ["bm25", "select_windows", "extract_answer"])
                for seq, event in enumerate(events, 1):
                    self.assertEqual((event["id"], event["seq"], event["event_type"]),
                                     (qid, seq, "retrieval"))
                    self.assertIsNone(event["error"])
                reader = events[-1]
                self.assertEqual(reader["doc_ids"], [q["doc_id"] for q in quotes])
                output = reader["output"]
                index, answer = accepted_span(output["raw"], quotes)
                self.assertIs(type(output["accepted_source"]), type(index))
                self.assertEqual(output["accepted_source"], index)
                self.assertEqual(row["answer"], answer)
                self.assertEqual(row["status"], "ok" if answer else "no_answer")
        metrics = load(READER / "metrics.json")
        baseline_metrics = load(BASE / "metrics.json")
        for key in ("gold_hit_at_1", "gold_hit_at_5", "gold_hit_at_10", "evidence_recall_at_10"):
            self.assertEqual(metrics[key], baseline_metrics[key])
        self.assertEqual(metrics["completion_rate"], sum(r["status"] == "ok" for r in predictions) / 50)


class QLoRASmoke(unittest.TestCase):
    def test_train_only_split_and_masks(self):
        questions = sorted(rows(COURSE / "datas/train.jsonl"), key=lambda q: q["id"])
        self.assertEqual(len({q["id"] for q in questions}), 100)
        random.Random(2026).shuffle(questions)
        chosen = questions[:20] + questions[90:95]
        samples, masks = load(SMOKE / "examples.json"), load(SMOKE / "masks.json")
        expected = [q["id"] for q in chosen]
        for group in (samples, masks):
            self.assertEqual([r["id"] for r in group], expected)
        self.assertTrue(set(expected[:20]).isdisjoint(expected[20:]))
        config = load(SMOKE / "adapter/adapter_config.json")
        self.assertIs(config["mask_prompt"], True)
        self.assertEqual((config["fine_tune_type"], config["iters"], config["batch_size"]),
                         ("lora", 20, 1))
        for question, sample, mask in zip(chosen, samples, masks):
            with self.subTest(query=question["id"]):
                messages, ids = sample["messages"], sample["ids"]
                self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant"])
                self.assertEqual(len(set(ids)), 3)
                self.assertEqual(messages[1]["content"],
                                 question["question"] + "\nRanked candidate IDs: " + ", ".join(ids))
                self.assertEqual(json.loads(messages[-1]["content"]), {"action": "read", "doc_id": ids[0]})
                for key in ("masked", "supervised"):
                    self.assertIs(type(mask[key]), int)
                    self.assertGreater(mask[key], 0)
                self.assertLessEqual(mask["masked"] + mask["supervised"], config["max_seq_length"])

    def test_training_and_target_token_count(self):
        history = load(SMOKE / "history.json")
        updates = history["updates"]
        self.assertEqual([step["iteration"] for step in updates], list(range(1, 21)))
        self.assertEqual([s["iteration"] for s in history["validation"]], [0, 19, 20])
        self.assertGreater(history["peak_mlx_bytes"], 0)
        self.assertGreater(history["seconds"], 0)
        for step in updates:
            self.assertTrue(math.isfinite(step["train_loss"]) and step["train_loss"] >= 0)
        for step in history["validation"]:
            self.assertTrue(math.isfinite(step["val_loss"]) and step["val_loss"] >= 0)
        # Single epoch, shuffled, batch size one. No prompt or padding tokens
        # should be added to the loss even for the final token of each example.
        counts = [0] + [step["trained_tokens"] for step in updates]
        deltas = [end - start for start, end in zip(counts, counts[1:])]
        targets = [mask["supervised"] for mask in load(SMOKE / "masks.json")[:20]]
        self.assertEqual(sum(deltas), sum(targets), "Check prompt and padding loss masks")
        self.assertCountEqual(deltas, targets)

    def test_adapter_bytes_and_reload(self):
        summary = load(SMOKE / "reload.json")
        data = (SMOKE / "adapter/adapters.safetensors").read_bytes()
        self.assertEqual(len(data), summary["bytes"])
        self.assertEqual(hashlib.sha256(data).hexdigest(), summary["sha256"])
        start = 8 + int.from_bytes(data[:8], "little")
        header = json.loads(data[8:start])
        # This smoke fixture writes float32 LoRA tensors. B starts at zero.
        b_count = changed = 0
        for name, tensor in header.items():
            if not name.endswith("lora_b"):
                continue
            b_count += 1
            self.assertEqual(tensor["dtype"], "F32")
            lo, hi = tensor["data_offsets"]
            self.assertTrue(0 <= lo < hi <= len(data) - start)
            self.assertEqual(hi - lo, 4 * math.prod(tensor["shape"]))
            values = memoryview(data)[start + lo:start + hi]
            self.assertTrue(all(math.isfinite(v) for v, in struct.iter_unpack("<f", values)))
            changed += any(v != 0 for v, in struct.iter_unpack("<f", values))
        self.assertGreater(changed, 0)
        self.assertEqual((b_count, changed), (summary["b_matrices"], summary["updated"]))
        held_out = load(SMOKE / "examples.json")[20:]
        outputs = summary["outputs"]
        self.assertEqual([r["id"] for r in outputs], [r["id"] for r in held_out])
        valid = first = 0
        for row, sample in zip(outputs, held_out):
            try:
                action = json.loads(row["raw"])
            except ValueError:
                action = None
            ok = (isinstance(action, dict) and action.get("action") == "read"
                  and action.get("doc_id") in sample["ids"])
            self.assertIs(row["valid"], ok)
            valid += ok
            first += ok and action["doc_id"] == sample["ids"][0]
        self.assertGreater(valid, 0)
        self.assertEqual(summary["valid_actions"], valid)
        print(f"Held out: {valid}/{len(outputs)} valid, {first}/{len(outputs)} chose the first candidate.")


if __name__ == "__main__":
    unittest.main(verbosity=2)
