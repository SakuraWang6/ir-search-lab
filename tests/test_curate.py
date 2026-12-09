"""Synthetic teacher fixtures and CPU-only checks for policy data preparation."""
from collections import Counter
from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import random
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
if importlib.util.find_spec("numpy") is None or not (ROOT / ".local/course/ir2026.py").exists():
    raise unittest.SkipTest("Use .venv/bin/python after prepare.py for teacher selection tests.")

from training import curate

LABEL = {"gold_doc_ids": ["g"], "evidence_doc_ids": ["e"], "answer": "Antarctica"}
INITIAL = ["1", "2", "e", "4", "g"]
QUESTION = "Which continent is the southernmost?"
BASE = [{"role": "system", "content": "Search, read or finish."},
        {"role": "user", "content": f"Question: {QUESTION}\nInitial candidates: []"}]


def action(name, value, returned=(), **fields):
    result = {"raw": json.dumps({name: value}), "valid": True, "messages": BASE,
              "returned": list(returned), "action": name, "value": value}
    result.update(fields)
    return result


def episode(*steps, qid="sample", answer="", final=INITIAL):
    return {"id": qid, "initial": INITIAL, "steps": steps, "final": final, "answer": answer}


class SelectionTests(unittest.TestCase):
    def select(self, trajectory):
        reasons = Counter()
        rows = list(curate.examples(trajectory, LABEL, "train", reasons))
        self.assertEqual(sum(reasons.values()), len(trajectory["steps"]))
        for row in rows:
            step = trajectory["steps"][row["turn"]]
            self.assertEqual(row["messages"][:-1], step["messages"])
            self.assertEqual(row["messages"][-1], {"role": "assistant", "content": step["raw"]})
            self.assertFalse(set(row).intersection(LABEL))
        return [r["tier"] for r in rows], reasons

    def test_only_newly_visible_ids_count(self):
        # g is initially ranked fifth and has not been shown. e is already visible.
        steps = [action("search", "southern continent", ["1", "e", "g"]),
                 action("search", "antarctic land", ["g", "e"])]
        tiers, reasons = self.select(episode(*steps))
        self.assertEqual(tiers, ["new_gold"])
        self.assertEqual(reasons["no_new_evidence"], 1)
        t = episode(action("search", "relevant clue", ["e"]))
        t["initial"] = ["1"]
        self.assertEqual(self.select(t)[0], ["new_evidence"])

    def test_read_needs_visible_labeled_doc_and_nonempty_observation(self):
        cases = (("e", "details", ["read_labeled"]), ("g", "unknown ID", []),
                 ("e", "", []), ("1", "not labeled", []))
        for doc_id, text, expected in cases:
            with self.subTest(doc_id=doc_id, text=text):
                step = action("read", doc_id, [doc_id], observation={"id": doc_id, "text": text})
                self.assertEqual(self.select(episode(step))[0], expected)

    def test_only_verified_gold_finish_is_a_target(self):
        for raw, supported, ranked, keep in [
            ("ANTARCTICA", "ANTARCTICA", ["g"], True),
            ("Asia", "Asia", ["g"], False),
            ("Antarctica", "", ["g"], False),
            ("Antarctica", "Antarctica", ["e"], False),
        ]:
            with self.subTest(raw=raw, supported=supported, ranked=ranked):
                trajectory = episode(action("finish", raw), answer=supported, final=ranked)
                self.assertEqual(self.select(trajectory)[0], ["correct_finish"] if keep else [])

    def test_invalid_duplicate_and_post_budget_actions(self):
        steps = (action("read", "1", valid=False),
                 action("search", "old query", [], duplicate=True),
                 action("search", "late query", ["g"]))
        tiers, reasons = self.select(episode(*steps))
        self.assertEqual(tiers, [])
        self.assertEqual(reasons, {"invalid": 2, "duplicate": 1})

    def test_weak_exploration_needs_three_fresh_ids_and_short_query(self):
        for query, returned, keep in (("fresh clues", "abc", True), ("one", "abc", False),
                                      ("word " * 17, "abc", False), ("two words", "ab1", False)):
            with self.subTest(query=query):
                tiers, _ = self.select(episode(action("search", query, returned)))
                self.assertEqual(tiers, ["exploration_only"] if keep else [])


class SplitTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "datas").mkdir()
        (self.root / "episodes").mkdir()
        (self.root / "traces").mkdir()
        patcher = patch.object(curate, "COURSE", self.root)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.meta = {"method": "ir-lab-teacher-v2", "split": "train", "mode": "coursework",
                     "method_type": "agent"}
        self.order = sorted(str(i) for i in range(100))
        random.Random(2026).shuffle(self.order)
        self.results = [{"id": i, "status": "no_answer", "answer": "", "doc_ids": INITIAL}
                        for i in self.order]
        curate.write_jsonl(self.root / "datas/train_labels.jsonl", [dict(LABEL, id=i) for i in self.order])
        curate.write_jsonl(self.root / "datas/train.jsonl", [{"id": i, "question": QUESTION} for i in self.order])
        self.output = self.root / "policy_data"

    def build(self):
        (self.root / "run_info.json").write_text(json.dumps(self.meta))
        curate.write_jsonl(self.root / "results.jsonl", self.results)
        with redirect_stdout(io.StringIO()):
            curate.curate(self.root, self.output)

    def trajectory(self, pos, strong=True):
        qid = self.order[pos]
        docs = self.root / "corpus/docs"
        docs.mkdir(parents=True, exist_ok=True)
        candidates = [{"id": d, "snippet": f"Text of {d}."} for d in INITIAL[:4]]
        for c in candidates:
            (docs / (c["id"] + ".txt")).write_text(c["snippet"])
        context = [{"role": "system", "content": curate.INSTRUCTIONS},
                   {"role": "user", "content": "Question: " + QUESTION +
                    "\nInitial candidates: " + curate.compact(candidates)}]
        observation = {"hits": [{"id": d, "snippet": "example"} for d in "abc"]}
        steps = [action("search", "new query", ["a", "b", "c"], messages=context, observation=observation)]
        context = context + [{"role": "assistant", "content": steps[0]["raw"]},
                             {"role": "user", "content": "Tool observation: " + curate.compact(observation)}]
        if strong:
            steps.append(action("read", "e", ["e"], observation={"id": "e", "text": "clue"}, messages=context))
        else:
            steps.append(action("finish", "UNKNOWN", messages=context))
        events = []
        for step in steps:
            events.append({"event_type": "retrieval", "tool": "generate", "output": {"raw": step["raw"]}})
            if step["action"] != "finish":
                events.append({"event_type": "model_tool", "tool": step["action"], "output": step["observation"],
                               "doc_ids": step["returned"], "arguments": {step["action"]: step["value"]}})
        return episode(*steps, qid=qid), events

    def test_rejects_untrusted_context_or_altered_tool_output(self):
        import copy
        trajectory, trace = self.trajectory(0)
        for field in ("prompt", "observation", "generation", "final", "source"):
            ep, events = copy.deepcopy(trajectory), copy.deepcopy(trace)
            if field == "prompt":
                ep["steps"][1]["messages"][-1]["content"] += " Hidden label"
            elif field == "observation":
                events[1]["output"]["hits"] = []
            elif field == "generation":
                events[0]["output"]["raw"] = "{}"
            elif field == "final":
                ep["final"] = ["different"]
            else:
                (self.root / "corpus/docs/1.txt").write_text("other source")
            with self.subTest(field=field), self.assertRaises(ValueError):
                curate.verify_history(QUESTION, self.results[0], ep, events)

    def test_question_partition_and_suppression_of_weak_duplicates(self):
        for pos in (0, 89, 90, 99, 55):
            qid = self.order[pos]
            trajectory, events = self.trajectory(pos, strong=pos in (0, 90))
            (self.root / f"episodes/{qid}.json").write_text(json.dumps(trajectory))
            curate.write_jsonl(self.root / f"traces/{qid}.jsonl", events)
        self.results[55]["status"] = "timeout"  # A stale file cannot rescue a failed teacher run.
        self.build()
        groups = {}
        for split, positions in (("train", (0, 89)), ("valid", (90, 99))):
            selected = curate.read_jsonl(self.output / f"{split}.jsonl")
            groups[split] = {r["id"] for r in selected}
            self.assertEqual(groups[split], {self.order[i] for i in positions})
            self.assertEqual([(r["tier"], r["turn"]) for r in selected],
                             [("read_labeled", 1), ("exploration_only", 0)])
            self.assertTrue(all(r["split"] == split for r in selected))
        self.assertTrue(groups["train"].isdisjoint(groups["valid"]))
        self.assertEqual(json.loads((self.output / "summary.json").read_text())["missing_episodes"], 96)

    def test_wrong_source_rejected_before_any_labels(self):
        for key, wrong in (("split", "dev"), ("mode", "demo"), ("method", "ir-lab-a1-v2")):
            with self.subTest(key=key), patch.dict(self.meta, {key: wrong}), \
                    patch.object(curate, "read_jsonl") as reader:
                with self.assertRaises(ValueError):
                    self.build()
                reader.assert_not_called()

    def test_duplicate_or_foreign_id_and_id_substitution(self):
        for wrong in ("unrelated", self.order[0]):
            with self.subTest(wrong=wrong), patch.dict(self.results[-1], {"id": wrong}):
                with self.assertRaises(ValueError):
                    self.build()
        (self.root / f"episodes/{self.order[0]}.json").write_text(json.dumps(episode(qid="substitution")))
        with self.assertRaises(ValueError):
            self.build()


def load_prepare_without_mlx():
    # Import the real prepare() with GPU modules replaced before import. Neither
    # model loading nor optimizers are needed to test target boundaries.
    names = ("mlx", "mlx.core", "mlx.optimizers", "mlx_lm", "mlx_lm.tuner",
             "mlx_lm.tuner.datasets", "mlx_lm.tuner.trainer", "mlx_lm.tuner.utils", "training.smoke")
    modules = {name: ModuleType(name) for name in names}
    modules["mlx_lm"].load = Mock(side_effect=AssertionError("unexpected model load"))
    datasets = modules["mlx_lm.tuner.datasets"]
    datasets.CacheDataset = lambda dataset: dataset
    datasets.ChatDataset = Mock()
    modules["mlx_lm.tuner.utils"].linear_to_lora_layers = None
    for key in ("TrainingArgs", "evaluate", "train"):
        setattr(modules["mlx_lm.tuner.trainer"], key, None)
    for key in ("MODEL", "SEED", "History", "completion_loss"):
        setattr(modules["training.smoke"], key, None)
    spec = importlib.util.spec_from_file_location("training._cpu_fixture", ROOT / "training/fit_policy.py")
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    return module


class MaskTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.fit = load_prepare_without_mlx()
        self.target = '{"read":"e"}'
        self.row = {"id": "A", "turn": 1, "tier": "read_labeled", "action": "read", "split": "train",
                    "messages": BASE + [{"role": "assistant", "content": self.target}]}
        self.tok = Mock()
        self.tok.decode.return_value = self.target

    def prepare(self, *samples):
        curate.write_jsonl(self.root / "train.jsonl", samples)
        return self.fit.prepare(self.root, "train", self.tok, {"A"})

    def test_long_excluded_exact_boundary_kept_and_only_suffix_decoded(self):
        self.fit.ChatDataset.return_value.process.side_effect = [(range(2049), 1000), (range(2048), 2037)]
        _, stats = self.prepare(dict(self.row, turn=0), self.row)
        self.assertEqual((stats["kept"], stats["excluded_long"], stats["tokens"]), (1, 1, 11))
        self.tok.decode.assert_called_once_with(range(2037, 2048), skip_special_tokens=True)
        self.assertTrue(all(call.kwargs["mask_prompt"] for call in self.fit.ChatDataset.call_args_list))

    def test_wrong_partition_missing_target_and_prompt_leak_rejected(self):
        self.fit.ChatDataset.return_value.process.return_value = (range(20), 10)
        for row in (dict(self.row, split="valid"), dict(self.row, id="foreign"), dict(self.row, messages=BASE)):
            with self.subTest(row=row), self.assertRaises(ValueError):
                self.prepare(row)
        self.tok.decode.return_value = "Tool observation: unrelated " + self.target
        with self.assertRaises(ValueError):
            self.prepare(self.row)
        self.tok.decode.return_value = self.target
        for offset in (0, 20, 21):
            self.fit.ChatDataset.return_value.process.return_value = (range(20), offset)
            with self.subTest(offset=offset), self.assertRaises(ValueError):
                self.prepare(self.row)
