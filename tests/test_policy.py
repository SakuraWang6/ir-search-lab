"""Mocked teacher/student episodes and batch recovery. No generation or real queries."""
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

if importlib.util.find_spec("numpy") is None:
    raise unittest.SkipTest("Policy depends on NumPy. Run with .venv/bin/python after prepare.py.")
if not (Path(__file__).resolve().parents[1] / ".local/course/ir2026.py").is_file():
    raise unittest.SkipTest("Run prepare.py to stage the course runtime first.")

from src import batch, policy


class TemporaryRun(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run_dir = self.root / "run"
        self.questions = [{"id": str(i), "question": f"Question {i}?"} for i in range(4)]


class PolicyTests(TemporaryRun):
    def setUp(self):
        super().setUp()
        for name in ("traces", "episodes"):
            (self.run_dir / name).mkdir(parents=True)
        self.ids = [str(i) for i in range(1, 11)]
        self.texts = {str(i): f"Source number {i}. " + "文" * 1000 for i in range(1, 17)}
        self.texts["11"] = "星" * 300 + " Amundsen " + "w" * 690
        self.ranker = Mock()
        self.ranker.rank.return_value = self.ids, {d: [(0, 1000)] for d in self.ids}, "initial"
        self.ranker.sparse.best.return_value = [{"doc_id": str(i), "score": 17-i} for i in range(11, 17)]
        self.ranker.sparse.windows.return_value = [(0, 1000, 1)]
        self.prompts = []

    def model(self, replies):
        outputs = iter(replies)

        def ask(messages, limit, trace):
            self.assertEqual(limit, 48)
            self.prompts.append(copy.deepcopy(messages))
            trace.input_tokens += 120
            trace.output_tokens += 8
            return next(outputs)

        return SimpleNamespace(ask=ask)

    def rollout(self, replies):
        trace = batch.Trace(self.run_dir, "0")
        trace.cache.update(self.texts)
        result = policy.rollout("Which name?", self.ranker, self.model(replies), trace, self.run_dir)
        events = batch.read_jsonl(trace.path)
        self.assertEqual(trace.count, len(events))
        self.assertEqual([e["seq"] for e in events], list(range(1, len(events) + 1)))
        tools = [e for e in events if e["event_type"] == "model_tool"]
        self.assertEqual(trace.calls, len(tools))
        self.assertLessEqual(len(tools), policy.MAX_CALLS)
        episode = json.loads((self.run_dir / "episodes/0.json").read_text())
        self.assertEqual(episode["final"], result[0])
        self.assertEqual(episode["answer"], result[2])
        self.assertEqual([s["messages"] for s in episode["steps"]], self.prompts)
        for i, event in enumerate(tools):
            step = episode["steps"][i]
            self.assertEqual(step["observation"], event["output"])
            self.assertEqual(step["returned"], event["doc_ids"])
            shown = self.prompts[i + 1][-1]["content"].splitlines()[0]
            self.assertEqual(json.loads(shown.removeprefix("Tool observation: ")), event["output"])
            self.assertLessEqual(event["output_chars"], batch.LIMITS["max_tool_output_chars"])
        return result, tools

    def test_search_read_finish_observations_and_fusion(self):
        result, events = self.rollout(['{"search":"polar explorer"}', '{"read":11}', '{"finish":"Amundsen"}'])
        docs, quotes, answer = result
        self.assertEqual([e["tool"] for e in events], ["search", "read"])
        self.assertEqual(events[0]["doc_ids"], ["11", "12", "13", "14", "15"])
        self.assertEqual([len(s["snippet"]) for s in events[0]["output"]["hits"]], [250] * 5)
        self.assertNotIn("Amundsen", self.prompts[1][-1]["content"])
        self.assertEqual(events[1]["output"]["text"], self.texts["11"][:900])
        self.assertIn("No more tools", self.prompts[-1][-1]["content"])
        self.assertEqual(answer, "Amundsen")
        self.assertEqual(len(docs), len(set(docs)))
        self.assertEqual(len(docs), 10)
        self.assertEqual(docs, ["1", "11", "12", "2", "13", "3", "14", "4", "15", "5"])
        self.assertEqual(len(quotes), 5)
        self.assertTrue(any(answer in q["text"] and q["doc_id"] == "11" for q in quotes))
        for q in quotes:
            self.assertIn(q["doc_id"], docs)
            self.assertTrue(q["text"] in self.texts[q["doc_id"]])
            self.assertTrue(20 <= len(q["text"]) <= 1200)

    def test_duplicate_is_counted_and_final_cannot_call_tools(self):
        result, events = self.rollout(['{"search":"New Clue"}', '{"search":"new clue"}', '{"read":"1"}'])
        self.assertEqual(len(events), 2)
        self.assertIn("error", events[-1]["output"])
        self.assertEqual(events[-1]["error"], events[-1]["output"]["error"])
        self.assertEqual(events[-1]["doc_ids"], [])
        self.ranker.sparse.best.assert_called_once()
        self.assertEqual(result[2], "")

    def test_two_expansions_share_one_unit_of_rank_weight(self):
        (docs, _, _), events = self.rollout(['{"search":"A"}', '{"search":"B"}', '{"finish":"UNKNOWN"}'])
        self.assertEqual(len(events), 2)
        self.assertEqual(docs, ["1", "11", "12", "2", "13", "3", "14", "4", "15", "5"])

    def test_cannot_guess_a_substring_outside_the_observed_snippet(self):
        (_, quotes, answer), _ = self.rollout(['{"search":"polar"}', '{"finish":"Amundsen"}'])
        self.assertTrue(any("Amundsen" in q["text"] for q in quotes))
        self.assertNotIn("Amundsen", self.prompts[-1][-1]["content"])
        self.assertEqual(answer, "")

    def test_initial_observation_hides_unshown_ids(self):
        result, events = self.rollout(['{"read":"5"}'])
        prompt = self.prompts[0][-1]["content"]
        visible = json.loads(prompt.split("Initial candidates: ")[1])
        self.assertEqual([r["id"] for r in visible], self.ids[:4])
        self.assertTrue(all(len(r["snippet"]) == 150 for r in visible))
        self.assertEqual(events, [])
        self.assertEqual((result[0], result[2]), (self.ids, ""))

    def test_unsupported_finish_preserves_ranking_and_quotes(self):
        (docs, quotes, answer), events = self.rollout(['{"finish":"Fabricated"}'])
        self.assertEqual(docs, self.ids)
        self.assertTrue(quotes)
        self.assertEqual((answer, events), ("", []))

    def test_malformed_and_out_of_range_actions(self):
        for raw in ("bad", "[]", "null", '{"read":true}', '{"read":12}', '{"search":" "}',
                    '{"finish":"ok","read":"1"}', json.dumps({"search": "a" * 181}),
                    json.dumps({"finish": "a" * 141})):
            with self.subTest(raw=raw):
                self.assertIsNone(policy.parse(raw, {"1"}))
        self.assertEqual(policy.parse('{"read":1}', {"1"}), ("read", "1"))
        self.assertIsNone(policy.parse('{"search":"query"}', {"1"}, final=True))

    def test_trace_exact_unicode_and_call_limits(self):
        log = batch.Trace(self.run_dir, "0")
        limit = batch.LIMITS["max_tool_output_chars"]
        def stage(text):
            log.stage("read", {}, text, [], time.monotonic(), kind="model_tool")

        stage("字" * (limit - 2))  # Two JSON quotes are part of the observation.
        with self.assertRaises(ValueError):
            stage("字" * (limit - 1))
        for _ in range(batch.LIMITS["max_tool_calls"] - 1):
            stage("a")
        with self.assertRaises(ValueError):
            stage("b")
        log.stage("internal", {}, "a" * (limit + 5), [], time.monotonic())
        self.assertEqual(log.calls, batch.LIMITS["max_tool_calls"])
        self.assertEqual(len(batch.read_jsonl(log.path)), log.calls + 1)

    def test_teacher_and_students_use_same_tools_with_separate_model_loads(self):
        for variant, kind, adapter in (("teacher", "teacher", None), ("a0", "model", None),
                                       ("a1", "model", "adapter-path")):
            with self.subTest(variant=variant):
                conn = Mock()
                conn.recv.side_effect = [self.questions[0], None]
                with patch.object(batch, "Ranker", return_value=self.ranker) as ranker, \
                        patch.object(batch, "Generator", return_value=self.model(
                            ['{"read":"1"}', '{"finish":"Source number 1"}'])) as generate, \
                        patch.object(batch.Trace, "text", side_effect=self.texts.__getitem__):
                    batch.worker(conn, self.run_dir, variant, adapter)
                ranker.assert_called_once_with("q2")
                generate.assert_called_once_with(kind, adapter)
                status, row = conn.send.call_args.args[0]
                self.assertEqual(status, "result", row)
                self.assertEqual((row["status"], row["answer"]), ("ok", "Source number 1"))
                usage = row["usage"]
                self.assertEqual(usage["tool_calls"], 1)
                self.assertEqual((usage["model_input_tokens"], usage["model_output_tokens"]), (240, 16))


class BatchTests(TemporaryRun):
    def setUp(self):
        super().setUp()
        self.args = SimpleNamespace(split="dev", variant="a0", output=self.run_dir, limit=4,
                                    adapter=None, resume=False)
        for patcher in (patch.object(batch, "load_questions", return_value=self.questions),
                        patch.object(batch, "stop"), patch.object(batch.subprocess, "run")):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.launcher = patch.object(batch, "launch")
        self.launch = self.launcher.start()
        self.addCleanup(self.launcher.stop)
        self.results = self.run_dir / "results.jsonl"

    def run_batch(self):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            batch.run(self.args)

    @staticmethod
    def completed(i):
        return "result", {"id": str(i), "status": "no_answer", "doc_ids": [], "evidence": [],
                          "answer": "", "usage": {}}

    def test_teacher_and_adapter_guards_precede_loading(self):
        for variant, adapter in (("teacher", None), ("a1", None), ("a0", "wrong")):
            self.args.variant, self.args.adapter = variant, adapter
            with self.subTest(variant=variant), self.assertRaises(ValueError):
                self.run_batch()
        batch.load_questions.assert_not_called()
        self.launch.assert_not_called()
        (self.root / "adapters.safetensors").write_bytes(b"tiny")
        digest = hashlib.sha256(b"tiny").hexdigest()
        info = batch.metadata("dev", "a1", self.root)
        self.assertIn(digest, info["model"])
        self.assertEqual(info["method_type"], "agent")

    def test_limit_validation_and_resume_rejects_changed_demo_size(self):
        for limit in (-1, 0):
            self.args.limit = limit
            with self.assertRaises(ValueError):
                self.run_batch()
        batch.load_questions.assert_not_called()
        self.args.limit = 1
        conn = Mock()
        conn.recv.return_value = self.completed(0)
        self.launch.return_value = Mock(), conn
        self.run_batch()
        self.args.limit = 2
        self.args.resume = True
        with self.assertRaises(ValueError):
            self.run_batch()
        self.launch.assert_called_once()

    def test_resume_discards_partial_previous_attempt_before_send(self):
        self.args.limit = 1
        self.launch.side_effect = RuntimeError("startup failed")
        with self.assertRaises(RuntimeError):
            self.run_batch()
        trace, episode = self.run_dir / "traces/0.jsonl", self.run_dir / "episodes/0.json"
        trace.write_text('{"event_type":"model_tool"}\n')
        episode.write_text('{"old":true}')
        self.args.resume = True
        conn = Mock()
        conn.send.side_effect = BrokenPipeError("lost before worker initialized")
        self.launch.side_effect = None
        self.launch.return_value = Mock(), conn
        self.run_batch()
        row = batch.read_jsonl(self.results)[0]
        self.assertEqual((row["status"], row["usage"]["tool_calls"]), ("error", 0))
        self.assertFalse(episode.exists())
        self.assertEqual(trace.read_text(), "")

    def test_timeout_and_broken_worker_keep_partial_traces_and_restart(self):
        timeout, broken, good = Mock(), Mock(), Mock()

        def partial(q):
            log = batch.Trace(self.run_dir, q["id"])
            log.stage("read", {"read": "1"}, {"text": "abc"}, ["1"], time.monotonic(), kind="model_tool")

            with log.path.open("ab") as f:
                f.write(b'{"partial":"\xe5')

        timeout.send.side_effect = partial
        timeout.poll.return_value = False
        broken.recv.side_effect = EOFError("worker lost")
        good.recv.side_effect = [self.completed(2), self.completed(3)]
        self.launch.side_effect = [(Mock(), c) for c in (timeout, broken, good)]
        self.run_batch()
        rows = batch.read_jsonl(self.results)
        self.assertEqual([r["status"] for r in rows], ["timeout", "error", "no_answer", "no_answer"])
        self.assertLessEqual(timeout.poll.call_args.args[0], 600)
        self.assertEqual(rows[0]["usage"]["tool_calls"], 1)
        self.assertEqual(len(batch.read_jsonl(self.run_dir / "traces/0.jsonl")), 1)
        self.assertEqual(rows[1]["usage"]["trace_events"], 0)
        for r in rows[:2]:
            self.assertFalse(r["usage"]["tool_calls_complete"])
            self.assertIsNone(r["usage"]["model_input_tokens"])
            self.assertTrue((self.run_dir / "traces" / (r["id"] + ".jsonl")).exists())

    def test_resume_skips_complete_prefix_and_rejects_reordering_or_new_configuration(self):
        failed = [Mock() for _ in range(3)]
        for conn in failed:
            conn.recv.return_value = ("error", "mock generation failure")
        self.launch.side_effect = [(Mock(), c) for c in failed]
        with self.assertRaises(RuntimeError):
            self.run_batch()
        checkpoint = batch.read_jsonl(self.results)
        self.assertEqual([r["id"] for r in checkpoint], ["0", "1", "2"])
        self.args.resume = True
        remaining = Mock()
        remaining.recv.return_value = self.completed(3)
        self.launch.side_effect = [(Mock(), remaining)]
        self.run_batch()
        remaining.send.assert_called_once_with(self.questions[3])
        completed = batch.read_jsonl(self.results)
        self.assertEqual(completed[:3], checkpoint)
        self.assertEqual([r["id"] for r in completed], ["0", "1", "2", "3"])
        self.run_batch()
        self.assertEqual(batch.read_jsonl(self.results), completed)
        self.args.variant = "q2"
        with self.assertRaises(ValueError):
            self.run_batch()
        self.args.variant = "a0"
        batch.write_jsonl(self.results, completed[::-1])
        with self.assertRaises(ValueError):
            self.run_batch()
