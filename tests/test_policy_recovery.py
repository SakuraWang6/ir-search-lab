"""CPU-only regression checks for exploratory controller replay."""
import unittest
from unittest.mock import patch

from experiments import policy_recovery as replay


class RecoveryTest(unittest.TestCase):
    def setUp(self):
        self.anchor = list("abcdefghij")

    def test_no_expansion_or_zero_budget_keeps_order(self):
        self.assertEqual(replay.rerank(self.anchor, [], 4), self.anchor)
        self.assertEqual(replay.rerank(self.anchor, [["x"]], 0), self.anchor)

    def test_duplicates_use_anchor_backfill(self):
        result = replay.rerank(self.anchor, [list("aaxyzw")], 4)
        self.assertEqual(result, list("abcdefxyzg"))

    def test_round_robin_with_uneven_expansions(self):
        result = replay.rerank(self.anchor, [["x"], ["z", "y", "w"]], 4)
        self.assertEqual(result, list("abcdefxzyw"))

    def test_invalid_inputs_fail(self):
        with self.assertRaises(ValueError):
            replay.rerank(["x"] * 10, [], 4)
        with self.assertRaises(ValueError):
            replay.rerank(self.anchor, [], 6)

    def test_label_scoring_is_separate_and_paired(self):
        labels = {q: {"gold_doc_ids": [d], "evidence_doc_ids": [d, "a"]}
                  for q, d in (("q1", "j"), ("q2", "x"))}
        anchors = dict.fromkeys(labels, self.anchor)
        new = dict.fromkeys(labels, replay.rerank(self.anchor, [["x"]], 1))
        result = replay.compare(anchors, new, labels)
        self.assertEqual(result["lost_from_rank"], {"q1": 10})
        self.assertEqual(result["gained_at_rank"], {"q2": 10})
        self.assertEqual(result["evidence_recall_at_10"], 0.75)

    def test_train_only_and_smaller_quota_on_tie(self):
        anchors = {"q": self.anchor}
        labels = {"q": {"gold_doc_ids": ["y"], "evidence_doc_ids": ["y"]}}
        with patch.object(replay, "read_run", return_value=({}, anchors, {"q": ["xy"]}, {})) as runs, \
                patch.object(replay, "labels_for", return_value=labels) as truth:
            self.assertEqual(replay.calibrate()[0], 2)
        runs.assert_called_once_with("train", "teacher")
        truth.assert_called_once_with("train", anchors)


if __name__ == "__main__":
    unittest.main()
