"""CPU checks of the one-shot supervision and action parser."""
import unittest

from training.one_search import choose, proposals
from experiments.one_search import search_query


class OneSearchTest(unittest.TestCase):
    def setUp(self):
        self.anchor = list("abcdefghij")

    def test_neutral_cases_stop(self):
        label = {"gold_doc_ids": ["y"], "evidence_doc_ids": ["z"]}
        candidates = [("teacher", "irrelevant", ["x"])]
        self.assertEqual(choose(candidates, self.anchor, label)["target"], "STOP")

    def test_no_gold_regression_even_if_more_evidence(self):
        label = {"gold_doc_ids": ["j"], "evidence_doc_ids": ["x","y"]}
        candidates = [("teacher", "tempting", ["x","y"])]
        self.assertEqual(choose(candidates, self.anchor, label)["target"], "STOP")

    def test_gold_outweighs_evidence(self):
        label = {"gold_doc_ids": ["z"], "evidence_doc_ids": ["x","y"]}
        candidates = [("teacher", "two", ["x","y"]), ("window", "one", ["z"])]
        out = choose(candidates, self.anchor, label)
        self.assertEqual((out["target"], out["tier"]), ("one", "new_gold"))
        self.assertEqual(choose(candidates[:1], self.anchor, label)["tier"], "more_evidence")

    def test_fifth_expansion_rank_cannot_earn_positive(self):
        label = {"gold_doc_ids": ["z"], "evidence_doc_ids": ["z"]}
        candidates = [("window", "failed", list("uvwxy") + ["z"])]
        self.assertEqual(choose(candidates, self.anchor, label)["target"], "STOP")

    def test_finish_not_a_query(self):
        candidates = list(proposals("Why were cats pets?", {"action":"finish", "value":"hidden"}))
        self.assertTrue(candidates)
        self.assertNotIn("hidden", repr(candidates))

    def test_strict_one_action(self):
        self.assertEqual(search_query('"STOP."'), "")
        self.assertEqual(search_query("river bank"), "river bank")
        self.assertIsNone(search_query("river\nbank"))
        self.assertIsNone(search_query("z"*181))


if __name__ == "__main__":
    unittest.main()
