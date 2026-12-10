import unittest

from experiments.fusion_graph import combine, promote, predictions
from experiments.judge_list import parse


class FusionChecks(unittest.TestCase):
    def test_rrf_ties_and_backfill(self):
        self.assertEqual(combine(['a','b'],['b','a'],10),['a','b'])
        self.assertEqual(combine(['a','b'],['c','b'],30),['b','a','c'])

    def test_protected_anchor_and_no_repeats(self):
        anchor = list(range(25))
        self.assertEqual(promote(anchor,[1,2,7],3),anchor)
        ranked = promote(anchor,[1,15,21,10],3)
        self.assertEqual(ranked[:10],list(range(7))+[15,21,7])
        self.assertEqual(sorted(ranked),anchor)
        with self.assertRaises(ValueError):
            promote(anchor,[0],6)

    def test_number_parser_discards_duplicate_and_out_of_range(self):
        self.assertEqual(parse('25, 0, 9, 25, 200, 1, 3, 7, 2',25),[24,8,0,2,6])

    def test_refuse_stale_judgments(self):
        docs = list(range(50))
        left = {'q':{'gold':docs}}
        right = {'q':{k:docs for k in ['balanced','weak','answer','joint','pair']}}
        with self.assertRaises(ValueError):
            predictions(left,right,{'q':{'candidates':docs[1:26],'chosen':[1]}})
        with self.assertRaises(ValueError):
            predictions(left,right,{'q':{'candidates':docs[:25],'chosen':[30]}})
