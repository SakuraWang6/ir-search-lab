"""Synthetic checks for bridge extraction and non-repeating expansion."""
import unittest
from unittest.mock import Mock

import numpy as np

from experiments.hop_search import HopSearch, order, relative, terms


class HopTests(unittest.TestCase):
    def test_terms_prefer_names_skip_query_and_numbers(self):
        extracted = terms('---\ntitle: Example Author 1995\n---',
                          'Mary met Emmett in Boston. Boston hosts races.', {'example','mary'})
        self.assertEqual(set(extracted),{'author','emmett','boston'})
        self.assertGreater(extracted['boston'],extracted['emmett'])

    def test_stable_and_zero(self):
        self.assertEqual(order(np.array([0.,2.,2.,1.]),3).tolist(),[1,2,3])
        self.assertEqual(relative(np.zeros(5)).tolist(),[0]*5)

    def test_source_cannot_vote_for_itself(self):
        engine = HopSearch.__new__(HopSearch)
        engine.docs = ['source','other']
        engine.index = {'source':0,'other':1}
        engine.sparse = Mock()
        engine.sparse.spans = np.array([[0,0,30],[1,0,30],[1,25,60]])
        engine.sparse.norm = np.ones(3)
        engine.sparse.db.execute.return_value.fetchone.return_value = (
            np.array([[0,100],[1,2]],dtype='<u4').tobytes(),)
        engine.extract = Mock(return_value={'name':2.})
        p,d,_ = engine.expand(['source'],np.ones(3),set())
        self.assertEqual(p[0],0.)
        self.assertEqual(d[0],0.)
        self.assertGreater(d[1],0.)

    def test_new_sources_and_bridge_terms_only(self):
        engine = HopSearch.__new__(HopSearch)
        engine.docs = list('abcdef')
        engine.index = {d:i for i,d in enumerate(engine.docs)}
        engine.sparse = Mock()
        engine.sparse.scores.return_value = np.ones(6,dtype='f')
        engine.sparse.first = np.arange(6)
        calls = []
        def next_round(seed,scores,excluded):
            calls.append((seed,excluded.copy()))
            values = np.array([0,0,1,0,0,0] if len(calls)==1 else [0,0,0,1,0,0],dtype='f')
            return values,values,{seed[0]:['rare']}
        engine.expand = next_round
        ranked = engine.search('question',['a','a','b'])
        self.assertEqual(calls,[(['a','b'],{'question'}),(['c'],{'question','rare'})])
        self.assertEqual(len(set(ranked)),len(ranked))
        self.assertEqual(len(engine.history),2)
        with self.assertRaises(ValueError):
            engine.search('question',['unknown'])


if __name__ == '__main__':
    unittest.main()
