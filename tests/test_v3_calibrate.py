"""Small fixtures for V3 calibration. No course data or checkpoints required."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from experiments import v3_calibrate as cal


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.base = ['A', 'B', 'C']
        self.hop = {'history': [{'hits': ['D', 'B', 'C']}, {'hits': ['B', 'A']}]}
        self.point = {'docs': ['A', 'B', 'C', 'D'], 'logits': [-4, -2, 3, -1]}

    def test_isolated_signals_and_stable_ties(self):
        for j, first in enumerate('ACDB'):
            self.assertEqual(cal.rank(np.eye(4)[j], self.base, self.hop, self.point)[0], first)
        self.assertEqual(cal.rank([0]*4, self.base, self.hop, self.point), self.point['docs'])
        self.assertEqual(cal.rank([0,1,0,0], self.base, {'history':[]},
                                  dict(self.point, logits=[2]*4)), self.point['docs'])

    def test_feature_alignment_and_invalid_inputs(self):
        x = cal.features(self.base, self.hop, self.point)
        shifted = dict(self.point, logits=[v+40 for v in self.point['logits']])
        np.testing.assert_allclose(x, cal.features(self.base, self.hop, shifted))
        for bad in [dict(self.point, logits=[1]),dict(self.point, docs=list('ABAA')),
                    dict(self.point, logits=[0,0,float('nan'),0])]:
            with self.assertRaises(ValueError):
                cal.rank(cal.PRIOR, self.base, self.hop, bad)
        for bad in ([1,2], [0,0,-1,0], [0,float('inf'),0,0]):
            with self.assertRaises(ValueError):
                cal.rank(bad, self.base, self.hop, self.point)

    def test_never_fetch_nonmembers_and_serialize(self):
        class Guard(dict):
            def __getitem__(self, q):
                if q!='a':
                    raise AssertionError('out-of-fold read')
                return super().__getitem__(q)

        label = dict(gold_doc_ids=['C'], evidence_doc_ids=['C','B'])
        params = cal.fit(['a'],Guard(a=self.base,b=None),Guard(a=self.hop,b=None),
                         Guard(a=self.point,b=None),Guard(a=label,b=None))
        self.assertEqual(json.loads(json.dumps(params)), params)
        self.assertTrue(all(w>=0 for w in params))
        self.assertGreater(params[1], 0)
        self.assertEqual(cal.rank(params,self.base,self.hop,self.point)[0],'C')

    def test_no_positive_has_no_training_gradient(self):
        y = {'q':dict(gold_doc_ids=['absent'],evidence_doc_ids=['B'])}
        params = cal.fit(['q'],{'q':self.base},{'q':self.hop},{'q':self.point},y)
        self.assertEqual(params,cal.PRIOR.tolist())

    def test_each_oof_rank_excludes_own_label(self):
        ids = [str(i) for i in range(100)]
        folds = [dict(heldout=ids[n:n+20],fit=ids[:n]+ids[n+20:]) for n in range(0,100,20)]
        features = {i:i for i in ids}
        calls = []
        def check_fit(train, base, hop, point, truth):
            self.assertEqual(set(train),set(truth))
            calls.append(len(train))
            return train
        def check_rank(model, base, hop, point):
            self.assertNotIn(base, model)
            self.assertEqual(len(model),80)
            return [point]
        with patch.object(cal,'fit',side_effect=check_fit),patch.object(cal,'rank',side_effect=check_rank):
            pred, train = cal.crossfit(folds,*[features]*4)
        self.assertEqual(calls,[80]*5+[100])
        self.assertEqual(set(train),set(ids))
        self.assertEqual(pred,{q:[q] for q in ids})
        folds[0]['fit'].append('0')
        with self.assertRaises(ValueError):
            cal.crossfit(folds,*[features]*4)


if __name__=='__main__':
    unittest.main()
