"""Batching must retain the original first clear bridge and its stable order."""
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from mygi.preprocessing.actions.ground import _representatives


class GroundBatchChecks(TestCase):
    def test_support_clearance_and_round_order_survive_different_batch_budgets(self):
        rng=np.random.default_rng(884)
        points=np.column_stack([np.arange(500),np.zeros(500),np.zeros(500)])
        body=SimpleNamespace(height=1.5,radius=.2,stand_slope=52.5)
        for _ in range(50):
            support=rng.random(500)<.3;clear=rng.random(500)<.4
            groups=np.split(rng.permutation(500),np.sort(rng.choice(np.arange(1,500),20,replace=False)))
            expected=[]
            for i,group in enumerate(groups):
                valid=np.flatnonzero(support[group]&clear[group])
                if len(valid):expected.append((int(valid[0]),i,int(group[valid[0]])))
            expected=[row[2] for row in sorted(expected)]
            for budget in (1,37,65536):
                scene=SimpleNamespace(query_batch_size=lambda default:budget,
                    ground_support_mask=lambda a,b,*args:support[a[:,0].astype(int)].copy(),
                    swept_capsules_clear_mask=lambda a,b,*args:clear[a[:,0].astype(int)])
                actual,_=_representatives(scene,points,points+[0,1,0],groups,body,lambda *a,**k:None)
                self.assertEqual(actual.tolist(),expected)

    def test_long_failed_tail_is_batched_without_losing_any_proposal(self):
        calls=[];points=np.zeros((10000,3))
        def reject(a,b,*args):calls.append(len(a));return np.zeros(len(a),bool)
        scene=SimpleNamespace(query_batch_size=lambda default:1024,ground_support_mask=reject)
        accepted,checked=_representatives(scene,points,points,[np.arange(10000)],
            SimpleNamespace(height=1.5,stand_slope=52.5),lambda *a,**k:None)
        self.assertEqual(checked,10000);self.assertEqual(len(accepted),0)
        self.assertEqual(len(calls),10);self.assertLessEqual(max(calls),1024)
