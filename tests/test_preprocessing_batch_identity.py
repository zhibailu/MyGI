"""Operational submission tuning must not discard numerical preparation proofs."""
from copy import deepcopy
from unittest import TestCase

from mygi.preprocessing.batch import same_preparation


class PreparationIdentityChecks(TestCase):
    def test_submission_only_change_preserves_the_request(self):
        prior=dict(line='build',actions=['walk','swim'],selected=['13_-7'],
                   worker_rules={'worker':'sealed'},rules={
                       'src/mygi/world/geometry_backend/execution.py':'old',
                       'src/mygi/world/geometry_backend/kernels.py':'exact',
                       'src/mygi/world/water.py':'water'})
        current=deepcopy(prior)
        current['rules']['src/mygi/world/geometry_backend/execution.py']='new'
        self.assertTrue(same_preparation(prior,current))
        del current['rules']['src/mygi/world/geometry_backend/execution.py']
        self.assertTrue(same_preparation(prior,current))
        self.assertTrue(same_preparation(current,prior))
        current['rules']['src/mygi/preprocessing/batch_storage.py']='controller-only'
        self.assertTrue(same_preparation(prior,current))
        self.assertEqual(prior['rules']['src/mygi/world/geometry_backend/execution.py'],'old')
        for key in ('src/mygi/world/geometry_backend/kernels.py','src/mygi/world/water.py'):
            changed=deepcopy(current);changed['rules'][key]='changed'
            self.assertFalse(same_preparation(prior,changed))
        for key,value in (('actions',['walk']),('selected',['8_-4']),
                          ('worker_rules',{'worker':'changed'}),('line','update')):
            changed=deepcopy(current);changed[key]=value
            self.assertFalse(same_preparation(prior,changed))
