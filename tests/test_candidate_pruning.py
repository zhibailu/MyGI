"""Prune before exact geometry without discarding later source positions."""
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from mygi.navigation.candidates import CandidateIndex
from mygi.navigation.limits import SearchLimits
from mygi.navigation.transitions import TransitionGeometry
from mygi.movement.flight import GlideDynamics


def stats():
    return dict(resource_pruned=0)


class CandidatePruningChecks(TestCase):
    def geometry(self):
        scene = Mock()
        return TransitionGeometry(scene, dict(radius=.45,height=1.8),
            limits=SearchLimits(), glide_dynamics=GlideDynamics(4.,1.,2.,('synthetic fixture',))), scene

    def test_late_best_approach_survives_and_exact_scene_is_never_queried(self):
        geometry, scene = self.geometry()
        # Later array entries include the best approach, formerly lost to a
        # prefix cap. Hundreds of plausible but worse pairs get no exact query.
        sources = np.array([(x,10.,0.) for x in np.linspace(0.,20.,80)])
        destinations = np.array([(x,5.,5.) for x in np.linspace(1.,21.,80)])
        points = np.vstack((sources,destinations))
        labels = np.array([0]*80+[1]*80)
        index = CandidateIndex(points, labels, geometry, ('walk','glide'))
        counters = stats()
        batches = list(index.ranked_batches(0,1,points[0],points[-1]))
        self.assertLess(len(batches[0]),len(sources)*len(destinations))
        chosen = [row for batch in batches for row in batch]
        costs = index.region_costs(counters, float('inf'))
        self.assertGreater(len(chosen),6000)
        self.assertTrue(any(row.source == 0 for row in chosen))
        self.assertTrue(any(row.source == 79 for row in chosen))
        self.assertEqual(len({(row.source,row.target,row.mode) for row in chosen}),len(chosen))
        self.assertTrue(np.isfinite(costs[0,1]))
        self.assertEqual(scene.mock_calls, [])
        ranks=[np.linalg.norm(points[row.source]-points[0])+row.edge_cost+
               np.linalg.norm(points[row.target]-points[-1]) for row in chosen]
        self.assertTrue(np.all(np.diff(ranks)>=-1e-9))

    def test_impossible_air_height_removed_before_collision(self):
        geometry, scene = self.geometry()
        points = np.array([(0.,0.,0.),(1.,-4.,5.),(1.,50.,5.)])
        index = CandidateIndex(points,np.array([0,1,2]),geometry,('walk','glide'))
        counters = stats()
        index.region_costs(counters,float('inf'))
        chosen = [row for batch in index.ranked_batches(0,1,points[0],points[-1]) for row in batch]
        self.assertEqual([row.target for row in chosen],[1])
        self.assertFalse(list(index.ranked_batches(0,2,points[0],points[-1])))
        self.assertEqual(scene.mock_calls, [])

    def test_vector_classification_preserves_scalar_modes(self):
        geometry, _ = self.geometry()
        origin = np.zeros(3)
        points = np.array([(1.,3.,0.),(1.,-3.,0.),(10.,-5.,0.),(0.,0.,0.)])
        modes = ('walk','drop','glide')
        self.assertEqual(list(geometry.kinds(origin,points,modes)),['','drop','glide',''])
        self.assertEqual([geometry.kind(origin,p,modes) or '' for p in points],
                         list(geometry.kinds(origin,points,modes)))
