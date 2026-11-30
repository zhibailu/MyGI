"""Real invariants of the offline reduction, beyond a smaller file count."""
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from mygi.preprocessing.skeleton import contract


def fixture():
    # Two walk-connected neighborhoods, a feasible wall, an isolated wall,
    # and a wall which has ground access but exceeds the continuous budget.
    points=np.array([[0.,0,0],[1,0,0],[10,0,0],[11,0,0],[5,2,0],[5,30,0],[6,4,0]])
    edges=np.array([[0,1],[1,0],[2,3],[3,2],[1,4],[4,2],[0,2],[1,3],[0,3],[1,6],[6,2]])
    return SimpleNamespace(points=points,edges=edges,ground_ids=np.arange(4),modes=np.array([0,0,0,0,1,1,1]),
        kinds=np.array([0,0,0,0,2,3,5,5,5,2,3]),
        seconds=np.array([.2,.2,.2,.2,2,2,1,2,3,1,1]),
        stamina=np.array([0.,0,0,0,3,3,9,2,9,6,6]),unknown=np.zeros(11,int),
        meta=dict(bounds=[[0,0,0],[16,40,8]],usable_stamina=10))


class SurfaceSkeletonChecks(TestCase):
    def test_preserves_surface_routes_and_both_time_stamina_flight_choices(self):
        g=fixture();s=contract(g,8,progress=lambda *a,**k:None)
        self.assertEqual(s.representatives.tolist(),[0,1,2,3,4])
        self.assertEqual(set(s.source_edges),set(range(8)))
        self.assertTrue({5}.issubset(set(g.kinds[s.source_edges])))

    def test_proximity_does_not_merge_disconnected_standing_surfaces(self):
        g=fixture();g.seconds[:4]=0
        # Remove the two walk pairs, so the same voxel cannot stand in for
        # connections which do not exist in the certified graph.
        g.edges=g.edges[4:];g.kinds=g.kinds[4:];g.seconds=g.seconds[4:]
        g.stamina=g.stamina[4:];g.unknown=g.unknown[4:]
        s=contract(g,8,progress=lambda *a,**k:None)
        self.assertEqual(int(np.count_nonzero(g.kinds[s.source_edges]==5)),3)

    def test_one_way_standing_access_cannot_merge_flight_neighborhoods(self):
        g=fixture();g.stamina[7]=9;keep=np.arange(len(g.edges))!=1
        for name in ('edges','kinds','seconds','stamina','unknown'):setattr(g,name,getattr(g,name)[keep])
        s=contract(g,8,progress=lambda *a,**k:None)
        flights=s.source_edges[g.kinds[s.source_edges]==5]
        self.assertEqual(set(g.edges[flights,0]),{0,1})

    def test_unknown_timing_classes_are_not_dominated_by_known_only_candidates(self):
        g=fixture();g.unknown[8]=1
        s=contract(g,8,progress=lambda *a,**k:None)
        self.assertIn(8,s.source_edges)
