"""Scheduling never hides a candidate or makes batch peek/pop disagree."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from mygi.navigation.work import SearchWork
from mygi.navigation.candidates import CandidateIndex
from mygi.navigation.transitions import TransitionGeometry


class SearchWorkChecks(TestCase):
    def test_a_busy_known_graph_cannot_starve_new_motion_discovery(self):
        work=SearchWork()
        for i in range(100):
            work.push(i,'cached',i,False,estimate=0.,preferred=True,lane='ground')
        work.push(200.,'wall','climb',False,lane='wall')
        work.push(300.,'heading','flight',False,lane='air')
        self.assertEqual([work.pop()[3] for _ in range(3)],[0,'climb','flight'])
        self.assertEqual(work.minimum,1.)
        work.prioritize_bounds()
        self.assertEqual(work.pop()[3],1)

    def test_every_item_remains_searchable_in_estimate_order(self):
        work=SearchWork()
        for bound in (30.,10.,20.):work.push(bound,'candidate',bound,False)
        self.assertEqual(work.minimum,10.)
        self.assertEqual([work.pop()[3] for _ in range(3)],[10.,20.,30.])
        self.assertFalse(work)

    def test_refinement_does_not_starve_a_short_concrete_continuation(self):
        work=SearchWork()
        work.push(100.,'wall','far-entrance',False,estimate=100.,refinement=0)
        work.push(8.,'wall_resume','short-continuation',False,estimate=9.,refinement=2)
        self.assertEqual(work.pop()[3],'short-continuation')

    def test_first_itinerary_interleaves_lower_bounds_with_concrete_discovery(self):
        work=SearchWork()
        work.push(20.,'wall','near-goal',False,estimate=1.)
        work.push(10.,'wall','shorter',False,estimate=8.,refinement=1)
        work.push(5.,'wall_resume','lateral',False,estimate=2.,refinement=2)
        self.assertEqual(work.peek()[3],'near-goal')
        self.assertEqual(work.minimum,5.)
        work.prioritize_bounds()
        self.assertEqual([work.pop()[3] for _ in range(3)],['lateral','near-goal','shorter'])
        self.assertFalse(work)

    def test_peek_and_pop_agree_after_a_better_item_arrives(self):
        work=SearchWork()
        work.push(12.,'candidate','old',False)
        self.assertEqual(work.peek()[3],'old')
        work.push(2.,'candidate','new',False)
        self.assertEqual(work.pop()[3],'new')
        peeked=work.peek()
        self.assertEqual(work.pop(),peeked)

    def test_spatial_batches_cover_all_eligible_pairs_in_global_order(self):
        rng=np.random.default_rng(42)
        points=rng.uniform(-10,10,(40,3))
        points[:20,1]=8.;points[20:,1]=0.
        labels=np.r_[np.zeros(20,int),np.ones(20,int)]
        from mygi.movement.flight import GlideDynamics
        geometry=TransitionGeometry(None,dict(radius=.45,height=1.8),
            glide_dynamics=GlideDynamics(4.,1.,2.,('synthetic classifier fixture',)))
        index=CandidateIndex(points,labels,geometry,('drop','glide'),departure_count=35)
        for backward in (False,True):
            pose=points[25 if backward else 0];endpoint=points[0 if backward else 25]
            rows=np.vstack([batch.rows for batch in index.ranked_batches(0,1,pose,endpoint,backward,size=3)])
            actual={(int(a),int(b)) for a,b in rows[:,:2]}
            expected={(a,b) for a in range(20) for b in range(20,40)
                      if geometry.kind(points[a],points[b],('drop','glide'))}
            self.assertEqual(actual,expected)
            self.assertEqual(len(rows),len(expected))
            a,b=points[rows[:,0].astype(int)],points[rows[:,1].astype(int)]
            near,far=(b,a) if backward else (a,b)
            ranks=np.linalg.norm(near-pose,axis=1)+np.linalg.norm(a-b,axis=1)+np.linalg.norm(far-endpoint,axis=1)
            self.assertTrue(np.all(np.diff(ranks)>=-1e-10))

    def test_concrete_progress_changes_order_without_changing_pruning_bound(self):
        work=SearchWork()
        work.push(10.,'wall_resume','blocked',False,estimate=30.)
        work.push(12.,'wall','fresh',False,estimate=12.)
        self.assertEqual(work.minimum,10.)
        self.assertEqual(work.pop()[3],'fresh')
        self.assertEqual(work.minimum,10.)
        self.assertEqual(work.pop()[3],'blocked')

    def test_first_solution_discovery_does_not_drain_loose_producer_bounds(self):
        work=SearchWork()
        work.push(0.,'pair','producer',False,estimate=100.)
        work.push(50.,'wall_trace','concrete',False,estimate=5.)
        work.push(60.,'state','landing',False,estimate=2.)
        self.assertEqual(work.minimum,0.)
        self.assertEqual(work.pop()[3],'landing')
        self.assertEqual(work.pop()[3],'concrete')
        work.prioritize_bounds()
        self.assertEqual(work.pop()[3],'producer')

    def test_direction_preference_changes_discovery_order_without_pruning(self):
        work=SearchWork()
        work.push(2.,'candidate','alternative',False,estimate=2.)
        work.push(100.,'wall','upward',False,estimate=20.,preferred=True)
        self.assertEqual(work.minimum,2.)
        self.assertEqual(work.pop()[3],'upward')
        work.prioritize_bounds()
        self.assertEqual(work.pop()[3],'alternative')
