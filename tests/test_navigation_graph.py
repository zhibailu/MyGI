"""Different entries into one floor must retain their onward walking costs."""
from time import perf_counter
from unittest import TestCase

import numpy as np

from mygi.navigation.graph import connection_route
from mygi.navigation.ground import GroundRoute
from mygi.navigation.route import Connection
from mygi.movement.types import ActionSegment


class NavigationGraphChecks(TestCase):
    def test_disconnected_directed_graph_needs_no_ground_queries(self):
        action=ActionSegment('climb',((0,0,1),(0,4,1)),(),4.)
        def unexpected(*args):
            self.fail('Disconnected action graph must be rejected before native walking')
        for source,target in ((0,2),(1,0)):
            self.assertIsNone(connection_route([Connection(0,1,action)],
                (0,0,0),(0,4,2),source,target,unexpected,perf_counter()+2))

    def test_dead_end_branch_is_pruned_before_native_walking(self):
        dead=ActionSegment('climb',((0,0,.1),(0,1,.1)),(),1.)
        onward=ActionSegment('climb',((10,0,0),(10,4,0)),(),4.)
        def walking(a,b):
            self.assertNotEqual(tuple(b),dead.points[0])
            return GroundRoute('complete',(tuple(a),tuple(b)),0.,
                float(np.linalg.norm(np.asarray(a)-b)),corners=(tuple(a),tuple(b)))
        route=connection_route([Connection(0,1,dead),Connection(0,2,onward)],
            (0,0,0),(11,4,0),0,2,walking,perf_counter()+2)
        self.assertEqual([a for a in route if a.mode=='climb'],[onward])

    def test_cheaper_arrival_must_not_hide_a_better_entry_into_the_same_floor(self):
        # Synthetic graph costs only; these fixtures do not authorize climbing.
        early=ActionSegment('climb',((0,0,1),(0,4,1)),(),4.)
        better=ActionSegment('climb',((1,0,0),(10,4,0)),(),10.)
        onward=ActionSegment('climb',((10,4,1),(10,8,1)),(),4.)
        links=[Connection(0,1,early),Connection(0,1,better),Connection(1,2,onward)]
        checked=[]
        def walking(a,b):
            a,b=tuple(a),tuple(b);checked.append((a,b))
            length=100. if a==early.points[-1] and b==onward.points[0] else float(
                np.linalg.norm(np.asarray(a)-b))
            return GroundRoute('complete',(a,b),0.,length,corners=(a,b))
        itinerary=connection_route(links,(0,0,0),(11,8,1),0,2,walking,perf_counter()+2)
        self.assertIsNotNone(itinerary)
        self.assertEqual([a for a in itinerary if a.mode=='climb'],[better,onward])
        # Under the metre-only objective the losing arrival may be pruned
        # before asking for its exact (long) approach.
        self.assertIn((better.points[-1],onward.points[0]),checked)

    def test_a_failed_ground_approach_cannot_become_an_action_connection(self):
        action=ActionSegment('climb',((0,0,1),(0,4,1)),(),4.)
        def blocked(a,b):return GroundRoute('no_complete_walk_path',(),0.)
        route=connection_route([Connection(0,1,action)],(0,0,0),(0,4,2),0,1,
                               blocked,perf_counter()+2)
        self.assertIsNone(route)

    def test_complete_route_bound_discards_obvious_detour_before_native_query(self):
        action=ActionSegment('climb',((100,0,0),(100,4,0)),(),4.)
        def walking(a,b):
            self.assertNotEqual(tuple(b),action.points[0])
            return GroundRoute('complete',(tuple(a),tuple(b)),0.,10.,corners=(tuple(a),tuple(b)))
        route=connection_route([Connection(0,0,action)],(0,0,0),(10,0,0),0,0,
                               walking,perf_counter()+2)
        self.assertEqual(len(route),1)
        self.assertEqual(route[0].mode,'walk')

    def test_expensive_approaches_are_ranked_before_exact_queries(self):
        short=ActionSegment('climb',((1,0,0),(1,4,0)),(),4.)
        far=[ActionSegment('climb',((100+i,0,0),(100+i,4,0)),(),4.) for i in range(100)]
        checked=[]
        def walking(a,b):
            checked.append(tuple(b))
            return GroundRoute('complete',(tuple(a),tuple(b)),0.,float(np.linalg.norm(np.asarray(a)-b)))
        result=connection_route([Connection(0,1,a) for a in [*far,short]],
            (0,0,0),(2,4,0),0,1,walking,perf_counter()+2)
        self.assertEqual([a for a in result if a.mode=='climb'],[short])
        self.assertFalse(any(a.points[0] in checked for a in far))
