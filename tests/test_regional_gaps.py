"""Coarse missing links preserve all entrances and directed reachability."""
from unittest import TestCase
from mygi.navigation.gaps import local_gaps, component_distances
from mygi.navigation.route import Connection
from mygi.movement.types import ActionSegment


def edge(a,b,p,q):
    return Connection(a,b,ActionSegment('walk',(p,q),(),1.))


class RegionalGapChecks(TestCase):
    def test_cross_block_ports_propose_a_local_gap_without_route_seeds(self):
        source=('0_0',1);left=('1_0',2);right=('1_0',3);target=('2_0',4)
        edges=[edge(source,left,(0.,0.,0.),(1.,0.,0.)),
               edge(right,target,(5.,4.,0.),(6.,4.,0.))]
        proposals=list(local_gaps(edges,[(None,(0.,0.,0.),source)],target,(6.,4.,0.),['1_0'],100.))
        self.assertEqual(len(proposals),1)
        _,key,a,b=proposals[0]
        self.assertEqual((key,a,b),('1_0',(1.,0.,0.),(5.,4.,0.)))
        self.assertNotIn(source,component_distances(edges,[target]))

    def test_all_entrances_survive_and_non_improving_bounds_are_excluded(self):
        source=('0_0',0);left=('1_0',1);right=('1_0',2);target=('2_0',0)
        edges=[edge(source,left,(0.,0.,0.),(float(i),0.,0.)) for i in range(40)]
        edges.append(edge(right,target,(50.,4.,0.),(51.,4.,0.)))
        proposals=list(local_gaps(edges,[(None,(0.,0.,0.),source)],target,(51.,4.,0.),['1_0'],100.))
        self.assertEqual(len(proposals),40)
        self.assertEqual([p[0] for p in proposals],sorted(p[0] for p in proposals))
        self.assertFalse(list(local_gaps(edges,[(None,(0.,0.,0.),source)],target,(51.,4.,0.),['1_0'],1.)))
