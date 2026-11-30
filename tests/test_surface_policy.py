"""Preferences change selection on a fixed network, never physical quantities."""
from unittest import TestCase
import numpy as np
from mygi.navigation.surface.runtime import RuntimeGraph
from mygi.navigation.surface.policy import CostPolicy
from mygi.navigation.surface.costs import cost_view,path_costs
from mygi.navigation.surface.query import route_nodes


def graph():
    g=RuntimeGraph.__new__(RuntimeGraph)
    g.points=np.array([[0,0,0],[5,1,0],[10,0,0]],float)
    g.modes=np.array([0,1,0]);g.edges=np.array([[0,1],[0,2],[1,2],[0,2]])
    g.kinds=np.array([1,0,3,5]);g.seconds=np.array([1.,4.,1.,3.])
    g.stamina=np.array([1.,0.,0.,2.]);g.unknown=np.zeros(4,int)
    g.phase_offsets=np.arange(5);g.phase_point_offsets=(np.arange(5)*2).astype(np.uint32)
    g.phase_points=np.arange(8);g.coordinates=g.points[g.edges].reshape(-1,3)
    g.phase_modes=g.kinds.copy();g.phase_seconds=np.full(4,np.nan);g.phase_missing=np.zeros(4,int)
    g.out_order=np.array([0,1,3,2]);g.out_offsets=np.array([0,3,4,4]);g.geometry_ready=True
    g.meta=dict(identity='test-network',run_mps=4.,usable_stamina=10.)
    g.matrix,g.edge_lookup=g.search_matrix()
    return g


class PolicyChecks(TestCase):
    def test_global_factors_change_route_but_not_time_or_network(self):
        g=graph();before={k:v.copy() for k,v in vars(g).items() if isinstance(v,np.ndarray)}
        self.assertEqual(route_nodes(g,0,2)['nodes'],[0,1,2])
        view=cost_view(g,CostPolicy.from_document(dict(movements={'climb':dict(factor=10)})))
        result=route_nodes(g,0,2,view=view)
        self.assertEqual(result['edge_ids'],[3]);self.assertEqual(result['known_seconds'],3.)
        self.assertEqual(result['selection_cost_metres'],12.)
        for k,v in before.items():np.testing.assert_array_equal(v,getattr(g,k))
        self.assertEqual(route_nodes(g,0,2)['nodes'],[0,1,2])

    def test_zero_cost_and_disabled_are_different_and_parallel_winners_change(self):
        g=graph()
        view=cost_view(g,CostPolicy.from_document(dict(movements={'walk':dict(factor=0)})))
        r=route_nodes(g,0,2,view=view);self.assertEqual(r['edge_ids'],[1])
        self.assertEqual(r['known_seconds'],4.);self.assertEqual(r['selection_cost_metres'],0.)
        disabled=cost_view(g,CostPolicy.from_document(dict(movements={'walk':dict(factor=0,enabled=False),'climb':dict(enabled=False)})))
        self.assertEqual(route_nodes(g,0,2,view=disabled)['edge_ids'],[3])

    def test_resource_search_consumes_the_same_policy_and_keeps_physical_stamina(self):
        g=graph();g.meta['usable_stamina']=.5
        view=cost_view(g,CostPolicy.from_document(dict(movements={'glide':dict(factor=0),'climb':dict(factor=0)})))
        result=route_nodes(g,0,2,view=view)
        self.assertEqual(result['edge_ids'],[1]);self.assertEqual(result['peak_stamina'],0.)
        self.assertEqual(result['selection_cost_metres'],16.)

    def test_crossing_local_bounds_uses_interior_and_ordered_override(self):
        policy=CostPolicy.from_document(dict(movements={'walk':dict(factor=2)},regions=[
            dict(minimum=[2,-1,-1],maximum=[8,1,1],movements={'walk':dict(factor=0,enabled=False)}),
            dict(minimum=[4,-1,-1],maximum=[6,1,1],movements={'walk':dict(factor=3)})]))
        cost,enabled=path_costs(np.array([[[0,0,0],[10,0,0]],[[0,2,0],[10,2,0]],[[5,0,0],[5,0,0]]]),[0,0,0],[10,10,7],policy)
        np.testing.assert_allclose(cost,[14,20,21]);np.testing.assert_array_equal(enabled,[False,True,True])

    def test_compound_capability_override_and_snapshot_ownership(self):
        g=graph();g.kinds[3]=7
        view=cost_view(g,CostPolicy.from_document(dict(connections={'glide_attack':dict(factor=0)})))
        self.assertEqual(route_nodes(g,0,2,view=view)['edge_ids'],[3])
        g.meta['identity']='other'
        with self.assertRaisesRegex(ValueError,'another graph'):route_nodes(g,0,2,view=view)

    def test_invalid_policy_is_rejected(self):
        for d in [dict(movements={'walk':dict(factor=-1)}),dict(movements={'walk':dict(factor=float('nan'))}),
                  dict(movements={'swim_dash':{}}),dict(movements={'typo':{}}),dict(unknown=True),
                  dict(regions=[dict(minimum=[0,0,0],maximum=[0,1,1],movements={})])]:
            with self.assertRaises(ValueError):CostPolicy.from_document(d)
