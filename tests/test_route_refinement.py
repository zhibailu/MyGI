"""Automatic shortcutting preserves supports, cost policy and shared work limits."""
from unittest import TestCase
from unittest.mock import Mock, patch

from mygi.movement.types import ActionSegment
from mygi.navigation.combined import plan_combined
from mygi.navigation.limits import SearchLimits
from mygi.navigation.route import NavigationRoute


def result(mode, points, length, checked=1):
    action=ActionSegment(mode,tuple(points),tuple(points),length)
    return NavigationRoute('complete',(action,),'complete',0.,
                           dict(candidates_checked=checked,expanded_states=1))


class RouteRefinementChecks(TestCase):
    def test_shortcut_uses_computed_leg_endpoints_and_the_same_map(self):
        start,goal=(0.,0.,0.),(4.,0.,0.)
        initial=result('walk',(start,(0.,0.,10.),goal),25.)
        shortcut=result('climb',(start,(2.,1.,0.),goal),5.)
        atlas=Mock()
        with patch('mygi.navigation.combined._search_combined',side_effect=[initial,shortcut]) as search:
            route=plan_combined(Mock(),start,goal,navigation_map=atlas,limits=SearchLimits(max_candidates=10))
        self.assertEqual(route.segments,shortcut.segments)
        self.assertEqual(search.call_args_list[1].args[1:3],(start,goal))
        self.assertTrue(all(call.kwargs['navigation_map'] is atlas for call in search.call_args_list))
        self.assertEqual(search.call_args_list[1].kwargs['limits'].max_candidates,9)
        self.assertEqual(route.search['candidates_checked'],2)

    def test_shorter_geometry_does_not_override_the_climb_penalty(self):
        start,goal=(0.,0.,0.),(4.,0.,0.)
        initial=result('walk',(start,(0.,0.,5.),goal),12.)
        shortcut=result('climb',(start,(2.,1.,0.),goal),5.)
        with patch('mygi.navigation.combined._search_combined',side_effect=[initial,shortcut]):
            route=plan_combined(Mock(),start,goal,navigation_map=Mock())
        self.assertEqual(route.segments,initial.segments)
        self.assertFalse(route.search['refinements'][0]['accepted'])

    def test_a_replacement_cannot_silently_change_the_support_endpoint(self):
        start,goal=(0.,0.,0.),(4.,0.,0.)
        initial=result('walk',(start,(0.,0.,10.),goal),25.)
        wrong_layer=result('walk',(start,(4.,2.,0.)),5.)
        with patch('mygi.navigation.combined._search_combined',side_effect=[initial,wrong_layer]):
            route=plan_combined(Mock(),start,goal,navigation_map=Mock())
        self.assertEqual(route.segments,initial.segments)

    def test_exhausted_candidate_budget_is_not_reset_for_refinement(self):
        start,goal=(0.,0.,0.),(4.,0.,0.)
        initial=result('walk',(start,(0.,0.,10.),goal),25.)
        with patch('mygi.navigation.combined._search_combined',return_value=initial) as search:
            route=plan_combined(Mock(),start,goal,navigation_map=Mock(),limits=SearchLimits(max_candidates=1))
        self.assertEqual(search.call_count,1)
        self.assertEqual(route.segments,initial.segments)
