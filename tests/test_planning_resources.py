"""Fixed geometric envelopes and route preference are independent contracts."""
from dataclasses import replace
from unittest import TestCase

from mygi.movement.flight import GlideDynamics
from mygi.movement.planning import PlanningResources
from mygi.config import load_settings
from mygi.movement.types import ActionPhase, ActionSegment
from mygi.navigation.cost import action_cost
from mygi.navigation.route import NavigationRoute, route_document


class PlanningResourcesChecks(TestCase):
    def setUp(self):
        # Synthetic units verify algebra; these are not client parameters.
        self.model = PlanningResources(200., 3., ('synthetic fixture',),
            GlideDynamics(4., 2., 3., ('synthetic fixture',)))

    def test_one_reserve_policy_bounds_all_consuming_primitives(self):
        self.assertEqual(self.model.usable_stamina, 150.)
        self.assertEqual(self.model.climb_path_limit, 50.)
        self.assertEqual(self.model.glide_range_limit, 200.)
        self.assertEqual(replace(self.model, usable_fraction=.5).climb_path_limit, 100/3)
        self.assertEqual(replace(self.model, usable_fraction=.5).glide_range_limit, 400/3)

    def test_surface_length_including_traverse_is_limited_without_height_shortcut(self):
        climb = ActionSegment('climb', ((0, 0, 0), (40, 0, 0), (40, 20, 0)), (), 60.)
        self.assertFalse(self.model.accepts(climb))
        self.assertTrue(self.model.accepts(replace(climb, length=50.)))

    def test_climb_preference_does_not_change_distance_or_stamina(self):
        climb = ActionSegment('climb', ((0, 0, 0), (0, 30, 0)), (), 30.)
        self.assertEqual(action_cost(climb), 75.)
        self.assertTrue(self.model.accepts(climb))
        document = route_document(NavigationRoute('conditional', (climb,), 'disconnected', 1., {}))
        self.assertEqual((document['length'], document['cost']), (30., 75.))
        jump = replace(climb, phases=(ActionPhase('jump', climb.points), ActionPhase('land', climb.points)))
        self.assertEqual(action_cost(jump), 30.)

    def test_air_phase_boundaries_cannot_refill_stamina(self):
        points = ((0, 100, 0), (200, 0, 0), (200, -10, 0))
        air = ActionSegment('glide', points, points, 234., requirements={'duration': 50.},
            phases=(ActionPhase('glide', points[:2]), ActionPhase('attack_descent', points[1:])))
        self.assertTrue(self.model.accepts(air))
        self.assertFalse(self.model.accepts(replace(air, requirements={'duration': 50.01})))
        self.assertFalse(self.model.accepts(replace(air, requirements={})))

    def test_bad_model_inputs_are_rejected(self):
        for kw in ({'full_stamina': float('inf')}, {'evidence': ()},
                   {'usable_fraction': 1.01}, {'climb_stamina_per_metre': 0}):
            with self.assertRaises(ValueError): replace(self.model, **kw)

    def test_sourced_axis_cost_does_not_treat_every_wall_as_slowest_worst_slope(self):
        model=PlanningResources.load(load_settings().project)
        def wall(length,keys):
            points=((0.,0.,0.),(0.,length,0.)) if keys==('W',) else ((0.,0.,0.),(0.,0.,length))
            return ActionSegment('climb',points,points,length,phases=(
                ActionPhase('ascend',points,keys,((1.,0.,0.),)*2),))
        self.assertTrue(model.accepts(wall(60.,('W',))))
        self.assertFalse(model.accepts(wall(70.,('W',))))
        self.assertTrue(model.accepts(wall(40.,('D',))))
        self.assertFalse(model.accepts(wall(50.,('D',))))
        self.assertGreater(model.climb_path_limit,70.)

    def test_lateral_phases_share_the_ascent_budget(self):
        model=PlanningResources.load(load_settings().project)
        a=((0.,0.,0.),(0.,40.,0.));b=((0.,40.,0.),(0.,40.,20.))
        action=ActionSegment('climb',(*a,*b[1:]),(),60.,phases=(
            ActionPhase('ascend',a,('W',),((1.,0.,0.),)*2),
            ActionPhase('ascend',b,('D',),((1.,0.,0.),)*2)))
        self.assertFalse(model.accepts(action))

    def test_old_lake_shortcut_is_outside_sourced_glide_envelope(self):
        from mygi.navigation.transitions import TransitionGeometry
        model=PlanningResources.load(load_settings().project)
        geometry=TransitionGeometry(None,dict(radius=.45,height=1.8),resources=model)
        # Historical production endpoints required ratio 15.7; sourced steady
        # ordinary flight is about 3.16. More stamina cannot supply missing Y.
        self.assertIsNone(geometry.kind([1790.3455,235.88705,-908.38184],
            [1819.5033,233.7477,-927.5087],('glide',)))
