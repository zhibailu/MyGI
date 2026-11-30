"""Synthetic flight fixtures check mechanics, never calibrate game constants."""
from unittest import TestCase
import numpy as np
import trimesh
from mygi.movement.flight import GlideDynamics
from mygi.navigation.transitions import TransitionGeometry
from test_combined_navigation import scene_for


class GlideDynamicsChecks(TestCase):
    def setUp(self):
        self.model=GlideDynamics(4.,2.,3.,('synthetic fixture only',))
        self.floor=trimesh.creation.box([100.,.2,100.])
        self.floor.apply_translation([0.,-.1,0.])

    def test_height_and_velocity_determine_landing_without_a_goal(self):
        result=self.model.trajectory(scene_for(self.floor),(0,10,0),(1,0),30.)
        np.testing.assert_allclose(result.points[-1],(20.,0.,0.),atol=1e-6)
        self.assertAlmostEqual(result.requirements['duration'],5.)
        self.assertAlmostEqual(result.requirements['stamina_required'],15.)

    def test_stamina_exhaustion_does_not_snap_to_a_landing(self):
        self.assertIsNone(self.model.trajectory(scene_for(self.floor),(0,10,0),(1,0),1.))

    def test_first_wall_contact_precedes_the_floor(self):
        wall=trimesh.creation.box([1.,20.,20.]);wall.apply_translation([5.,5.,0.])
        result=self.model.trajectory(scene_for(trimesh.util.concatenate([self.floor,wall])),
            (0,10,0),(1,0),30.)
        self.assertAlmostEqual(result.points[-1][0],4.5)
        self.assertGreater(result.points[-1][1],0.)

    def test_parameters_require_positive_values_and_evidence(self):
        for args in ((0,1,1,('fixture',)),(1,1,1,()),(1,float('nan'),1,('fixture',))):
            with self.assertRaises(ValueError):GlideDynamics(*args)

    def test_attack_bend_height_is_propagated_not_chosen_from_goal(self):
        result = self.model.attack_descent(scene_for(self.floor), (0, 10, 0), (8, 0), 30., -1.)
        np.testing.assert_allclose(result.points[1], (8, 6, 0), atol=1e-6)
        np.testing.assert_allclose(result.points[-1], (8, 0, 0), atol=1e-6)
        self.assertEqual(tuple(p.kind for p in result.phases), ('glide', 'attack_descent'))
        self.assertEqual(result.requirements['stamina_required'], 6.)

    def test_attack_hits_bridge_before_ground(self):
        bridge = trimesh.creation.box([4., .2, 6.])
        bridge.apply_translation([8., 3., 0.])
        scene = scene_for(trimesh.util.concatenate([self.floor, bridge]))
        result = self.model.attack_descent(scene, (0, 10, 0), (8, 0), 30., -1.)
        self.assertAlmostEqual(result.points[-1][1], 3.1)

    def test_attack_cannot_cross_an_earlier_wall_or_resource_exhaustion(self):
        wall = trimesh.creation.box([1., 20., 20.]);wall.apply_translation([5., 5., 0.])
        scene = scene_for(trimesh.util.concatenate([self.floor, wall]))
        self.assertIsNone(self.model.attack_descent(scene, (0, 10, 0), (8, 0), 30., -1.))
        self.assertIsNone(self.model.attack_descent(scene_for(self.floor), (0, 10, 0), (8, 0), 1., -1.))

    def test_natural_landing_before_requested_attack_is_not_extended_through_floor(self):
        self.assertIsNone(self.model.attack_descent(scene_for(self.floor), (0, 10, 0), (30, 0), 30., -1.))

    def test_departure_uses_source_floor_when_raster_height_is_above_it(self):
        platform=trimesh.creation.box([4.,4.,4.]);platform.apply_translation([0.,8.,0.])
        scene=scene_for(platform)
        geometry=TransitionGeometry(scene,dict(radius=.45,height=1.8,cellHeight=.1))
        launch=geometry.departure(np.array([1.,10.53,0.]),np.array([5.,0.,0.]))
        self.assertGreater(launch[-1][0],2.45)
        self.assertLessEqual(launch[-1][0],2.65+1e-9)
        self.assertAlmostEqual(launch[-1][1],10.)

    def test_small_ground_undulation_is_not_an_air_departure(self):
        base=trimesh.creation.box([8.,4.,4.]);base.apply_translation([0.,8.,0.])
        bump=trimesh.creation.box([1.,.15,4.]);bump.apply_translation([0.,10.075,0.])
        scene=scene_for(trimesh.util.concatenate((base,bump)))
        geometry=TransitionGeometry(scene,dict(radius=.45,height=1.8,cellHeight=.1,maxClimb=.5))
        approach=geometry.departure(np.array([-2.,10.1,0.]),np.array([8.,0.,0.]))
        self.assertGreater(approach[-1][0],4.)
        self.assertTrue(any(p[1]>10.14 for p in approach[:-1]))

    def test_another_floor_outside_support_layer_is_not_a_launch(self):
        platform=trimesh.creation.box([4.,4.,4.]);platform.apply_translation([0.,8.,0.])
        geometry=TransitionGeometry(scene_for(platform),dict(radius=.45,height=1.8,cellHeight=.1))
        self.assertIsNone(geometry.departure(np.array([1.,12.,0.]),np.array([5.,0.,0.])))

    def test_first_supported_landing_survives_a_disconnected_proposed_goal(self):
        from mygi.navigation.ground import GroundRoute
        class Navigator:
            def route(self,a,b,**kwargs):
                if not np.allclose(a,b):return GroundRoute('disconnected',(),0.)
                return GroundRoute('complete',(tuple(a),),0.,0.)
        scene=scene_for(self.floor)
        geometry=TransitionGeometry(scene,dict(radius=.45,height=1.8))
        action=self.model.trajectory(scene,(0,10,0),(1,0),30.)
        result=geometry._finish(((0.,10.,0.),),np.array([40.,0.,0.]),action,Navigator())
        self.assertIsNotNone(result)
        np.testing.assert_allclose(result.points[-1],(20.,0.,0.),atol=1e-9)
