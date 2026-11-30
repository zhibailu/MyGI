"""Wall-input geometry and observable response, independent of game timing."""
from collections import OrderedDict
from dataclasses import replace, asdict
from time import perf_counter
from unittest import TestCase
from unittest.mock import Mock

import numpy as np
import trimesh

from mygi.movement.climbing.model import wall_frame, wall_motion, wall_direction, wall_displacement, vertical_step, wall_keys
from mygi.movement.climbing.geometry import contact_step, bind_normals, SurfaceClimbs, WallLaunch
from mygi.movement.climbing.feedback import WallFeedback
from mygi.movement.climbing.execution import ClimbProgress
from mygi.movement.climbing.model import control_turns_observable
from mygi.movement.types import ActionPhase, ActionSegment
from mygi.control.sustained import KeyMotion
from mygi.world.geometry import TriangleScene, SurfaceHit
from mygi.world.body import swept_body_clear


def scene_for(mesh):
    scene = TriangleScene.__new__(TriangleScene)
    scene.index = dict(kind='collision', tiles=[dict(file='fixture', bounds=mesh.bounds.tolist(),
        pieces=[dict(name='fixture', triangles=len(mesh.faces))])])
    scene.kind = 'collision'; scene.loaded = {'fixture': mesh}; scene.ray_regions = OrderedDict()
    return scene


class CapsuleClearanceChecks(TestCase):
    def test_clearance_mask_retains_individual_collisions_across_batches(self):
        scene=scene_for(trimesh.Trimesh([[0,0,0],[0,1,0],[0,0,1]],[[0,1,2]],process=False))
        starts=np.tile([.25,-1,.5],(600,1));ends=starts+[0,3,0]
        blocked=[0,257,599]
        starts[blocked,0]=ends[blocked,0]=.15
        mask=scene.capsules_clear_mask(starts,ends,.2)
        self.assertEqual(np.flatnonzero(~mask).tolist(),blocked)

    def test_finite_ray_batches_retain_order_face_identity_and_misses(self):
        # Two parallel faces belong to different source pieces. Include more
        # rays than one working batch, shared-edge hits and an opposite ray.
        mesh=trimesh.Trimesh([[0,0,0],[0,1,0],[0,0,1],
                              [1,0,0],[1,1,0],[1,0,1]],[[0,1,2],[3,4,5]],process=False)
        scene=scene_for(mesh)
        scene.index['tiles'][0]['pieces']=[dict(name='first',triangles=1),dict(name='second',triangles=1)]
        starts=np.tile([-1,.25,.25],(600,1));ends=starts+[3,0,0]
        starts[0,1]=ends[0,1]=2.
        starts[-1],ends[-1]=ends[-1].copy(),starts[-1].copy()
        rows=scene.segments(starts,ends)
        self.assertEqual(rows[0],[])
        self.assertEqual([h.face for h in rows[1]],[0,1])
        self.assertEqual([h.geometry_name for h in rows[1]],['first','second'])
        self.assertEqual([h.face for h in rows[-1]],[1,0])
        self.assertEqual([h.distance for h in rows[-1]],[1.,2.])

    def test_face_edge_and_vertex_clearance_for_finite_axes(self):
        scene=scene_for(trimesh.Trimesh([[0,0,0],[0,1,0],[0,0,1]],[[0,1,2]],process=False))
        self.assertFalse(scene.capsules_clear([[-1,.25,.25]],[[1,.25,.25]],.2))
        self.assertFalse(scene.capsules_clear([[.15,-1,.5]],[[.15,2,.5]],.2))
        self.assertFalse(scene.capsules_clear([[-.1,-1,-.1]],[[-.1,1,-.1]],.2))
        self.assertTrue(scene.capsules_clear([[.25,-1,.5]],[[.25,2,.5]],.2))
        self.assertFalse(scene.capsules_clear([[.194,-1,.5]],[[.194,2,.5]],.2))
        self.assertTrue(scene.capsules_clear([[.196,-1,.5]],[[.196,2,.5]],.2))

    def test_later_batch_collision_is_not_skipped(self):
        scene=scene_for(trimesh.Trimesh([[0,0,0],[0,1,0],[0,0,1]],[[0,1,2]],process=False))
        starts=np.tile([.25,-1,.5],(600,1));ends=starts+[0,3,0]
        self.assertTrue(scene.capsules_clear(starts,ends,.2))
        starts[-1,0]=ends[-1,0]=.15
        self.assertFalse(scene.capsules_clear(starts,ends,.2))


class WallMotionChecks(TestCase):
    def test_reverse_discovery_cannot_start_forward_climbing_on_a_floor(self):
        climber=SurfaceClimbs.__new__(SurfaceClimbs)
        climber.geometry=Mock()
        climber.boundaries=Mock(profile={'maxSlope':52.5})
        # This entrance used to bypass attachments() after a reverse trace.
        # Even with no later geometry available, a floor is not a wall entry.
        work=climber._search_steps(np.zeros(3),np.zeros(3),np.array([.1,.995,0.]),1,
            backward=False,max_length=100.,target_component=2,straight_only=True)
        with self.assertRaises(StopIteration) as done:next(work)
        self.assertIsNone(done.exception.value)
        self.assertTrue(climber.wall_face(np.array([1.,0.,0.])))
        self.assertFalse(climber.wall_face(np.array([0.,1.,0.])))

    def test_blocked_first_contact_does_not_hide_a_simple_second_contact(self):
        climber=SurfaceClimbs.__new__(SurfaceClimbs)
        contacts=[(Mock(position=(0.,1.,0.)),np.array([1.,0.,0.])),
                  (Mock(position=(0.,2.,0.)),np.array([1.,0.,0.]))]
        climber.attachments=lambda *args,**kwargs:iter(contacts)
        expected=(7,object());visited=[]
        def search(foot,contact,normal,component,*,straight_only,**kwargs):
            visited.append((contact[1],straight_only))
            if not straight_only:
                while True:yield (0.,1.,0.),1.
            return expected if contact[1]==2. else None
        climber._search_steps=search
        with self.assertRaises(StopIteration) as completed:
            next(climber.trace_steps(WallLaunch((0.,0.,0.),(1.,0.)),1))
        self.assertEqual(completed.exception.value,expected)
        self.assertEqual(visited,[(1.,True),(2.,True)])

    def test_landing_candidate_can_return_to_observed_wall_contact(self):
        points=((0.,0.,0.),(0.,4.,0.))
        phase=ActionPhase('ascend',points,normals=((1.,0.,0.),)*2)
        action=ActionSegment('climb',points,points,4.,phases=(
            ActionPhase('attach',(points[0],)),phase,ActionPhase('mantle',(points[-1],))))
        progress=ClimbProgress(action)
        progress.observe('climbing',False,[0.,0.])
        progress.observe('unknown',False,[0.,2.])
        self.assertTrue(progress.landing_candidate)
        progress.observe('climbing',False,[0.,2.])
        self.assertFalse(progress.landing_candidate)
        self.assertEqual(progress.phase,'ascend')

    def test_wall_control_turn_uses_observed_position_and_never_elapsed_time(self):
        points=((0.,0.,0.),(4.,4.,0.),(4.,4.,5.))
        phase=ActionPhase('ascend',points,normals=((-.8,.6,0.),)*3,
                          inputs=(('W',),('A',)))
        action=ActionSegment('climb',points,points,11.,phases=(
            ActionPhase('attach',(points[0],)),phase,ActionPhase('mantle',(points[-1],))))
        progress=ClimbProgress(action,position_tolerance=.5)
        progress.observe('climbing',False,[0.,0.])
        for _ in range(100):
            self.assertFalse(progress.observe('climbing',False,[0.,0.]))
            self.assertEqual(progress.keys,('W',))
        self.assertTrue(progress.observe('climbing',False,[4.,0.]))
        self.assertEqual(progress.keys,('A',))
        self.assertEqual(progress.corridor,points[1:])

    def test_vertical_turn_without_height_evidence_is_blocked_before_input(self):
        points=((0.,0.,0.),(0.,4.,0.),(0.,4.,5.))
        phase=ActionPhase('ascend',points,normals=((1.,0.,0.),)*3,
                          inputs=(('W',),('A',)))
        action=ActionSegment('climb',points,points,9.,phases=(
            ActionPhase('attach',(points[0],)),phase,ActionPhase('mantle',(points[-1],))))
        self.assertFalse(control_turns_observable(phase,1.5))
        with self.assertRaisesRegex(ValueError,'observable XZ'):
            ClimbProgress(action)

    def test_local_animation_motion_keeps_into_wall_component(self):
        # Local forward faces into the rock, including its vertical component.
        # A tangent-only transform would silently discard this component.
        normal = np.array([-.8, .6, 0.])
        np.testing.assert_allclose(wall_motion(normal, [0., 0., .2]), [.16, -.12, 0.])
        local = np.array([.3, .7, .2])
        world = wall_motion(normal, local)
        self.assertAlmostEqual(np.linalg.norm(world), np.linalg.norm(local))
        self.assertAlmostEqual(float(world @ normal), -.2)

    def test_folded_rock_reacquires_along_normal_instead_of_horizontal(self):
        # Two joined faces: x=.75*y below y=.4, then x=.3+.2*(y-.4).
        vertices = [[x, y, z] for x, y in [(0., 0.), (.3, .4), (.62, 2.)]
                    for z in (-2., 2.)]
        scene = scene_for(trimesh.Trimesh(vertices=vertices,
            faces=[[0, 1, 3], [0, 3, 2], [2, 3, 5], [2, 5, 4]], process=False))
        hit = contact_step(scene, [0., 0., 0.], [-.8, .6, 0.], ('W',), .8, standoff=.6)
        self.assertIsNotNone(hit)
        # Intersection of (.48,.64)+t*(-.8,.6) with the second face.
        t = .132/.92
        np.testing.assert_allclose(hit.position, [.48-.8*t, .64+.6*t, 0.], atol=1e-7)
        self.assertGreater(hit.position[1], .7)  # Old horizontal ray froze Y at .64.

    def test_four_keys_on_rotated_and_sloping_walls(self):
        for normal in ([1.,0.,0.],[0.,0.,-1.],[-.8,.6,0.],[.8,-.6,0.]):
            with self.subTest(normal=normal):
                right,up = wall_frame(normal)
                for keys,expected in [(('W',),up),(('S',),-up),(('D',),right),(('A',),-right)]:
                    direction = wall_direction(keys,normal)
                    np.testing.assert_allclose(direction,expected)
                    self.assertAlmostEqual(float(direction @ normal),0.)
                    self.assertAlmostEqual(float(np.linalg.norm(direction)),1.)
                self.assertGreater(wall_direction(('W',),normal)[1],0.)
        np.testing.assert_allclose(wall_direction(('W',),[-.8,.6,0.]),[.6,.8,0.])
        np.testing.assert_allclose(wall_direction(('D',),[1.,0.,0.]),[0.,0.,1.])

    def test_diagonal_has_no_artificial_speed_boost_and_release_is_zero(self):
        np.testing.assert_allclose(wall_direction(('W','D'),[1.,0.,0.]),[0.,2**-.5,2**-.5])
        self.assertAlmostEqual(np.linalg.norm(wall_displacement([1.,0.,0.],('W','D'),2.)),2.)
        np.testing.assert_array_equal(wall_direction((),[1.,0.,0.]),[0.,0.,0.])
        for keys in [('W','S'),('A','D'),('SPACE',)]:
            with self.assertRaises(ValueError):wall_direction(keys,[1.,0.,0.])
        for normal in ([0.,1.,0.],[0.,-1.,0.],[0.,0.,0.]):
            with self.assertRaises(ValueError):wall_direction(('W',),normal)

    def test_search_vertical_step_is_the_same_wall_w_and_s_projection(self):
        normal=np.array([-.8,.6,0.])
        for rise in (.35,-.35):
            step=vertical_step([0.,0.,0.],normal,rise)
            expected=wall_direction(('W',) if rise>0 else ('S',),normal)
            np.testing.assert_allclose(step/np.linalg.norm(step),expected)
            self.assertAlmostEqual(step[1],rise)

    def test_inverse_input_uses_the_same_eight_direction_model(self):
        for normal in ([1.,0.,0.],[-.8,.6,0.],[0.,0.,-1.]):
            for keys in [('W',),('S',),('A',),('D',),('W','A'),('W','D'),('S','A'),('S','D')]:
                self.assertEqual(wall_keys(wall_direction(keys,normal)*2.,normal),keys)

    def test_real_triangles_reacquire_each_wasd_contact_on_inclined_wall(self):
        normal=np.array([-.8,.6,0.]); right,up=wall_frame(normal)
        vertices=np.array([-right-up,right-up,right+up,-right+up])*10.
        scene=scene_for(trimesh.Trimesh(vertices=vertices,faces=[[0,2,1],[0,3,2]],process=False))
        for keys in [('W',),('S',),('A',),('D',),('W','D')]:
            with self.subTest(keys=keys):
                hit=contact_step(scene,np.zeros(3),normal,keys,.5)
                self.assertIsNotNone(hit)
                np.testing.assert_allclose(hit.position,wall_displacement(normal,keys,.5),atol=1e-8)
                np.testing.assert_allclose(hit.normal,normal,atol=1e-8)

    def test_reacquisition_cannot_skip_an_occluding_roof_or_missing_contact(self):
        roof=SurfaceHit((0.,1.,0.),(0.,-1.,0.),.1,'collision','fixture',0)
        wall=SurfaceHit((0.,1.,0.),(-1.,0.,0.),.2,'collision','fixture',1)
        scene=Mock()
        scene.segments.return_value=[[roof,wall]]
        self.assertIsNone(contact_step(scene,[0.,0.,0.],[-1.,0.,0.],('W',),1.))
        scene.segments.return_value=[[]]
        self.assertIsNone(contact_step(scene,[0.,0.,0.],[-1.,0.,0.],('D',),1.))

    def test_valid_wall_contact_does_not_authorize_a_body_sweep_through_a_shelf(self):
        wall=trimesh.creation.box([1.,8.,8.]);wall.apply_translation([.5,4.,0.])
        shelf=trimesh.creation.box([2.,.3,2.]);shelf.apply_translation([-.8,3.,0.])
        scene=scene_for(trimesh.util.concatenate([wall,shelf]))
        self.assertFalse(swept_body_clear(scene,[[-.6,0.,0.],[-.6,5.,0.]],.3,1.6))

    def test_cached_trace_normals_are_recovered_from_collision_and_roundtrip(self):
        mesh=trimesh.creation.box([1.,8.,8.]);mesh.apply_translation([.5,4.,0.])
        attach=((-1.,0.,0.),(-.65,0.,0.))
        ascent=((- .65,0.,0.),(-.65,4.,0.))
        mantle=(ascent[-1],(.5,5.,0.))
        action=ActionSegment('climb',(*attach,*ascent[1:],mantle[-1]),(),6.,
            requirements=dict(contact_height=.9,wall_standoff=.65),phases=(
                ActionPhase('attach',attach),ActionPhase('ascend',ascent),ActionPhase('mantle',mantle)))
        bound=bind_normals(scene_for(mesh),action)
        self.assertFalse(action.phases[1].normals)
        np.testing.assert_allclose(bound.phases[1].normals,[[-1.,0.,0.]]*2)
        self.assertEqual(ActionSegment.from_document(asdict(bound)),bound)

    def test_capture_input_lookup_does_not_substitute_latest_request(self):
        with KeyMotion(Mock(),lambda:None,max_blind_seconds=2.) as motion:
            motion.renew(('W',),2.)
            with motion.condition:
                self.assertTrue(motion.condition.wait_for(lambda:motion.held=={'W'},timeout=1))
                before=perf_counter()
            motion.renew(('A',),2.)
            with motion.condition:
                self.assertTrue(motion.condition.wait_for(lambda:motion.held=={'A'},timeout=1))
                after=perf_counter()
            self.assertEqual(motion.keys_at(before),('W',))
            self.assertEqual(motion.keys_at(after),('A',))
            motion.stop()
            self.assertEqual(motion.keys_at(perf_counter()),())

    def test_vertical_w_feedback_records_motion_without_inventing_height(self):
        phase=ActionPhase('ascend',((0.,0.,0.),(0.,10.,0.)),normals=((1.,0.,0.),)*2)
        feedback=WallFeedback(phase)
        for frame in range(50):
            response=feedback.observe([0.,0.],frame,keys=('W',),moving=True,position_tolerance=1.)
            self.assertEqual(response.response,'moving_height_unmeasured')
            self.assertFalse(response.y_measured)
        self.assertIsNone(feedback.observe([0.,0.],49,keys=('W',),moving=True,position_tolerance=1.))

    def test_observed_slope_drift_and_lateral_movement_use_input_specific_direction(self):
        phase=ActionPhase('ascend',((0.,0.,0.),(6.,8.,0.)),normals=((-.8,.6,0.),)*2)
        feedback=WallFeedback(phase)
        for frame,x in enumerate([0.,.8,1.6,2.4]):
            response=feedback.observe([x,0.],frame,keys=('W',),moving=True,position_tolerance=.5)
            self.assertEqual(response.response,'moving')
            np.testing.assert_allclose(response.predicted_direction,[.6,.8,0.])
        lateral=replace(phase,points=((0.,0.,0.),(0.,0.,5.)))
        feedback=WallFeedback(lateral)
        feedback.observe([0.,0.],0,keys=('A',),moving=True,position_tolerance=.2)
        response=feedback.observe([0.,1.],1,keys=('A',),moving=True,position_tolerance=.2)
        self.assertEqual(response.response,'moving')
        np.testing.assert_allclose(response.predicted_direction,[0.,0.,1.])

    def test_wrong_direction_and_missing_visual_evidence_remain_distinct(self):
        phase=ActionPhase('ascend',((0.,0.,-5.),(0.,0.,5.)),normals=((1.,0.,0.),)*2)
        feedback=WallFeedback(phase)
        response=feedback.observe([0.,0.],0,keys=('D',),moving=None,position_tolerance=.2)
        self.assertEqual(response.response,'visual_unavailable')
        response=feedback.observe([0.,-1.],1,keys=('D',),moving=True,position_tolerance=.2)
        self.assertEqual(response.response,'opposite_to_wall_input')
        response=feedback.observe([0.,-1.],2,keys=('A',),moving=True,position_tolerance=.2)
        self.assertEqual(response.response,'moving')
        np.testing.assert_array_equal(response.observed_delta_xz,[0.,0.])

    def test_stationary_wall_view_and_large_map_jump_are_not_motion_model_failure(self):
        phase=ActionPhase('ascend',((0.,0.,-5.),(0.,0.,5.)),normals=((1.,0.,0.),)*2)
        feedback=WallFeedback(phase)
        feedback.observe([0.,0.],0,keys=('D',),moving=False,position_tolerance=.2)
        response=feedback.observe([0.,-1.],1,keys=('D',),moving=False,position_tolerance=.2)
        self.assertEqual(response.response,'localization_visual_conflict')
