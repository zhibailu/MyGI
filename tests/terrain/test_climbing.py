"""Check actual wall support and the explicitly bounded transform hypothesis."""

from mygi.config import load_settings
import json
from pathlib import Path
import unittest
import sys

import numpy as np

from mygi.world.geometry import TriangleScene
from tools.experiments.climbing_reference import wall_evidence, continuous_wall, wall_path, wall_keys, ClimbPlanner, WallFollower
from mygi.navigation.ground import GroundNavigator

ROOT=Path(__file__).resolve().parents[2]


class ClimbingChecks(unittest.TestCase):
    def test_lateral_leg_cannot_be_completed_by_time_while_stuck(self):
        follower=WallFollower([[0.,0.,0.],[0.,0.,3.],[0.,4.,3.]],
                              [[-1.,0.,0.]]*3)
        for frame in range(50):
            keys,estimate=follower.command([0.,0.],frame*.2,moving=True,active_seconds=.2)
            self.assertEqual(keys,('A',))
            self.assertEqual(estimate['wall_leg'],0)
        keys,estimate=follower.command([0.,3.],10.,moving=True,active_seconds=.2)
        self.assertEqual(keys,('W',))
        self.assertEqual(estimate['wall_leg'],1)
        progress=estimate['progress']
        _,estimate=follower.command([0.,3.],10.2,moving=True,active_seconds=0.)
        self.assertEqual(estimate['progress'],progress)
    def test_unity_wall_right_and_normal_offset_do_not_reverse_lateral_control(self):
        self.assertEqual(wall_keys([0.,0.,1.],[1.,0.,0.]),('D',))
        self.assertEqual(wall_keys([0.,0.,-1.],[1.,0.,0.]),('A',))
        follower=WallFollower([[.53,0.,0.],[.53,0.,3.],[.53,4.,3.]],
                              [[1.,0.,0.]]*3)
        keys,_=follower.command([-.3,0.],0.)
        self.assertEqual(keys,('D',))
        keys,estimate=follower.command([-.3,3.],.2,moving=True,active_seconds=.2)
        self.assertEqual(keys,('W',))
        self.assertEqual(estimate['wall_leg'],1)
    def test_short_ledge_accepts_shared_attachment_and_mantle_sample(self):
        from unittest.mock import Mock
        from mygi.world.geometry import SurfaceHit
        scene = Mock()
        scene.segments.side_effect = lambda starts, ends: [
            [SurfaceHit((0., float(a[1]), float(a[2])), (-1.,0.,0.), 1.,
                        'collision', 'fixture', 0)] for a in starts]
        scene.capsules_clear.return_value = True
        planned = wall_path(scene, [-1.,0.,0.], [1.,.8,0.], lateral_range=.3, spacing=.3)
        self.assertIsNotNone(planned)
        self.assertEqual(len(planned[0]), 1)
        # Even a single-sample ledge must keep attachment/mantle clearance.
        scene.capsules_clear.return_value = False
        self.assertIsNone(wall_path(scene, [-1.,0.,0.], [1.,.8,0.]))

    def test_lateral_wall_path_goes_around_a_head_blocking_shelf(self):
        import tempfile
        import trimesh
        def box(extents,center):
            mesh=trimesh.creation.box(extents);mesh.apply_translation(center);return mesh
        mesh=trimesh.util.concatenate([
            box([2.,8.,12.],[1.,4.,0.]),
            box([1.2,.4,3.],[-.6,4.,0.]),
            box([8.,.2,12.],[-4.,-.1,0.])])
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts/test-runs') as tmp:
            folder=Path(tmp)
            np.savez(folder/'mesh.npz',vertices=mesh.vertices,faces=mesh.faces)
            (folder/'index.json').write_text(json.dumps(dict(kind='collision',tiles=[dict(
                file='mesh.npz',bounds=mesh.bounds.tolist(),pieces=[dict(name='lip',triangles=len(mesh.faces))])])),encoding='utf-8')
            scene=TriangleScene(folder)
            lower,upper=np.array([-1.,0.,0.]),np.array([1.,8.,0.])
            self.assertFalse(continuous_wall(scene,lower,upper))
            planned=wall_path(scene,lower,upper)
            self.assertIsNotNone(planned)
            points,normals=map(np.array,planned)
            self.assertGreater(np.max(np.abs(points[:,2])),1.5)
            commands=[wall_keys(b-a,n) for a,b,n in zip(points,points[1:],normals)]
            self.assertTrue(any('A' in keys for keys in commands))
            self.assertTrue(any('D' in keys for keys in commands))
            self.assertIsNone(wall_path(scene,lower,upper,allowed_keys={('W',)}))
            self.assertIn(('S',),[wall_keys([0.,-1.,0.],[-1.,0.,0.])])
            # Replan from an attached body below the shelf, without requiring a
            # ground mount and with an exit offset along the wall.
            attached=wall_path(scene,[-.53,1.8,0.],[1.,8.,3.],
                               inward=[1.,0.],attached=True)
            self.assertIsNotNone(attached)
            points=np.array(attached[0])
            self.assertLess(abs(points[0,1]-1.8),.3)
            self.assertGreater(points[-1,2],2.)

    def test_two_terraces_are_two_climbs_in_one_route(self):
        import tempfile
        import trimesh
        from mygi.world.geometry import GeometryRegion
        from mygi.navigation.ground import build_region
        meshes=[]
        for extents,center in [([10.,.2,10.],[-5.,-.1,0.]),
                                ([4.,4.,10.],[2.,2.,0.]),
                                ([8.,8.,10.],[8.,4.,0.])]:
            mesh=trimesh.creation.box(extents);mesh.apply_translation(center);meshes.append(mesh)
        mesh=trimesh.util.concatenate(meshes)
        bounds=np.array([[-12.,-2.,-7.],[14.,12.,7.]])
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts/test-runs') as tmp:
            folder=Path(tmp)/'nav'
            build_region(GeometryRegion(mesh.vertices,mesh.faces,bounds,'collision',('terraces',),'test_fixture'),folder)
            with GroundNavigator(folder) as nav:
                route,_=ClimbPlanner(nav,nav).plan([-5.,0.,0.],[9.,8.,0.],max_rise=4.5)
                self.assertEqual(len(route.transitions),2)
                self.assertLessEqual(max(t.rise for t in route.transitions),4.5)
                self.assertLess(np.linalg.norm(np.array(route.goal)-[9.,8.,0.]),.3)

    def test_directional_input_releases_on_expiry_cancel_and_direction_change(self):
        from mygi.control.sustained import KeyMotion
        from threading import Event
        from time import monotonic,sleep
        class Keyboard:
            def __init__(self):self.held=set()
            def press(self,key):self.held.add(key)
            def release(self,key):self.held.discard(key)
        keyboard=Keyboard();cancelled=Event()
        def guard():
            if cancelled.is_set():raise RuntimeError('cancelled')
        def wait_until(condition):
            until=monotonic()+1.
            while not condition() and monotonic()<until:sleep(.005)
            self.assertTrue(condition())
        with self.assertRaisesRegex(RuntimeError,'cancelled'):
            with KeyMotion(keyboard,guard,max_blind_seconds=.15) as motion:
                motion.renew(('W','A'),.15)
                wait_until(lambda:keyboard.held=={'W','A'})
                motion.renew(('S','D'),.15)
                wait_until(lambda:keyboard.held=={'S','D'})
                wait_until(lambda:not keyboard.held)
                motion.renew(('A',),.15)
                wait_until(lambda:keyboard.held=={'A'})
                cancelled.set()
                wait_until(lambda:not keyboard.held)
    def test_live_springvale_head_collision_is_not_a_valid_connection(self):
        directory=load_settings().resources/'navigation/springvale'
        failed=json.loads((directory/'candidate-collision.json').read_text(encoding='utf-8'))['transition']
        self.assertFalse(continuous_wall(TriangleScene(directory/'collisions'),
                         np.array(failed['lower_edge']),np.array(failed['upper_edge'])))

    def test_wall_foot_does_not_prove_an_unbroken_ascent(self):
        import tempfile
        import trimesh
        def box(extents,center):
            mesh=trimesh.creation.box(extents);mesh.apply_translation(center);return mesh
        lower=np.array([-1.,0.,0.]);upper=np.array([1.,8.,0.])
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts/test-runs') as tmp:
            folder=Path(tmp)
            for name,mesh,expected in [
                ('wall',box([2.,8.,6.],[1.,4.,0.]),True),
                ('gap',trimesh.util.concatenate([box([2.,2.,6.],[1.,1.,0.]),
                                               box([2.,2.,6.],[1.,7.,0.])]),False),
                ('overhang',trimesh.util.concatenate([box([2.,4.,6.],[1.,2.,0.]),
                                                    box([3.,4.,6.],[.5,6.,0.])]),False)]:
                directory=folder/name;directory.mkdir()
                np.savez(directory/'mesh.npz',vertices=mesh.vertices,faces=mesh.faces)
                (directory/'index.json').write_text(json.dumps(dict(kind='collision',
                    activation='test_fixture',tiles=[dict(file='mesh.npz',bounds=mesh.bounds.tolist(),
                    pieces=[dict(name=name,triangles=len(mesh.faces))])])),encoding='utf-8')
                scene=TriangleScene(directory)
                self.assertEqual(len(wall_evidence(scene,lower,upper)),3)
                self.assertEqual(continuous_wall(scene,lower,upper),expected,name)
            # A head can hit a thin shelf without the capsule axis crossing it.
            roof=box([2.,.1,6.],[-.5,3.7,0.])
            directory=folder/'head';directory.mkdir()
            np.savez(directory/'mesh.npz',vertices=roof.vertices,faces=roof.faces)
            (directory/'index.json').write_text(json.dumps(dict(kind='collision',
                tiles=[dict(file='mesh.npz',bounds=roof.bounds.tolist(),
                pieces=[dict(name='shelf',triangles=len(roof.faces))])])),encoding='utf-8')
            scene=TriangleScene(directory)
            self.assertFalse(scene.capsules_clear([[-.5,2.45,0.]],[[-.5,3.35,0.]],.45))
            self.assertTrue(scene.capsules_clear([[-3.,2.45,0.]],[[-3.,3.35,0.]],.45))

    @classmethod
    def setUpClass(cls):
        cls.scene=TriangleScene(load_settings().resources/'geometry/placed-collision')
        cls.plan=json.loads((load_settings().resources/'navigation/windrise-climb/transition.json').read_text(encoding='utf-8'))

    def test_three_actual_collision_rays_support_the_selected_wall(self):
        t=self.plan['transition']
        hits=wall_evidence(self.scene,np.array(t['lower_edge']),np.array(t['upper_edge']))
        self.assertEqual(len(hits),3)
        np.testing.assert_allclose(hits,t['wall_hits'],atol=1e-5)
        # Moving both endpoints above this wall cannot preserve its evidence.
        high=np.array([0.,100.,0.])
        self.assertEqual(wall_evidence(self.scene,np.array(t['lower_edge'])+high,
                                      np.array(t['upper_edge'])+high),())

    def test_omitted_tree_rotation_is_explicit_candidate_not_silent_repair(self):
        index=self.scene.index
        pieces=index['tiles'][0]['pieces']
        tree=next(p for p in pieces if p['instance']['instance_key']==58748827)
        self.assertEqual(tree['rotation_source'],'omitted_identity_candidate')
        self.assertIsNone(tree['instance']['rotation_euler'])
        self.assertEqual(tree['placement_rotation_euler'],[0.,0.,0.])
        self.assertEqual(index['activation'],'explicit_candidate_snapshot')
        self.assertFalse(index['activation_resolved'])
        strict=json.loads((ROOT/'tests/fixtures/terrain/placed-strict/index.json').read_text(encoding='utf-8'))
        self.assertFalse(any(p['instance']['instance_key']==58748827 for p in strict['tiles'][0]['pieces']))

    def test_real_tree_collision_changes_the_failed_segment_to_a_detour(self):
        start=[1890.209,223.42087,-1097.3711]
        goal=[1887.2,224.7,-1091.]
        with GroundNavigator(ROOT/'tests/fixtures/terrain/tree-missing-nav') as old:
            missed=old.route(start,goal)
        with GroundNavigator(load_settings().resources/'navigation/windrise-body') as current:
            corrected=current.route(start,goal)
        self.assertEqual(missed.status,'complete')
        self.assertTrue(missed.direct_walk)
        self.assertEqual(corrected.status,'complete')
        self.assertFalse(corrected.direct_walk)
        self.assertGreater(corrected.length,missed.length+2.)


if __name__=='__main__':
    unittest.main()
