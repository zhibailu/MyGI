"""Batching preserves scalar display rules and separates resource cache inputs."""
import importlib.util
from dataclasses import replace
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np
import trimesh

from mygi.config import load_settings
from mygi.world.holding import HoldingModel, body_clear
from mygi.world.holding_batches import checked
from mygi.world import holding_cache
from mygi.world.geometry_backend import GeometryExecution
from test_geometry_backends import scene_for


class HoldingBatchChecks(TestCase):
    def test_gpu_cache_identity_can_be_read_without_initializing_device(self):
        compute=GeometryExecution('cuda:0').identity
        with patch.object(GeometryExecution,'__enter__',side_effect=AssertionError('CUDA initialized')):
            self.assertTrue(holding_cache.current_compute({}))
            self.assertTrue(holding_cache.current_compute(dict(compute=compute)))
            self.assertFalse(holding_cache.current_compute(dict(compute=dict(compute,obsolete='changed'))))

    def test_deep_water_shortcut_keeps_dry_holes_and_depth_boundary(self):
        from mygi.world.holding_surfaces import standing_patches
        from mygi.world.water import WaterTile
        masks=np.ones((128,128),dtype=np.uint64)
        water=WaterTile('fixture',(0.,0.),masks,np.array([2.]),'fixture')
        triangle=np.array([[.1,0.,.1],[1.9,0.,.1],[.1,0.,1.9]])
        self.assertEqual(list(standing_patches(triangle,[water],1.)),[])
        masks[0,0]=0
        dry=list(standing_patches(triangle,[water],1.))
        self.assertTrue(dry)
        self.assertEqual({mode for mode,_ in dry},{'stand'})
        masks[0,0]=1
        boundary=list(standing_patches(triangle+[0.,1.,0.],[water],1.))
        self.assertTrue(boundary)
        self.assertEqual({mode for mode,_ in boundary},{'shallow'})

    def test_deep_water_shortcut_matches_clipping_near_float_boundary(self):
        from mygi.world.holding_surfaces import standing_patches
        from mygi.world.water import WaterTile
        masks=np.ones((128,128),dtype=np.uint64)
        for dtype in (np.float32,np.float64):
            water=WaterTile('fixture',(0.,0.),masks,np.array([.3],dtype=dtype),'fixture')
            limit=float(water.levels[0])-.1
            for height in (np.nextafter(limit,-np.inf),limit,np.nextafter(limit,np.inf)):
                triangle=np.array([[.1,height,.1],[1.9,height,.1],[.1,height,1.9]])
                actual=list(standing_patches(triangle,[water],.1))
                self.assertEqual({mode for mode,_ in actual},{'shallow'} if height>=limit else set())
                for _,patch in actual:np.testing.assert_array_equal(patch[:,1],float(water.levels[0]))

    def test_route_construction_depends_on_patch_grid_not_display_builder(self):
        from mygi.preprocessing.pipeline import build_inputs
        from mygi.movement.planning import PlanningResources
        from mygi.movement.timing import MotionTiming
        original=load_settings();resources=PlanningResources.load(original.project)
        model=HoldingModel.load(original.project)
        timing=MotionTiming.load(original.data/'reference/motion-audit/cost-coefficients.json')
        mesh=trimesh.creation.box([1.,1.,1.])
        world=(None,mesh,np.zeros(len(mesh.faces),dtype=int),mesh.bounds,[],None)
        with TemporaryDirectory() as temporary:
            root=Path(temporary)
            shutil.copytree(original.project/'src',root/'src',ignore=shutil.ignore_patterns('__pycache__'))
            for name in set(resources.evidence+resources.glide.evidence):
                path=root/name;path.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(original.project/name,path)
            settings=replace(original,project=root)
            before=build_inputs(settings,'fixture',2.,world,model,resources,timing)
            path=root/'src/mygi/world/holding_surfaces.py';source=path.read_text(encoding='utf-8')
            path.write_text(source.replace('clearance_samples=0','clearance_samples=1',1),encoding='utf-8')
            self.assertEqual(before,build_inputs(settings,'fixture',2.,world,model,resources,timing))
            path.write_text(source.replace('steps=max(1,math.ceil','steps=max(2,math.ceil',1),encoding='utf-8')
            self.assertNotEqual(before,build_inputs(settings,'fixture',2.,world,model,resources,timing))

    def test_order_empty_and_final_partial_batch_match_scalar_clearance(self):
        body=HoldingModel.load(load_settings().project).body
        floor=trimesh.creation.box([10,.2,10]);floor.apply_translation([0,-.1,0])
        scene=scene_for([floor])
        roots=[np.array([0.,y,0.]) for y in [0.,-.2,2.,-.05,1.]]
        expected=[body_clear(scene,root,body) for root in roots]
        candidates=[(root,i) for i,root in enumerate(roots)]+[(None,'unclassified')]
        with patch.object(scene,'query_batch_size',return_value=2):
            self.assertEqual(list(checked(scene,iter(candidates),body)),list(enumerate(expected))+[('unclassified',True)])
            self.assertEqual(list(checked(scene,iter(()),body)),[])

    def test_cache_tracks_geometry_and_capsule_rules_but_not_batch_budget(self):
        body=HoldingModel.load(load_settings().project)
        original=Path(holding_cache.__file__).parent
        with TemporaryDirectory() as temporary:
            root=Path(temporary)
            for name in ['holding_surfaces.py','holding_batches.py','geometry.py','holding.py',
                         'surface_tags.py','collision_policy.py','water.py','prepared.py']:
                (root/name).write_bytes((original/name).read_bytes())
            with patch.object(holding_cache,'__file__',str(root/'holding_cache.py')):
                before=holding_cache.identity('fixture',body)
                path=root/'geometry.py';source=path.read_text(encoding='utf-8')
                path.write_text(source.replace('return default','return default * 2',1),encoding='utf-8')
                self.assertEqual(before,holding_cache.identity('fixture',body))
                path=root/'holding_batches.py';source=path.read_text(encoding='utf-8')
                path.write_text(source.replace('query_batch_size(4096)','query_batch_size(2)'),encoding='utf-8')
                self.assertEqual(before,holding_cache.identity('fixture',body))
                path.write_text(source.replace('roots+up*body.radius','roots+up*(body.radius+.01)'),encoding='utf-8')
                self.assertNotEqual(before,holding_cache.identity('fixture',body))
                path.write_text(source.replace('tolerance=1e-6','tolerance=1e-5'),encoding='utf-8')
                self.assertNotEqual(before,holding_cache.identity('fixture',body))
                path.write_text(source,encoding='utf-8')
                path=root/'geometry.py';source=path.read_text(encoding='utf-8')
                path.write_text(source.replace('radius-tolerance','radius-tolerance-.01',1),encoding='utf-8')
                self.assertNotEqual(before,holding_cache.identity('fixture',body))


@skipUnless(importlib.util.find_spec('cupy'),'optional CUDA dependencies not installed')
class HoldingCudaChecks(TestCase):
    def test_same_batch_rules_select_cuda_without_reordering_payloads(self):
        body=HoldingModel.load(load_settings().project).body
        floor=trimesh.creation.box([10,.2,10]);floor.apply_translation([0,-.1,0])
        obstacle=trimesh.creation.box([1.,1.,1.]);obstacle.apply_translation([2.,.5,0.])
        scene=scene_for([floor,obstacle]);rng=np.random.default_rng(81)
        roots=np.column_stack((rng.uniform(-4,4,40),np.zeros(40),rng.uniform(-4,4,40)))
        candidates=list(zip(roots,range(len(roots))))
        expected=list(checked(scene,iter(candidates),body))
        with GeometryExecution('cuda:0') as execution:
            gpu=execution.scene(scene)
            with patch.object(gpu,'query_batch_size',return_value=3):
                actual=list(checked(gpu,iter(candidates),body))
            self.assertEqual(actual,expected)
            self.assertGreater(execution.evidence()['scenes'][0]['calls']['capsules_clear_mask'],1)
