"""Device execution must not discard CPU seals or hide CUDA implementation edits."""
import json
import importlib.util
from dataclasses import replace, asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

from mygi.preprocessing.store import compute_inputs, complete, digest
from mygi.world.geometry_backend import GeometryExecution


class ComputeCacheChecks(TestCase):
    def test_submission_policy_is_separate_from_numerical_cache_identity(self):
        import mygi.world.geometry_backend as backend
        with TemporaryDirectory() as temporary:
            root=Path(temporary)
            for name in ('__init__.py','cuda.py','kernels.py','spatial.py','segments.py','execution.py'):
                (root/name).write_bytes(Path(backend.__file__).with_name(name).read_bytes())
            with patch.object(backend,'__file__',str(root/'__init__.py')):
                execution=GeometryExecution('cuda:0')
                before=execution.identity
                (root/'execution.py').write_bytes(b'changed submission budget and event timing')
                tuned=GeometryExecution('cuda:0')
                self.assertEqual(before,tuned.identity)
                self.assertNotEqual(execution.submission_identity,tuned.submission_identity)
                original=(root/'segments.py').read_bytes()
                (root/'segments.py').write_bytes(b'changed source attribution and tie handling')
                self.assertNotEqual(before,GeometryExecution('cuda:0').identity)
                (root/'segments.py').write_bytes(original)
                (root/'kernels.py').write_bytes(b'changed geometric predicate')
                self.assertNotEqual(before,GeometryExecution('cuda:0').identity)
                (root/'kernels.py').unlink()
                with self.assertRaises(FileNotFoundError):GeometryExecution('cuda:0')

    def test_cpu_cache_is_reused_and_new_cuda_stages_bind_implementation(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary);inputs={'world':'one','rules':'unchanged'}
            execution=SimpleNamespace(index=0,identity={'kernel':'v1'})
            fresh=compute_inputs(root,inputs,execution)
            self.assertEqual(fresh['compute'],execution.identity)
            self.assertNotEqual(digest(fresh),digest(inputs))
            changed=compute_inputs(root,inputs,SimpleNamespace(index=0,identity={'kernel':'v2'}))
            self.assertNotEqual(digest(fresh),digest(changed))
            directory=root/digest(inputs);directory.mkdir()
            (directory/'proof').write_bytes(b'CPU proof')
            complete(directory,inputs,['proof'])
            before=(directory/'manifest.json').read_bytes()
            self.assertEqual(compute_inputs(root,inputs,execution),inputs)
            self.assertEqual(compute_inputs(root,inputs,None),inputs)
            self.assertEqual((directory/'manifest.json').read_bytes(),before)

    def test_damaged_cpu_stage_is_not_silently_replaced_by_cuda(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary);inputs={'world':'one'};directory=root/digest(inputs);directory.mkdir()
            (directory/'proof').write_bytes(b'CPU proof');complete(directory,inputs,['proof'])
            (directory/'proof').write_bytes(b'damaged')
            with self.assertRaisesRegex(ValueError,'Damaged'):
                compute_inputs(root,inputs,SimpleNamespace(index=0,identity={}))

    def test_cpu_execution_does_not_import_cuda_backend(self):
        import subprocess,sys
        subprocess.run([sys.executable,'-c',
            "import sys; from mygi.world.geometry_backend import GeometryExecution; "
            "e=GeometryExecution('cpu'); e.__enter__(); "
            "assert 'cupy' not in sys.modules; assert 'mygi.world.geometry_backend.cuda' not in sys.modules"],check=True)

    def test_explicit_cuda_failure_stops_before_inventory_or_dispatch(self):
        from mygi.preprocessing.batch import run
        with TemporaryDirectory() as temporary, \
             patch('mygi.world.geometry_backend.cuda.CudaScene.preflight',
                   side_effect=RuntimeError('CUDA unavailable')), \
             patch('mygi.preprocessing.batch.controller.inventory') as inventory:
            record=Path(temporary)/'record'
            with self.assertRaisesRegex(RuntimeError,'CUDA unavailable'):
                run(None,record,2,8.,device='cuda:0')
            inventory.assert_not_called()
            self.assertFalse(record.exists())


@skipUnless(importlib.util.find_spec('cupy'),'optional CUDA dependencies not installed')
class DevicePipelineChecks(TestCase):
    def setUp(self):
        from mygi.config import load_settings
        self.root=Path(self.enterContext(TemporaryDirectory()))
        self.original=load_settings()

    def source(self,label):
        import numpy as np
        import trimesh
        from mygi.world.holding import HoldingModel
        from mygi.preprocessing.storage import save
        settings=replace(self.original,data=self.root/label/'data',state=self.root/label/'state',preparation=None)
        timing=settings.data/'reference/motion-audit/cost-coefficients.json';timing.parent.mkdir(parents=True)
        timing.write_bytes((self.original.data/'reference/motion-audit/cost-coefficients.json').read_bytes())
        directory=settings.surface_graphs/'fixture/candidates';directory.mkdir(parents=True)
        floor=trimesh.creation.box([20,.2,20]);floor.apply_translation([0,-.1,0])
        points=np.array([[0.,0,0],[1.,0,0],[2.,0,0]])
        edges=np.array([[0,1],[1,2],[1,0],[2,1]])
        arrays=dict(points=points,contacts=points.copy(),normals=np.tile([0.,1,0],(3,1)),
            triangles=points[:,None,:]+np.array([[-.2,0,-.2],[.2,0,-.2],[0,0,.2]]),modes=np.zeros(3,np.uint8),
            edges=edges,paths=points[edges[:,[0,0,1,1]]],kinds=np.zeros(4,np.uint8),
            seconds=np.ones(4),stamina=np.zeros(4),unknown=np.zeros(4,np.uint8))
        save(directory/'graph.npz',arrays)
        np.savez_compressed(directory/'world.npz',vertices=floor.vertices,faces=floor.faces)
        (directory/'world-index.json').write_text(json.dumps(dict(tiles=[dict(file='source',bounds=floor.bounds.tolist(),
            pieces=[dict(name='floor',triangles=len(floor.faces))])])),encoding='utf-8')
        (directory/'manifest.json').write_text(json.dumps(dict(identity='candidates',selection='fixture',spacing=2.,
            body=asdict(HoldingModel.load(self.original.project).body),bounds=floor.bounds.tolist(),
            run_mps=5.25,limits=[])),encoding='utf-8')
        return settings,directory

    def prepare(self,settings,source,execution=None):
        from mygi.preprocessing.layers import prepare_layers
        from mygi.preprocessing.pipeline import assemble_layers
        from mygi.preprocessing.water_provider import facts_for
        from mygi.preprocessing.capabilities import Target
        prepared=prepare_layers(settings,source,target=Target(('walk',)),
            water_facts=facts_for(settings,source,water_tiles=[]),execution=execution,progress=lambda *a,**k:None)
        return assemble_layers(settings,prepared)[0],prepared

    def test_new_cuda_build_matches_cpu_and_kernel_identity_is_sealed(self):
        import numpy as np
        from mygi.preprocessing.source import SurfaceGraph
        cpu_settings,cpu_source=self.source('cpu');gpu_settings,gpu_source=self.source('cuda')
        cpu,_=self.prepare(cpu_settings,cpu_source)
        with GeometryExecution('cuda:0') as execution:
            gpu,prepared=self.prepare(gpu_settings,gpu_source,execution)
            self.assertTrue(prepared.report['layers']['walk/stand-stand']['validated'])
            self.assertTrue(execution.evidence()['scenes'])
        a,b=SurfaceGraph(cpu),SurfaceGraph(gpu)
        np.testing.assert_array_equal(a.edges,b.edges)
        np.testing.assert_array_equal(a.points,b.points)
        np.testing.assert_array_equal(a.seconds,b.seconds)
        layer=b.meta['layers'][0]
        seal=json.loads((gpu.parent.parent/layer['checks']/'manifest.json').read_text(encoding='utf-8'))
        # Medium proof references its physical proof, whose inputs bind CUDA.
        physical=json.loads((gpu.parent.parent/seal['inputs']['physical']/'manifest.json').read_text(encoding='utf-8'))
        self.assertIn('compute',physical['inputs'])

    def test_switching_to_cuda_reuses_sealed_cpu_layers_without_rechecking(self):
        settings,source=self.source('shared');first,_=self.prepare(settings,source)
        with GeometryExecution('cuda:0') as execution, \
             patch('mygi.preprocessing.layers.certify',side_effect=AssertionError('CPU proof discarded')):
            second,prepared=self.prepare(settings,source,execution)
            self.assertEqual(first,second)
            self.assertFalse(prepared.report['layers']['walk/stand-stand']['validated'])
            self.assertEqual(execution.evidence()['scenes'],[])
