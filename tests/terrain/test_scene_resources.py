"""Real resource chain, Unity transform order, and conditional-scene isolation."""

from mygi.config import load_settings
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from mygi.world.transforms import placement_matrix
from mygi.world.geometry import TriangleScene, GeometryRegion, combine_regions
from mygi.navigation.ground import build_region
from mygi.world.resources import decode_finmap, resolve_bundle_targets, resolve_bundle_references

ROOT=Path(__file__).resolve().parents[2]


class ResourceChecks(unittest.TestCase):
    def test_real_recipe_resolves_to_actual_collision_prefab(self):
        path=load_settings().resources/'client-data/client-legacy-references-01/06703886/CAB-3ecab75da5be9bb8233fff1e701e23be/1941622530884785440.raw'
        _,_,recipes=decode_finmap(path)
        recipe=next(r for r in recipes if r.key&0xffffffff==3079911971)
        self.assertEqual(recipe.tail_references[0],14030599380251125720)
        manifest=json.loads((load_settings().resources/'client-data/windrise-prop-resources-01/resources.json').read_text())
        target=manifest['targets'][str(recipe.tail_references[0])]
        self.assertEqual(target['cab'],'CAB-84d0dfe2b2782621b9ed7a46b558cea8')
        scene=TriangleScene(ROOT/'tests/fixtures/terrain/placed-resource')
        rock=next(p for p in scene.index['tiles'][0]['pieces'] if p['instance']['instance_key']==58755303)
        self.assertEqual(rock['mesh_id'],-2447405964882857424)
        self.assertEqual(rock['triangles'],200)
        self.assertEqual(scene.index['activation'],'explicit_candidate_snapshot')

    def test_middle_hash_collision_is_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts/test-runs') as temp:
            path=Path(temp)/'bundles.jsonl'
            row=dict(source='copy',sha256='digest',bundles=[dict(cab='CAB-a',externals=[],
                containers=[dict(name='42',file=0,path=1)]),dict(cab='CAB-b',externals=[],
                containers=[dict(name='42',file=0,path=2)])])
            path.write_text(json.dumps(row)+'\n',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'collisions|Ambiguous'):
                resolve_bundle_targets(path,{42<<8})
            result=resolve_bundle_references(path,{42<<8})
            self.assertEqual(result.targets,{})
            self.assertEqual(len(result.ambiguous[42<<8]),2)

    def test_unity_euler_applies_z_then_x_then_y(self):
        m=placement_matrix([10,20,30],[90,90,90],[2,3,4])
        # X -> Z-rotation Y -> X-rotation Z -> Y-rotation X.
        np.testing.assert_allclose(m@np.array([1,0,0,1]),[12,20,30,1],atol=1e-8)
        with self.assertRaises(ValueError):placement_matrix([0,0,0],[0,0,0],[0,1,1])

    def test_conditional_snapshot_cannot_silently_become_constant_geometry(self):
        r=GeometryRegion(np.array([[0.,0.,0.],[1.,0.,0.],[0.,0.,1.]]),
            np.array([[0,1,2]]),np.array([[-1.,-1.,-1.],[2.,2.,2.]]),
            'instance_collision',('actual prefab',),'explicit_candidate_snapshot')
        with self.assertRaisesRegex(ValueError,'activation'):combine_regions(r)
        self.assertEqual(combine_regions(r,allow_snapshot=True).activation,'explicit_candidate_snapshot')
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts/test-runs') as temp:
            with self.assertRaisesRegex(ValueError,'active scene'):
                build_region(r,Path(temp)/'nav')


if __name__=='__main__':unittest.main(verbosity=2)
