"""Physical package derivation, mirrored winding and candidate binding contracts."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from mygi.config import load_settings
from mygi.navigation.scene_build import assemble, bind
from mygi.world.importers.scene_package import PackageBuilder
from mygi.world.scenes import SceneRepository


class SceneNavigationChecks(unittest.TestCase):
    def fixture(self, root):
        (root/'config').mkdir()
        (root/'config/scenes.toml').write_text('[scenes.sample]\npackage="sample"\n', encoding='utf-8')
        builder = PackageBuilder(root/'resources/scenes/sample')
        points = np.array([[0.,0,0], [0,0,4], [4,0,0]])
        builder.mesh('ground', points, np.array([[0,1,2]]), {'kind':'fixture'})
        matrix = np.diag([-1.,1,1,1]); matrix[0,3] = 65
        for layer in ['render', 'collision']:
            builder.objects.append(dict(id=layer, instance_id='one', name=layer, layer=layer,
                mesh='ground', matrix=matrix.tolist(), bounds=[[61,0,0],[65,0,4]],
                activation='unknown', placement_uncertainty=[]))
        builder.finish('sample', [[60,-1,-1],[68,5,5]], [64,0,0], [], ['fixture'])
        settings = replace(load_settings(), project=root, resources=root/'resources')
        return SceneRepository(settings), builder

    def test_physical_layers_deduplicate_chunks_and_preserve_mirrored_upward_winding(self):
        with TemporaryDirectory() as temporary:
            repository, builder = self.fixture(Path(temporary))
            self.assertGreater(len(repository.document('sample')['chunks']), 1)
            region, records = assemble(repository, 'sample')
            self.assertEqual(len(records), 1)
            self.assertEqual(len(region.faces), 1)
            triangle = region.vertices[region.faces[0]]
            self.assertGreater(np.cross(triangle[1]-triangle[0], triangle[2]-triangle[0])[1], 0)
            self.assertEqual(set(region.vertices[:,0]), {61,65})
            mesh = builder.output/'meshes/ground.meshbin'
            mesh.write_bytes(mesh.read_bytes()+b'corrupt')
            with self.assertRaisesRegex(ValueError, 'fingerprint'):
                assemble(repository, 'sample')

    def test_binding_keeps_execution_blocked_and_checks_display_surface_hash(self):
        with TemporaryDirectory() as temporary:
            repository, _ = self.fixture(Path(temporary))
            output = repository.settings.resources/'navigation/candidate'; output.mkdir(parents=True)
            polygons = output/'polygons.json'; polygons.write_text('[]', encoding='utf-8')
            metadata = dict(scene_geometry_sha256=repository.document('sample')['geometry_sha256'],
                geometry_sha256='input', navmesh_sha256='nav', profile={}, scene_complete=False,
                shape_calibrated_in_game=False, unresolved_water=[{'name':'unresolved'}],
                polygons_sha256=hashlib.sha256(polygons.read_bytes()).hexdigest())
            (output/'build.json').write_text(json.dumps(metadata), encoding='utf-8')
            bind(repository, 'sample', output)
            scene = repository.get('sample')
            self.assertTrue(scene.navigation_ready)
            self.assertTrue(scene.execution_blockers)
            self.assertFalse(repository.document('sample')['scene_complete'])
            self.assertEqual(repository.navigation_surface('sample'), polygons.resolve())
            polygons.write_text('[1]', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'fingerprint'):
                repository.navigation_surface('sample')


if __name__ == '__main__':
    unittest.main()
