"""Independent source records feed only the first-two-layer holding boundary."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

from holding_fixture import install_holding_resources
from mygi.config import load_settings
from mygi.world.holding import HoldingModel
from mygi.world.holding_surfaces import identity
from mygi.world.surface_tags import SurfaceTag
from mygi.world.holding_data import save_surfaces, read_surfaces


class HoldingDataChecks(unittest.TestCase):
    def test_display_codec_preserves_classes_and_centimetre_error(self):
        surfaces={'stand':np.array([[[1000.123,30.456,-40.789],[1001.125,30.456,-40.789],[1000.123,31.457,-40.789]]]).tolist(),
                  'climb':[], 'swim':np.array([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]]).tolist()}
        with TemporaryDirectory() as directory:
            path=Path(directory)/'holding.npz'
            save_surfaces(path,surfaces,.01)
            decoded=read_surfaces(path)
            self.assertEqual(list(decoded),list(surfaces))
            for mode,triangles in surfaces.items():
                self.assertEqual(len(decoded[mode]),len(triangles))
                if triangles:
                    self.assertLessEqual(np.linalg.norm(np.asarray(decoded[mode])-triangles,axis=-1).max(),.01)
            empty=Path(directory)/'empty.npz'
            save_surfaces(empty,{},.01)
            self.assertEqual(read_surfaces(empty),{})

    def test_original_dimensions_and_active_approximation_stay_separate(self):
        with TemporaryDirectory() as directory:
            root=Path(directory)
            install_holding_resources(root)
            model=HoldingModel.load(root)
            self.assertEqual((model.body.height,model.body.radius),(1.56,.20))
            self.assertEqual((model.body.stand_slope,model.body.climb_overhang),(52.5,125.))
            self.assertEqual((model.body.swim_height_ratio,model.body.stop_swim_height_ratio),(.76,.70))
            source=root/'data/reference/holding-model.json'
            facts=json.loads(source.read_text(encoding='utf-8'))
            self.assertAlmostEqual(facts['body']['radius'],.19125)
            self.assertTrue(model.permissions.climbable(SurfaceTag(20006,'fixture')))
            facts['climb_permission']['tags']=[20007]
            source.write_text(json.dumps(facts),encoding='utf-8')
            selected=HoldingModel.load(root)
            self.assertIsNone(selected.permissions.climbable(SurfaceTag(20006,'fixture')))
            self.assertNotEqual(identity('same geometry',model),identity('same geometry',selected))
            changed=replace(selected,body=replace(selected.body,radius=.3))
            self.assertNotEqual(identity('same geometry',selected),identity('same geometry',changed))

    def test_missing_holding_source_is_not_silently_defaulted(self):
        with TemporaryDirectory() as directory:
            root=Path(directory)
            install_holding_resources(root)
            (root/'data/reference/holding-model.json').unlink()
            with self.assertRaises(FileNotFoundError):HoldingModel.load(root)

    def test_archived_motion_and_jump_curves_remain_independent_data(self):
        reference=load_settings().project/'data/reference'
        jump=json.loads((reference/'jump-heights.json').read_text(encoding='utf-8'))
        self.assertEqual(jump['heights'],dict(walk=.934382,run=1.141884,sprint=1.092850))
        source=jump['source']
        self.assertEqual(hashlib.sha256((load_settings().project/source['file']).read_bytes()).hexdigest(),source['sha256'])
        records=json.loads((reference/'motion-audit/evidence-index.json').read_text(encoding='utf-8'))
        hashes={row['path'].replace('\\','/'):row['sha256'] for row in records['artifacts']}
        curves=list((reference/'motion-audit/ground-swim/root-trajectories').glob('*.decoded.json'))
        self.assertEqual(len(curves),3)
        for path in curves:
            key=path.relative_to(reference/'motion-audit').as_posix()
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),hashes[key])
