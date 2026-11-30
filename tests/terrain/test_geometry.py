"""Offline geometry checks against the copied client assets. Never controls game."""

from mygi.config import load_settings
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from mygi.world.heightfield import HeightAtlas, parse_tile
from mygi.world.geometry import ClientGeometryAssets, TriangleScene
from mygi.world.surface_tags import ColliderTagTable
from mygi.world.registry import WorldAreaRegistry

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = load_settings().resources/'client-data/client-mondstadt-city-prefab-01/CAB-2410ecb82ec3bb2bbbc56a7a7aae6dfc/-7579267895759226541.raw'


class ClientGeometryChecks(unittest.TestCase):
    def test_layer_proxies_follow_actual_constant_mesh_and_world_transform(self):
        assets=ClientGeometryAssets([load_settings().resources/'client-data/client-windrise-rocks-01'])
        entries=[(tile,key,name) for tile,es in assets.prefabs['render_proxy'].items()
                 for key,name in es if name.startswith('Layer_')]
        self.assertEqual(len(entries),len(set(entries)))
        tile,key,name=next(e for e in entries if e[2]=='Layer_BigWorld_1_-2_BigStones_3_0_-3_HLOD')
        piece=assets.piece(key,name,tile,'render_proxy')
        self.assertEqual(piece.scene_group,'Constant')
        self.assertEqual(len(piece.faces),4426)
        self.assertGreater(piece.vertices[:,0].min(),1500)
        self.assertLess(piece.vertices[:,0].max(),2060)
        variants=ClientGeometryAssets([load_settings().resources/'client-data/client-windrise-rocks-01'],variants_only=True)
        self.assertFalse(any(n.startswith('Layer_') for es in variants.prefabs['render_proxy'].values() for _,n in es))

    @classmethod
    def setUpClass(cls):
        cls.atlas = HeightAtlas.from_exports([load_settings().resources/'client-data/client-terrain-data-01'])
        cls.windrise = cls.atlas.tiles[(1,-2)]

    def test_world_axes_at_independent_reference(self):
        # Exchanging x/z gives the wrong landscape; this is an independent anchor.
        self.assertLess(abs(self.atlas.ground_y(1934.3658,-1266.3422)-196.139),1.)

    def test_adjacent_windrise_boundary(self):
        a,b = self.atlas.tiles[(1,-3)],self.windrise
        self.assertLessEqual(float(np.max(np.abs(a.heights[:,-1]-b.heights[:,0]))),1024/32767+1e-9)

    def test_reject_truncated_or_false_height_metadata(self):
        raw = bytearray(self.windrise.source.read_bytes())
        count = self.windrise.heights.size
        cursor = (self.windrise.offset+4+count*2+3)&~3
        for _ in range(2):
            size, = struct.unpack_from('<i',raw,cursor)
            cursor += 4+size*4
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts/test-runs') as folder:
            path = Path(folder)/'broken.raw'
            path.write_bytes(raw[:self.windrise.offset+100])
            with self.assertRaises(ValueError):
                parse_tile(path)
            # A square-array marker alone is insufficient: dimensions disagree.
            struct.pack_into('<i',raw,cursor,514)
            path.write_bytes(raw)
            with self.assertRaises(ValueError):
                parse_tile(path)

    def test_no_fabricated_height_outside_coverage(self):
        for x,z in ((float('nan'),0),(0,float('inf'))):
            with self.assertRaises(ValueError):
                self.atlas.ground_y(x,z)
        with self.assertRaises(KeyError):
            self.atlas.ground_y(-100000,-100000)
        # Negative tiles use floor, not truncation toward zero.
        tile = self.atlas.tiles[(1,-2)]
        self.assertEqual(tile.ground_y(1500,-1500),self.atlas.ground_y(1500,-1500))

    def test_collider_reference_and_world_placement(self):
        assets = ClientGeometryAssets([load_settings().resources/'client-data/client-mondstadt-mesh-01'])
        key,name = assets.prefabs['collision'][(2,-1)][0]
        piece = assets.piece(key,name,(2,-1))
        self.assertGreater(len(piece.faces),0)
        self.assertTrue(np.all(np.isfinite(piece.vertices)))
        scene = TriangleScene(load_settings().resources/'geometry/terrain-collision')
        surfaces = scene.columns([[2874.4412,-312.82062]])[0]
        self.assertLess(min(abs(y-267.68185) for y in surfaces),.6)

    def test_parent_transform_city_multiple_levels(self):
        assets = ClientGeometryAssets([load_settings().resources/'client-data/client-mondstadt-city-prefab-01',
                                       load_settings().resources/'client-data/client-mondstadt-city-01'],
                                       frozenset(WorldAreaRegistry.load(REGISTRY).records))
        key = 'cab-9ebf6eac4407bb79b5a8b293583366c2'
        t = assets.transform_for_go(key,4114089983065512995)
        np.testing.assert_allclose(assets.world_matrix(key,t['id'])[:3,3],[2275,263,-783])
        scene = TriangleScene(ROOT/'tests/fixtures/terrain/render-multilevel')
        surfaces = scene.columns([[2263.1843,-749.44464]])[0]
        self.assertGreaterEqual(len(surfaces),4)
        self.assertGreater(max(surfaces)-min(surfaces),40)
        self.assertLess(min(abs(y-273.3383) for y in surfaces),.2)
        # Highest intersection is a different surface; selecting it is incorrect.
        self.assertGreater(abs(max(surfaces)-273.3383),5)

    def test_world_registry_membership_and_fail_closed(self):
        registry = WorldAreaRegistry.load(REGISTRY)
        self.assertEqual(len(registry.records),1019)
        self.assertIn('Area_Mengde_City',registry.records)
        # Explicit registry is required: no special-cased city or dungeon mixing.
        assets = ClientGeometryAssets([load_settings().resources/'client-data/client-mondstadt-city-prefab-01'])
        self.assertFalse(any(name.startswith('Area_') for entries in
                             assets.prefabs['render_proxy'].values() for _,name in entries))
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts/test-runs') as folder:
            path = Path(folder)/'registry.raw'
            raw = REGISTRY.read_bytes()
            for invalid in (raw[:-1],raw+b'\0',raw.replace(b'BigWorldConfig',b'OtherMapConfig',1)):
                path.write_bytes(invalid)
                with self.assertRaises(ValueError):
                    WorldAreaRegistry.load(path)

    def test_conditional_palace_height_and_source_remain_separate(self):
        x,z,reference = -848.0001,417.38782,462.06665
        constant = TriangleScene(load_settings().resources/'geometry/render-proxy')
        self.assertGreater(min(abs(y-reference) for y in constant.columns([[x,z]])[0]),200)
        variants = TriangleScene(load_settings().resources/'geometry/conditional-render-proxy')
        hits = variants.surface_columns([[x,z]])[0]
        closest = min(hits,key=lambda hit:abs(hit.position[1]-reference))
        self.assertLess(abs(closest.position[1]-reference),.2)
        self.assertEqual(closest.activation,'unresolved_scene_variant')
        self.assertEqual(closest.kind,'render_proxy')
        self.assertIn('JadeChamber',closest.geometry_name)

    def test_hlod_groups_do_not_mix_separate_scenes(self):
        assets = ClientGeometryAssets([],frozenset(('Area_QYG_City',)))
        self.assertEqual(assets.render_group('Area_QYG_City_JadeChamber_Routine_HLOD_Lod0'),'JadeChamber_Routine')
        self.assertIsNone(assets.render_group('Area_QYG_CityOther_Constant_HLOD_Lod0'))
        self.assertIsNone(assets.render_group('Dungeon_QYG_City_Constant_HLOD_Lod0'))

    def test_finite_segment_collision_and_source(self):
        scene = TriangleScene(load_settings().resources/'geometry/terrain-collision')
        a,b = [2874.4412,277.68185,-312.82062],[2874.4412,257.68185,-312.82062]
        hits = scene.segments([a],[b])[0]
        self.assertEqual(len(hits),1)
        hit = hits[0]
        self.assertEqual(hit.kind,'collision')
        self.assertAlmostEqual(hit.position[1],267.1569471875,places=5)
        self.assertGreater(hit.normal[1],.99)
        self.assertAlmostEqual(np.linalg.norm(hit.normal),1.)
        self.assertAlmostEqual(hit.distance,a[1]-hit.position[1])
        reverse = scene.segments([b],[a])[0]
        np.testing.assert_allclose(reverse[0].position,hit.position)
        # Infinite rays would hit a surface below this finite segment.
        self.assertEqual(scene.segments([a],[[a[0],268.,a[2]]]),[[]])
        proxy = TriangleScene(ROOT/'tests/fixtures/terrain/render-multilevel').segments([a],[b])[0]
        self.assertEqual(proxy[0].kind,'render_proxy')
        self.assertGreater(abs(proxy[0].position[1]-hit.position[1]),1.)

    def test_segment_reject_invalid_inputs_and_preserve_layers(self):
        scene = TriangleScene(ROOT/'tests/fixtures/terrain/render-multilevel')
        for start,end in (([0,0,0],[0,0,0]),([float('nan'),0,0],[1,0,0])):
            with self.assertRaises(ValueError):
                scene.segments([start],[end])
        with self.assertRaises(ValueError):
            scene.segments([[0,0,0]],[[1,0,0],[2,0,0]])
        x,z = 2263.1843,-749.44464
        hits = scene.segments([[x,285,z]],[[x,215,z]])[0]
        self.assertGreaterEqual(len(hits),4)
        self.assertEqual([h.distance for h in hits],sorted(h.distance for h in hits))
        self.assertLess(min(abs(h.position[1]-273.3383) for h in hits),.2)

    def test_source_tables_are_reused_within_their_scene(self):
        directory=ROOT/'tests/fixtures/terrain/render-multilevel'
        scene=TriangleScene(directory)
        a,b=[[2263.1843,285.,-749.44464]],[[2263.1843,215.,-749.44464]]
        with patch('mygi.world.geometry.ColliderTagTable',wraps=ColliderTagTable) as table:
            hits=scene.segments(a,b)
            built=table.call_count
            self.assertGreater(built,0)
            self.assertEqual(scene.segments(a,b),hits)
            self.assertEqual(table.call_count,built)
            other=TriangleScene(directory)
            self.assertEqual(other.segments(a,b),hits)
            self.assertEqual(table.call_count,2*built)


if __name__=='__main__':
    unittest.main(verbosity=2)
