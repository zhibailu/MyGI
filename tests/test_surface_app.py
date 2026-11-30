"""Completed graph discovery and per-request world/graph ownership."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
import trimesh

from mygi.config import load_settings
from mygi.navigation.surface.catalog import SurfaceCatalog
from mygi.surface_app import create_app
from mygi.preprocessing.source import SurfaceGraph
from mygi.preprocessing.compile import compile_graph
from mygi.world.build_runtime import write_payload


class SurfaceAppChecks(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.settings = replace(load_settings(), project=self.root, data=self.root/'data')
        (self.root/'config').mkdir()
        self.package=self.root/'runtime';self.package.mkdir()
        self.first = self.graph('1_1', 'first', 0)
        self.second = self.graph('2_2', 'second', 100)
        self.manifest=self.package/'manifest.json'
        self.manifest.write_text(json.dumps(dict(format='navigation-package-v1',default=self.first.name,
            graphs=[p.relative_to(self.package).as_posix() for p in (self.first,self.second)],
            region='mondstadt',regions=[],blocks={},textures={})),encoding='utf-8')
        write_payload(self.package/'region.json.gz',dict(portals=[]))
        self.config = self.root/'config/surface-demo.json'
        self.config.write_text(json.dumps(dict(package='runtime')), encoding='utf-8')

    def graph(self, selection, identity, offset, complete=True):
        directory = self.settings.data/'navigation/surface-graphs'/selection/identity
        directory.mkdir(parents=True)
        points = np.array([[0.,0,0],[1,0,0]])+[offset,0,0]
        triangles = points[:,None,:]+np.array([[-.2,0,-.2],[.2,0,-.2],[0,0,.2]])
        np.savez_compressed(directory/'graph.npz', points=points, triangles=triangles,
                            modes=np.zeros(2, dtype=np.uint8), edges=[[0,1],[1,0]], kinds=[0,0], seconds=[1.,1.],
                            paths=[points,points[::-1]],unknown=[0,0])
        mesh = trimesh.creation.box([4,.1,4]);mesh.apply_translation([offset,-.05,0])
        np.savez_compressed(directory/'world.npz', vertices=mesh.vertices, faces=mesh.faces)
        index=dict(kind='collision',tiles=[dict(file='source',bounds=mesh.bounds.tolist(),
                   pieces=[dict(name='fixture',triangles=len(mesh.faces))])])
        (directory/'world-index.json').write_text(json.dumps(index), encoding='utf-8')
        meta = dict(identity=identity, selection=selection, bounds=mesh.bounds.tolist())
        if complete:meta['air_seconds'] = 0
        (directory/'manifest.json').write_text(json.dumps(meta), encoding='utf-8')
        return compile_graph(SurfaceGraph(directory),self.package/selection) if complete else directory

    def test_catalog_excludes_partial_and_keeps_configured_default_version(self):
        self.graph('1_1', 'newer-version', 5)
        self.graph('3_3', 'unfinished', 200, complete=False)
        catalog = SurfaceCatalog(self.settings)
        self.assertEqual([entry.meta['source_identity'] for entry in catalog.entries()], ['first','second'])
        self.assertEqual(catalog.entry().directory, self.first)
        with self.assertRaises(FileNotFoundError):catalog.entry('../second')

    def test_query_context_switches_world_and_does_not_change_default(self):
        catalog = SurfaceCatalog(self.settings)
        with catalog.open('first') as first:
            self.assertEqual(first[0].directory, self.first)
        with catalog.open('first') as again:self.assertIs(again, first)
        with catalog.open('second') as second:
            self.assertEqual(second[0].directory, self.second)
            self.assertAlmostEqual(second[1].loaded['source'].bounds[0,0], 98.)
            self.assertIsNot(second, first)
        with self.assertRaises(FileNotFoundError):
            with catalog.open('missing'):pass
        self.assertIs(catalog.loaded, second)
        self.assertEqual(catalog.entry().directory, self.first)

    def test_default_can_be_a_later_catalogue_entry(self):
        manifest=json.loads(self.manifest.read_text(encoding='utf-8'));manifest['default']=self.second.name
        self.manifest.write_text(json.dumps(manifest),encoding='utf-8')
        self.assertEqual(SurfaceCatalog(self.settings).entry().directory,self.second)

    def test_http_requests_use_explicit_graph_and_preserve_selection_file(self):
        before = self.config.read_bytes()
        with patch('mygi.world.regions.RegionalScenes',side_effect=AssertionError('preparation reader used')):
            app = create_app(self.settings)
            views=[]
            def result(graph, scene, start, goal, *, view=None):
                views.append(view)
                return dict(identity=graph.meta['source_identity'], minimum_x=float(scene.loaded['source'].bounds[0,0]))
            with TestClient(app) as client, patch('mygi.surface_app.route', side_effect=result):
                self.assertEqual(client.get('/api/surface/graphs').json()['default'], self.first.name)
                self.assertEqual(client.get('/api/surface/info?graph_id=second').json()['selection'], '2_2')
                pair = client.get('/api/surface/random?graph_id=second').json()
                self.assertGreaterEqual(pair['start'][0], 100)
                response = client.post('/api/surface/route?graph_id=second', json=dict(start=[100,0,0],goal=[101,0,0]))
                self.assertEqual(response.json(), dict(identity='second', minimum_x=98.))
                response = client.post('/api/surface/route', json=dict(start=[0,0,0],goal=[1,0,0]))
                self.assertEqual(response.json()['identity'], 'first')
                self.assertEqual(views,[None,None])
                response=client.post('/api/surface/route',json=dict(start=[0,0,0],goal=[1,0,0],
                    policy=dict(movements={'walk':dict(factor=0)})))
                self.assertEqual(response.status_code,200)
                np.testing.assert_array_equal(views[-1].seconds,[0.,0.])
                self.assertEqual(views[-1].graph_identity,self.first.name)
                response=client.post('/api/surface/route',json=dict(start=[0,0,0],goal=[1,0,0],
                    policy=dict(movements={'swim_dash':dict(factor=1)})))
                self.assertEqual(response.status_code,400)
                self.assertEqual(client.get('/api/surface/info?graph_id=missing').status_code, 404)
                self.assertEqual(client.get('/api/surface/random?graph_id=missing').status_code, 404)
        self.assertEqual(self.config.read_bytes(), before)
