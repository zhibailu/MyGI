"""Consumer compilation preserves routes, resources and sealed-world behavior."""
import json
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from mygi.preprocessing.compile import compile_graph
from mygi.navigation.surface.runtime import RuntimeGraph
from mygi.preprocessing.source import SurfaceGraph
from mygi.navigation.surface.query import route
from mygi.world.build_runtime import write_payload
from mygi.surface_app import create_app
from fastapi.testclient import TestClient
import test_surface_layers as fixtures


class SurfaceRuntimeChecks(TestCase):
    setUp = fixtures.SurfaceLayerChecks.setUp
    source = fixtures.SurfaceLayerChecks.source
    build = fixtures.SurfaceLayerChecks.build
    def test_compact_route_is_exact_and_has_no_source_dependency(self):
        source, scene = self.source()
        graph = SurfaceGraph(self.build(source))
        compact = compile_graph(graph, self.root/'runtime', progress=lambda *a,**k:None)
        import shutil
        shutil.rmtree(self.settings.data/'navigation')
        decoded = RuntimeGraph(compact)
        np.testing.assert_array_equal(graph.points, decoded.points)
        expected = route(graph, scene, [.15,0,0], [1.85,0,0])
        actual = route(decoded, scene, [.15,0,0], [1.85,0,0])
        for key in ('status','known_seconds','equivalent_metres','actions','peak_stamina','stored_edge_checks'):
            self.assertEqual(expected[key], actual[key], key)
        self.assertFalse(decoded.seconds.flags.writeable)

    def test_runtime_rejects_unfinished_manifest(self):
        source, _ = self.source()
        graph = SurfaceGraph(self.build(source))
        compact = compile_graph(graph, self.root/'runtime', progress=lambda *a,**k:None)
        path = compact/'manifest.json'
        meta = json.loads(path.read_text(encoding='utf-8')); meta['geometry_ready'] = False
        path.write_text(json.dumps(meta), encoding='utf-8')
        decoded=RuntimeGraph(compact)
        with self.assertRaisesRegex(ValueError,'unfinished offline'):route(decoded,None,[0,0,0],[1,0,0])

    def test_runtime_rejects_changed_geometry_instead_of_using_old_certificate(self):
        source, _ = self.source()
        graph = SurfaceGraph(self.build(source))
        compact = compile_graph(graph, self.root/'runtime', progress=lambda *a,**k:None)
        with (compact/'runtime.npz').open('ab') as stream:stream.write(b'changed')
        with self.assertRaisesRegex(ValueError, 'fingerprint'):RuntimeGraph(compact)

    def test_guidance_quantization_keeps_ground_contact_and_time_resource_scores_exact(self):
        source,scene=self.source()
        graph=SurfaceGraph(self.build(source))
        compact=compile_graph(graph,self.root/'runtime',cell_metres=8,guidance_step=.01,progress=lambda *a,**k:None)
        decoded=RuntimeGraph(compact)
        np.testing.assert_array_equal(graph.points[graph.ground_ids],decoded.points[decoded.ground_ids])
        expected=route(graph,scene,[.15,0,0],[1.85,0,0])
        actual=route(decoded,scene,[.15,0,0],[1.85,0,0])
        self.assertAlmostEqual(expected['known_seconds'],actual['known_seconds'],places=6)
        self.assertEqual(expected['peak_stamina'],actual['peak_stamina'])
        self.assertEqual(actual['stored_edge_checks'],0)

    def test_production_http_assembly_reads_only_compiled_package(self):
        source, _ = self.source()
        graph = SurfaceGraph(self.build(source))
        package = self.root/'runtime'
        compact = compile_graph(graph, package, progress=lambda *a,**k:None)
        manifest = dict(format='navigation-package-v1',default=compact.name,
                        graphs=[compact.name],region='mondstadt',regions=[],blocks={},textures={})
        (package/'manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
        write_payload(package/'region.json.gz',dict(portals=[]))
        config=self.root/'config';config.mkdir()
        (config/'surface-demo.json').write_text(json.dumps(dict(package='runtime')),encoding='utf-8')
        import shutil
        shutil.rmtree(self.settings.data/'navigation')
        frontend=self.root/'frontend';frontend.mkdir()
        (frontend/'surface-demo.html').write_text('isolated runtime fixture',encoding='utf-8')
        settings=replace(self.settings,project=self.root,resources=self.root/'absent-resources',frontend=frontend)
        with patch.object(SurfaceGraph,'__init__',side_effect=AssertionError('source graph read')):
            with TestClient(create_app(settings)) as client:
                self.assertEqual(client.get('/').text,'isolated runtime fixture')
                self.assertEqual(client.get('/api/surface/graphs').json()['default'],compact.name)
                response=client.post('/api/surface/route',json=dict(start=[.15,0,0],goal=[1.85,0,0]))
                self.assertEqual(response.json()['status'],'complete')
                self.assertEqual(response.json()['stored_edge_checks'],0)
                old_id=graph.meta['identity']
                self.assertEqual(client.get('/api/surface/info',params=dict(graph_id=old_id)).json()['identity'],compact.name)
