"""Production HTTP composition with no Windows session or game input."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import hashlib
import json
from unittest.mock import Mock, PropertyMock, patch
from fastapi.testclient import TestClient
import numpy as np
import trimesh

from mygi.app import create_app
from planning_fixture import install_planning_resources
from mygi.config import Settings, load_settings
from mygi.navigation.ground import build_region
from mygi.world.geometry import GeometryRegion


class AppChecks(unittest.TestCase):
    def test_offline_climb_preparation_uses_production_planner_without_game(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            install_planning_resources(root)
            app=create_app(replace(load_settings(),project=root,runs=root/'records'))
            app.state.manager.session_factory=Mock(side_effect=AssertionError('Acquired game'))
            self.assertIs(app.state.preparation.planner,app.state.planner)
            with TestClient(app) as client, patch.object(app.state.planner,'prepare_climbs',
                    return_value=dict(completed=False,valid_connections=4)) as prepare:
                url='/api/maps/preparation/prepare-climbs?scene_id=fixture&seconds=2'
                self.assertEqual(client.post(url).status_code,403)
                headers={'x-mygi-token':client.get('/api/session').json()['token']}
                response=client.post(url,headers=headers)
                self.assertEqual(response.status_code,200,response.text)
                app.state.preparation.thread.join(5)
                state=client.get('/api/maps/preparation').json()
                self.assertEqual(state['status'],'succeeded')
                self.assertFalse(state['completed'])
                self.assertEqual(prepare.call_args.args,('fixture',2.))
                self.assertEqual(client.post(url.replace('seconds=2','seconds=0'),headers=headers).status_code,400)
                app.state.manager.session_factory.assert_not_called()

    def test_retired_scene_inputs_are_not_available_to_any_production_endpoint(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'config').mkdir()
            (root/'config/scenes.toml').write_text('[scenes]\n', encoding='utf-8')
            (root/'scenarios').mkdir()
            install_planning_resources(root)
            app = create_app(replace(load_settings(), project=root, runs=root/'runs'))
            app.state.manager.session_factory = Mock(side_effect=AssertionError('Acquired game'))
            with TestClient(app) as client:
                headers = {'x-mygi-token': client.get('/api/session').json()['token']}
                self.assertEqual(client.get('/api/scenes').json(), [])
                self.assertEqual(client.get('/api/scenarios').json(), [])
                for scene_id in ('city-regression', 'springvale-wide', 'windrise-body', 'windrise-plan'):
                    self.assertEqual(client.get(f'/api/scenes/{scene_id}/mesh').status_code, 404)
                    self.assertEqual(client.post('/api/routes', headers=headers, json=dict(
                        scene_id=scene_id, start=[0, 0, 0], goal=[1, 0, 1])).status_code, 404)
                    self.assertEqual(client.post('/api/navigate', headers=headers, json=dict(
                        owner='test-owner', command='test-command', scene_id=scene_id,
                        goal=[1, 0, 1], reference_y=0)).status_code, 422)
                app.state.manager.session_factory.assert_not_called()

    def test_local_session_route_preview_and_unqualified_scene_gate(self):
        with TemporaryDirectory() as tmp:
            # Build an isolated geometry fixture; production data is never registered here.
            installed = load_settings()
            self.enterContext(patch.object(Settings, 'dotnet', new_callable=PropertyMock, return_value=installed.dotnet))
            self.enterContext(patch.object(Settings, 'nav_probe', new_callable=PropertyMock, return_value=installed.nav_probe))
            root = Path(tmp)
            (root/'config').mkdir()
            (root/'config/scenes.toml').write_text('[scenes.navigation-fixture]\npackage = "navigation-fixture"\n', encoding='utf-8')
            (root/'scenarios').mkdir()
            settings = replace(load_settings(), project=root, resources=root/'resources', runs=root/'runs')
            mesh = trimesh.creation.box([20, .2, 20])
            mesh.apply_translation([0, -.1, 0])
            region = GeometryRegion(mesh.vertices, mesh.faces, np.array([[-11, -2, -11], [11, 4, 11]]),
                                    'collision', ('isolated-contract-fixture',), 'test_fixture')
            build_region(region, settings.resources/'navigation/navigation-fixture', settings=load_settings())
            nav_dir=settings.resources/'navigation/navigation-fixture'
            package=settings.resources/'scenes/navigation-fixture'
            package.mkdir(parents=True)
            build=json.loads((nav_dir/'build.json').read_text(encoding='utf-8'))
            scene_identity='isolated-scene-fixture'
            build['scene_geometry_sha256']=scene_identity
            (nav_dir/'build.json').write_text(json.dumps(build),encoding='utf-8')
            metadata_sha=hashlib.sha256((nav_dir/'build.json').read_bytes()).hexdigest()
            (package/'scene.json').write_text(json.dumps(dict(schema=1,id='navigation-fixture',
                title='isolated fixture',geometry_sha256=scene_identity,bounds=build['bounds'],
                kind='test_fixture',sources=['isolated-contract-fixture'],scene_complete=False,
                execution_blockers=[],summary={},meshes={},chunks={},issues=[],
                navigation=dict(directory='navigation-fixture',metadata_sha256=metadata_sha,
                    geometry_sha256=build['geometry_sha256'],scene_geometry_sha256=scene_identity))),encoding='utf-8')
            install_planning_resources(root)
            app=create_app(settings)
            app.state.manager.session_factory=Mock(side_effect=AssertionError('Offline API acquired game'))
            with TestClient(app) as client:
                token=client.get('/api/session').json()['token']
                self.assertEqual(client.post('/api/observe',json={}).status_code,403)
                headers={'x-mygi-token':token}
                bad={**headers,'origin':'http://other-site.test'}
                self.assertEqual(client.post('/api/observe',json={},headers=bad).status_code,403)
                scenes=client.get('/api/scenes').json()
                self.assertTrue(all(scene['execution_blockers'] for scene in scenes))
                result=client.post('/api/routes',headers=headers,json=dict(scene_id='navigation-fixture',
                    start=[-6, 0, -6],goal=[6, 0, 6]))
                self.assertEqual(result.status_code,200,result.text)
                route=result.json()
                self.assertEqual(route['route']['status'],'complete')
                self.assertGreater(route['route']['length'],16)
                self.assertEqual(route['scene']['geometry_sha256'],scenes[0]['geometry_sha256'])
                blocked=client.post('/api/navigate',headers=headers,json=dict(owner='test-owner',command='test-command',
                    plan_id=route['id']))
                self.assertEqual(blocked.status_code,400)
                self.assertEqual(client.get('/api/runs').json(),[])
                self.assertEqual(client.get('/api/status').json()['status'],'idle')
                app.state.manager.session_factory.assert_not_called()


if __name__=='__main__': unittest.main()
