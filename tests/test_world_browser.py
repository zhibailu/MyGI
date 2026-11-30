from mygi.world.holding import HoldingModel
"""Regional display contracts: original assets, gaps and no game acquisition."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, PropertyMock, patch

from fastapi.testclient import TestClient
from mygi.app import create_app
from planning_fixture import install_planning_resources
from holding_fixture import install_holding_resources
from mygi.config import load_settings


class WorldBrowserChecks(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.facts=self.root/'resources/world-facts/fixture'
        self.package=self.facts/'source'
        self.layer=self.facts/'ground'
        for directory in (self.package,self.layer,self.root/'config',self.root/'data'):
            directory.mkdir(parents=True,exist_ok=True)
        (self.root/'config/preprocessing.toml').write_text(
            '[sources]\nfacts="world-facts/fixture"\n',encoding='utf-8')
        (self.root/'config/scenes.toml').write_text('[scenes]\n',encoding='utf-8')
        bounds=[[0,-2,0],[128,20,128]]
        mesh=struct.pack('<iii9f3I',0x314e4947,3,1,0,0,0,1,0,0,0,0,1,0,1,2)
        for path in (self.package/'mesh.bin',self.layer/'input.meshbin'):
            path.write_bytes(mesh)
        digest=hashlib.sha256(mesh).hexdigest()
        objects=[dict(id=name,mesh='m',layer='render',name=name,bounds=box)
                 for name,box in [('inside',bounds),('outside',[[200,0,200],[210,2,210]])]]
        self.write(self.package/'objects.json',dict(objects=objects))
        self.write(self.package/'scene.json',dict(geometry_sha256='original',bounds=bounds,
            object_table=dict(file='objects.json',sha256=self.sha(self.package/'objects.json')),
            meshes=dict(m=dict(file='mesh.bin',sha256=digest,triangles=1)),issues=[]))
        (self.layer/'navmesh.bin').write_bytes(b'fixture-native')
        native=self.sha(self.layer/'navmesh.bin')
        self.write(self.layer/'build.json',dict(navmesh_sha256=native,geometry_sha256=digest,profile={}))
        self.write(self.layer/'polygons.json',dict(polygons=[]))
        self.write(self.facts/'geometry.json',dict(packages=[dict(directory=str(self.package),
            geometry_sha256='original')],source_inventory=dict(anchors=[dict(id=44)])))
        self.write(self.facts/'ground.json',dict(source_fingerprint='fixture',scope=dict(block_size=128),
            blocks=[dict(key='0_0',cell=[0,0],core=bounds,bounds=bounds,status='built_candidate',
                         layers=dict(ground=dict(directory=str(self.layer),sha256=native,polygons=1))),
                    dict(key='1_0',cell=[1,0],core=bounds,bounds=bounds,status='blocked',
                         reason='missing_source_sector',layers={})],
            seams=[dict(blocks=['0_0','1_0'],status='no_portal',portals=[])],
            limitations=[],navigation_coverage_complete=False))
        # Display terrain now comes from independent native sources, never from
        # an old navigation input that mixes terrain and disabled colliders.
        import numpy as np
        from mygi.world.heightfield import HeightAtlas, HeightTile
        HeightAtlas([HeightTile('fixture',(0,0),(512.,1.,512.),np.zeros((3,3)),
            self.package/'mesh.bin',0,'fixture',(),0.)]).save(
                self.root/'resources/world-heightfields',{})
        terrain=self.root/'resources/geometry/terrain-collision'
        terrain.mkdir(parents=True)
        self.write(terrain/'index.json',dict(kind='collision',tiles=[]))
        self.write(self.root/'data/teleports.json',dict(data=[dict(mapName='Teyvat',points=[
            dict(id=44,name='fixture',country='Mondstadt',type='TeleportWaypoint',
                 position=[140,0,0],tranPosition=[4,3,5],areas=[])])]))
        settings=replace(load_settings(),preparation=None,project=self.root,resources=self.root/'resources',
                         data=self.root/'data',runs=self.root/'records',state=self.root/'state')
        self.settings=settings
        install_planning_resources(self.root)
        install_holding_resources(self.root)
        self.app=create_app(settings)
        self.app.state.manager.session_factory=Mock(side_effect=AssertionError('Acquired game'))
        self.client=self.enterContext(TestClient(self.app))

    def write(self,path,value):
        path.write_text(json.dumps(value),encoding='utf-8')

    def sha(self,path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def test_inventory_uses_arrival_and_reports_missing_layers(self):
        self.assertEqual(self.client.get('/api/world/regions').json()[0]['id'],'mondstadt')
        index=self.client.get('/api/world/mondstadt').json()
        self.assertEqual(index['counts'],dict(built_candidate=1,blocked=1))
        self.assertEqual(index['portals'][0]['xyz'],[4,3,5])
        self.assertEqual(index['portals'][0]['block'],'0_0')
        self.assertFalse(index['routing_ready'])
        self.assertEqual(index['capabilities']['climb'],'not_built')
        self.app.state.manager.session_factory.assert_not_called()

    def test_empty_ground_result_needs_no_native_mesh(self):
        build=json.loads((self.layer/'build.json').read_text(encoding='utf-8'))
        build.update(navmesh_sha256=None,polygons=0)
        self.write(self.layer/'build.json',build)
        ground=json.loads((self.facts/'ground.json').read_text(encoding='utf-8'))
        ground['blocks'][0]['layers']['ground'].update(sha256=None,polygons=0)
        self.write(self.facts/'ground.json',ground)
        self.write(self.layer/'polygons.json',[])
        (self.layer/'navmesh.bin').unlink()
        response=self.client.get('/api/world/mondstadt/blocks/0_0/navigation-surface')
        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual(response.json(),[])
        self.write(self.layer/'polygons.json',[{'unexpected':'polygon'}])
        from mygi.world.regions import RegionalScenes
        with self.assertRaisesRegex(ValueError,'empty polygon result'):
            RegionalScenes(self.settings).navigation_polygons('mondstadt','0_0')

    def test_nonempty_ground_result_still_requires_native_mesh(self):
        from mygi.world.regions import RegionalScenes
        (self.layer/'navmesh.bin').unlink()
        with self.assertRaises(FileNotFoundError):
            RegionalScenes(self.settings).navigation_polygons('mondstadt','0_0')

    def test_relocated_package_and_ground_keep_source_manifest_identity(self):
        import shutil
        from mygi.world.regions import RegionalScenes
        # Use the same fixture settings, with an explicit registry for the moved directories.
        settings=replace(load_settings(),preparation=None,project=self.root,resources=self.root/'resources',
                         data=self.root/'data',state=self.root/'state')
        scenes=RegionalScenes(settings);fingerprint=scenes.display_fingerprint('mondstadt')
        new_source=self.facts/'relocated-source';new_layer=self.facts/'relocated-ground'
        shutil.move(str(self.package),new_source);shutil.move(str(self.layer),new_layer)
        (self.root/'docs').mkdir()
        self.write(self.root/'docs/resource-locations.json',{
            str(self.package):new_source.relative_to(settings.resources).as_posix(),
            str(self.layer):new_layer.relative_to(settings.resources).as_posix()})
        self.assertEqual(scenes.display_fingerprint('mondstadt'),fingerprint)
        self.assertEqual(scenes.layer_directory('mondstadt','0_0')[0],new_layer)
        self.assertEqual(scenes.display_window('mondstadt','0_0')[1][0]['id'],'p0-inside')

    def test_display_sidecar_is_shared_by_block_and_window_routes_without_game(self):
        root=self.root/'resources/world-display/mondstadt-01'
        (root/'textures').mkdir(parents=True)
        table=self.package/'objects.json'
        data=json.loads(table.read_text(encoding='utf-8'))
        data['objects'][0]['source']=dict(component=['CAB-fixture','1234567890123456789'])
        self.write(table,data)
        doc=json.loads((self.package/'scene.json').read_text(encoding='utf-8'))
        doc['object_table']['sha256']=self.sha(table)
        self.write(self.package/'scene.json',doc)
        raw=b'fixture-texture';digest=hashlib.sha256(raw).hexdigest()
        (root/'textures'/f'{digest}.png').write_bytes(raw)
        self.write(root/'manifest.json',dict(schema=1,
            components={'cab-fixture:1234567890123456789':dict(visibility=dict(
                serialized_visible=True,renderer_enabled=True,runtime_activation='unknown'),
                preview=dict(material='m',texture=digest))},
            meshes={doc['meshes']['m']['sha256']:dict(uv=[0,0,1,0,0,1],submeshes=[{}])},
            textures={'source':dict(sha256=digest)}))
        for kind in ['blocks','windows']:
            base=f'/api/world/mondstadt/{kind}/0_0'
            response=self.client.get(base+'/display')
            self.assertEqual(response.status_code,200,response.text)
            self.assertEqual(response.json()['coverage']['textured'],1)
            texture=self.client.get(base+'/display-textures/'+digest)
            self.assertEqual(texture.content,raw)
            self.assertEqual(texture.headers['content-type'],'image/png')
        self.app.state.manager.session_factory.assert_not_called()

    def test_regional_route_composes_native_blocks_from_teleport_without_game(self):
        import numpy as np
        import trimesh
        from mygi.config import Settings
        from mygi.world.geometry import GeometryRegion
        from mygi.navigation.ground import build_region
        installed=load_settings()
        for name in ('dotnet','nav_probe'):
            self.enterContext(patch.object(Settings,name,new_callable=PropertyMock,return_value=getattr(installed,name)))
        mesh=trimesh.creation.box([400,.2,40]);mesh.apply_translation([190,-.1,10])
        blocks=[]
        for x in range(3):
            bounds=np.array([[128*x-4,-2,-4],[128*(x+1)+4,20,132]])
            directory=self.facts/f'native-{x}'
            geometry=GeometryRegion(mesh.vertices,mesh.faces,bounds,'collision',('fixture',),'test_fixture')
            build=build_region(geometry,directory,settings=installed)
            blocks.append(dict(key=f'{x}_0',cell=[x,0],core=[[128*x,-2,0],[128*(x+1),20,128]],
                bounds=bounds.tolist(),status='built_candidate',layers=dict(ground=dict(
                    directory=str(directory),sha256=build['navmesh_sha256'],polygons=build['polygons']))))
        seams=[dict(blocks=[f'{x}_0',f'{x+1}_0'],axis=0,value=(x+1)*128,
                    status='connected',portals=[dict(xyz=[(x+1)*128,.1,5],interval=[4,6])]) for x in range(2)]
        self.write(self.facts/'ground.json',dict(source_fingerprint='three-native-blocks',scope=dict(block_size=128),
            blocks=blocks,seams=seams,limitations=[],navigation_coverage_complete=False))
        self.write(self.root/'data/teleports.json',dict(data=[dict(mapName='Teyvat',points=[dict(
            id=44,name='fixture',country='Mondstadt',type='TeleportWaypoint',position=[100,0,100],
            tranPosition=[4,1.5,5],areas=[])])]))
        headers={'x-mygi-token':self.client.get('/api/session').json()['token']}
        prepared=self.client.post('/api/maps/preparation/index-region',headers=headers)
        self.assertEqual(prepared.status_code,200,prepared.text)
        self.app.state.preparation.thread.join(10)
        self.assertEqual(self.app.state.preparation.snapshot()['status'],'succeeded')
        result=self.client.post('/api/world/mondstadt/routes',headers=headers,json=dict(goal=[350,.1,5]))
        self.assertEqual(result.status_code,200,result.text)
        plan=result.json()
        self.assertEqual(plan['origin']['xyz'],[4,1.5,5])
        self.assertLess(abs(plan['route']['segments'][0]['points'][0][1]),.2)
        self.assertEqual(plan['route']['status'],'complete')
        self.assertEqual(plan['blocks'],['0_0','1_0','2_0'])
        self.assertAlmostEqual(plan['route']['length'],346,delta=.2)
        self.assertTrue(plan['execution_blockers'])
        from mygi.tasks.navigate import NavigateRequest
        bound=self.app.state.planner.get(plan['id'])
        self.assertEqual(len(bound.segment_scenes),len(bound.route.segments))
        self.assertTrue(all(s.kind=='continuous_world_model' for s in bound.segment_scenes))
        self.assertTrue(all(tuple(s.sources)==('0_0','1_0','2_0') for s in bound.segment_scenes))
        self.app.state.manager.task.validate(NavigateRequest(bound,verify_scene=True))
        manual=self.client.post('/api/world/mondstadt/routes',headers=headers,
                               json=dict(goal=[350,.1,5],portal_id=44))
        self.assertEqual(manual.status_code,200,manual.text)
        self.assertEqual(manual.json()['route']['status'],'complete')
        teleports=self.root/'data/teleports.json'
        data=json.loads(teleports.read_text(encoding='utf-8'))
        data['data'][0]['points'][0]['tranPosition'][1]=20
        self.write(teleports,data)
        rejected=self.client.post('/api/world/mondstadt/routes',headers=headers,
                                 json=dict(goal=[350,.1,5],portal_id=44))
        self.assertEqual(rejected.status_code,400,rejected.text)
        self.assertIn('44',rejected.json()['detail'])
        self.assertIn('endpoint_not_on_surface',rejected.json()['detail'])
        base='/api/world/mondstadt/windows/0_0~1_0~2_0'
        ref=self.client.get(base).json()
        self.assertEqual(ref['summary']['chunks'],1)
        doc=self.client.get(base+'/document').json()
        self.assertEqual(len(doc['coverage']),3)
        rows=self.client.get(base+'/chunks/window').json()['objects']
        self.assertEqual(sum(o['id']=='p0-inside' for o in rows),1)
        self.assertEqual(sum(o['layer']=='terrain' for o in rows),3)
        self.assertIsInstance(self.client.get(base+'/navigation-surface').json(),list)
        self.app.state.manager.session_factory.assert_not_called()

    def test_offline_motion_facts_connect_regional_blocks_after_owner_restart(self):
        import numpy as np
        import trimesh
        from mygi.config import Settings
        from mygi.world.geometry import GeometryRegion
        from mygi.navigation.ground import build_region
        from mygi.navigation.regional import RegionalRouter
        from mygi.navigation.planner import Planner
        from mygi.world.regions import RegionalScenes
        from mygi.world.scenes import SceneRepository
        installed=load_settings()
        for name in ('dotnet','nav_probe'):
            self.enterContext(patch.object(Settings,name,new_callable=PropertyMock,return_value=getattr(installed,name)))
        floor=trimesh.creation.box([136,.2,12]);floor.apply_translation([58,-.1,6])
        upper=trimesh.creation.box([140,4,12]);upper.apply_translation([196,2,6])
        mesh=trimesh.util.concatenate([floor,upper])
        blocks=[]
        for x in range(2):
            bounds=np.array([[128*x-4,-2,-4],[128*(x+1)+4,12,132]])
            directory=self.facts/f'motion-{x}'
            build=build_region(GeometryRegion(mesh.vertices,mesh.faces,bounds,'collision',('step',),
                               'test_fixture'),directory,settings=installed)
            blocks.append(dict(key=f'{x}_0',cell=[x,0],core=[[128*x,-2,0],[128*(x+1),12,128]],
                bounds=bounds.tolist(),status='built_candidate',layers=dict(ground=dict(
                    directory=str(directory),sha256=build['navmesh_sha256'],polygons=build['polygons']))))
        self.write(self.facts/'ground.json',dict(source_fingerprint='motion',scope=dict(block_size=128),blocks=blocks,
            seams=[dict(blocks=['0_0','1_0'],axis=0,status='connected',portals=[dict(xyz=[128,4.1,6])])],
            limitations=[],navigation_coverage_complete=False))
        settings=self.app.state.planner.settings
        cold=Planner(settings,SceneRepository(settings))
        report=cold.prepare_actions('mondstadt-block-0_0',10.,check=lambda:None,progress=lambda **kw:None)
        self.assertGreater(report['connections']['climb'],0,report)
        # Neither destination nor task origin was passed to preparation. A fresh
        # owner must consume those facts, not rediscover a hand-picked climb.
        planner=Planner(settings,SceneRepository(settings))
        router=RegionalRouter(settings,RegionalScenes(settings),planner)
        self.addCleanup(router.close)
        with patch.object(planner,'prepare_actions',side_effect=AssertionError('Unexpected rebake')):
            result=router.plan('mondstadt',(145,4.1,6),44)
        self.assertEqual(result['route']['status'],'conditional',result)
        self.assertIn('climb',[a['mode'] for a in result['route']['segments']])
        self.assertEqual(result['blocks'],['0_0','1_0'])
        self.assertEqual(result['route']['search']['modes'],['walk','climb','drop','glide'])
        bound=planner.get(result['id'])
        self.assertEqual(len(bound.segment_scenes),len(bound.route.segments))
        self.app.state.manager.session_factory.assert_not_called()

    def test_window_keeps_original_assets_and_excludes_outside_objects(self):
        base='/api/world/mondstadt/blocks/0_0'
        self.assertEqual(self.client.get(base).status_code,200)
        objects=self.client.get(base+'/chunks/window').json()['objects']
        self.assertEqual([o['id'] for o in objects],['p0-inside','native-heightfield'])
        self.assertEqual(self.client.get(base+'/meshes/p0-m').content,(self.package/'mesh.bin').read_bytes())
        self.assertEqual(self.client.get(base+'/navigation-surface').json(),dict(polygons=[]))
        self.assertEqual(self.client.get(base+'/meshes/unknown').status_code,404)
        self.assertEqual(self.client.get(base+'/chunks/unknown').status_code,404)
        self.assertIsNone(self.client.get('/api/world/mondstadt/blocks/1_0').json()['ref'])
        self.assertEqual(self.client.get('/api/world/mondstadt/blocks/unknown').status_code,404)
        self.app.state.manager.session_factory.assert_not_called()

    def test_changed_mesh_is_rejected(self):
        (self.package/'mesh.bin').write_bytes(b'changed')
        response=self.client.get('/api/world/mondstadt/blocks/0_0/meshes/p0-m')
        self.assertEqual(response.status_code,400,response.text)

    def test_holding_layer_reports_missing_and_rejects_stale_sources(self):
        from mygi.world.holding_surfaces import publish
        from mygi.world.regions import RegionalScenes
        settings=self.app.state.planner.settings
        scenes=RegionalScenes(settings)
        base='/api/world/mondstadt/blocks/0_0/holding-surfaces'
        self.assertEqual(self.client.get(base).json()['missing'],['0_0'])
        result=dict(surfaces=dict(stand=[[[0,0,0],[1,0,0],[0,0,1]]],climb=[],float=[],shallow=[]),
                    counts=dict(stand=1))
        publish(settings,'mondstadt','0_0',result,scenes.display_fingerprint('mondstadt'),model=HoldingModel.load(settings.project))
        loaded=self.client.get(base).json()
        self.assertEqual(loaded['missing'],[])
        self.assertEqual(loaded['surfaces'],result['surfaces'])
        self.assertEqual(self.client.get('/api/scenes/mondstadt-block-0_0/holding-surfaces').json(),loaded)
        geometry=self.facts/'geometry.json'
        data=json.loads(geometry.read_text(encoding='utf-8'));data['revision']='new source'
        self.write(geometry,data)
        self.assertEqual(self.client.get(base).json()['missing'],['0_0'])

    def test_source_path_cannot_escape_configured_root(self):
        source=self.facts/'geometry.json'
        data=json.loads(source.read_text(encoding='utf-8'))
        data['packages'][0]['directory']=str(self.root/'outside')
        self.write(source,data)
        response=self.client.get('/api/world/mondstadt/blocks/0_0/document')
        self.assertEqual(response.status_code,400,response.text)

    def test_missing_configuration_has_no_regions(self):
        (self.root/'config/preprocessing.toml').unlink()
        self.assertEqual(self.client.get('/api/world/regions').json(),[])

    def test_regional_input_uses_existing_scene_apis_and_native_source(self):
        scene='mondstadt-block-0_0'
        refs=self.client.get('/api/scenes').json()
        self.assertEqual([r['id'] for r in refs],[scene])
        self.assertTrue(refs[0]['execution_blockers'])
        base='/api/scenes/'+scene
        self.assertEqual(self.client.get(base+'/document').json()['id'],scene)
        self.assertEqual(len(self.client.get(base+'/chunks/window').json()['objects']),2)
        self.assertEqual(self.client.get(base+'/origins').json()[0]['xyz'],[4,3,5])
        self.assertEqual(self.client.get(base+'/mesh').content,(self.layer/'input.meshbin').read_bytes())
        self.assertEqual(self.app.state.scenes.directory(scene),self.layer.resolve())
        self.assertEqual(self.client.get('/api/scenes/mondstadt-block-1_0/mesh').status_code,400)
        self.app.state.manager.session_factory.assert_not_called()

    def test_regional_route_is_planned_and_validated_by_production_executor_without_game(self):
        import numpy as np
        import trimesh
        from mygi.world.geometry import GeometryRegion
        from mygi.navigation.ground import build_region
        from mygi.config import Settings
        installed=load_settings()
        for name in ('dotnet','nav_probe'):
            self.enterContext(patch.object(Settings,name,new_callable=PropertyMock,return_value=getattr(installed,name)))
        mesh=trimesh.creation.box([20,.2,20])
        mesh.apply_translation([10,-.1,10])
        bounds=np.array([[0,-2,0],[128,20,128]])
        geometry=GeometryRegion(mesh.vertices,mesh.faces,bounds,'collision',('fixture',),'test_fixture')
        native=self.facts/'native-ground'
        build=build_region(geometry,native,settings=load_settings())
        ground=json.loads((self.facts/'ground.json').read_text(encoding='utf-8'))
        ground['blocks'][0]['layers']['ground']['sha256']=build['navmesh_sha256']
        ground['blocks'][0]['layers']['ground']['directory']=str(native)
        self.write(self.facts/'ground.json',ground)
        self.write(self.root/'data/teleports.json',dict(data=[dict(mapName='Teyvat',points=[
            dict(id=44,name='fixture',country='Mondstadt',type='TeleportWaypoint',
                 position=[4,0,5],tranPosition=[4,.1,5],areas=[])])]))
        headers={'x-mygi-token':self.client.get('/api/session').json()['token']}
        payload=dict(scene_id='mondstadt-block-0_0',start=[4,.1,5],goal=[12,0,5],
                     portal_id=44,modes=['walk'],field_trial=True)
        response=self.client.post('/api/routes',headers=headers,json=payload)
        self.assertEqual(response.status_code,200,response.text)
        result=response.json()
        self.assertEqual(result['route']['status'],'complete')
        self.assertTrue(result['verification']['ready'],result['verification'])
        from mygi.tasks.navigate import NavigateRequest
        self.app.state.manager.task.validate(NavigateRequest(
            self.app.state.planner.get(result['id']),verify_scene=True))
        payload['goal']=[200,0,5]
        self.assertEqual(self.client.post('/api/routes',headers=headers,json=payload).status_code,400)
        self.app.state.manager.session_factory.assert_not_called()
