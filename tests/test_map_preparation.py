"""Offline scope and service jobs must preserve source facts without game input."""
import json
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from mygi.navigation.preparation import MapPreparation
from mygi.world.landmarks import load_teleports
from mygi.world.sector_preparation import inventory, restore_sectors
from mygi.files import write_json
from mygi.world.prepared import digest
from mygi.navigation.map_build import block_cells, crossings, build_seams, build_ground
from mygi.navigation.ground import AgentShape, build_region
from mygi.config import load_settings
from mygi.world.prepared import intersecting_faces
from mygi.world.prepared import PreparedWorld
from mygi.world.geometry import GeometryRegion
import numpy as np


class ScopeChecks(TestCase):
    def test_uniform_water_mask_combines_with_grid_and_accepts_unsorted_slots(self):
        from mygi.world.water import WaterTile
        def payload(mask):
            raw=bytearray(60)
            struct.pack_into('<3f',raw,36,64,250,64)
            struct.pack_into('<3f',raw,48,64,250,64)
            dense=np.zeros(16384,dtype='<u2');dense[129]=2
            for arrays,uniform,high,low in (
                    (([],[],[],[],dense,[200.,180.,190.],[0,0,0]),mask,200.,190.),
                    (([],[],[],[],[],[],[]),0,0.,0.)):
                for values,dtype in zip(arrays,('<i4','<i4','<u2','<i4','<u2','<f4','<i4')):
                    data=np.asarray(values,dtype=dtype)
                    raw.extend(struct.pack('<i',len(data))+data.tobytes())
                    raw.extend(bytes((-len(raw))%4))
                raw.extend(struct.pack('<Iff',uniform,high,low))
            return raw
        with TemporaryDirectory() as directory:
            path=Path(directory)/'water.raw';path.write_bytes(payload(1))
            water=WaterTile.load('fixture',path)
            self.assertEqual(int(water.masks[0,0]),1)
            self.assertEqual(int(water.masks[1,1]),3)
            self.assertEqual(water.height_at(.5,.5),200.)
            self.assertEqual(water.height_at(1.5,1.5),200.)
            self.assertFalse(any(e.bounds[1][1]>200.5 for e in water.exclusions([[0,150,0],[3,300,3]])))
            path.write_bytes(payload(8))
            with self.assertRaisesRegex(ValueError,'Uniform water mask'):
                WaterTile.load('fixture',path)

    def test_unsupported_water_is_unknown_coverage_not_a_fabricated_obstacle(self):
        with TemporaryDirectory() as directory:
            root=Path(directory);(root/'config').mkdir();(root/'facts').mkdir()
            (root/'config/preprocessing.toml').write_text(
                '[mondstadt]\nblock_size=256.0\nblock_overlap=4.0\n[sources]\nfacts="facts"\n',encoding='utf-8')
            settings=SimpleNamespace(project=root,resources=root,nav_probe=root/'native.dll')
            inventory_report=dict(anchor_cells=[(0,0)],missing_anchor_terrain=[],missing_anchor_sectors=[],coverage_kind='fixture')
            geometry=dict(packages=[],water_exports=[],source_inventory=inventory_report)
            rejected=[dict(bounds=[[-10,-100,-10],[1034,500,1034]],source='unsupported',reason='layout')]
            with patch('mygi.navigation.map_build.PreparedWorld') as world, \
                 patch('mygi.navigation.map_build.load_water_exports',return_value=([],rejected)), \
                 patch('mygi.navigation.map_build.digest',return_value='digest'), \
                 patch('mygi.navigation.map_build.build_region') as native:
                result=build_ground(settings,geometry,lambda **kw:None,lambda:None)
            native.assert_not_called();world.return_value.region.assert_not_called()
            self.assertTrue(all(b['reason']=='unsupported_water_source' for b in result['blocks']))

    def test_missing_sector_is_not_replaced_with_height_only_navigation(self):
        with TemporaryDirectory() as directory:
            root=Path(directory);(root/'config').mkdir();(root/'facts').mkdir()
            (root/'config/preprocessing.toml').write_text('''
[mondstadt]
block_size = 256.0
block_overlap = 4.0
[sources]
facts = "facts"
''',encoding='utf-8')
            settings=SimpleNamespace(project=root,resources=root,nav_probe=root/'native.dll')
            inventory_report=dict(anchor_cells=[(0,0)],missing_anchor_terrain=[],missing_anchor_sectors=[(0,0)],
                                  coverage_kind='source_inventory_envelope_not_verified_region_border')
            geometry=dict(packages=[],water_exports=[],source_inventory=inventory_report)
            with patch('mygi.navigation.map_build.PreparedWorld'), \
                 patch('mygi.navigation.map_build.load_water_exports',return_value=([],[])), \
                 patch('mygi.navigation.map_build.digest',return_value='digest'), \
                 patch('mygi.navigation.map_build.build_region') as native:
                result=build_ground(settings,geometry,lambda **kw:None,lambda:None)
            native.assert_not_called()
            self.assertEqual(result['completed'],16)
            self.assertFalse(result['ground_build_complete'])
            self.assertTrue(all(b['reason']=='missing_source_sector' for b in result['blocks']))

    def test_ground_vertical_bounds_follow_actual_geometry_not_inventory_envelope(self):
        world=PreparedWorld.__new__(PreparedWorld)
        world.objects=[];world.bounds=np.empty((0,2,3));world.sources=[]
        points=np.array([[0.,200.,0.],[1.,200.,0.],[0.,201.,1.]])
        world.heights=SimpleNamespace(region=lambda bounds: GeometryRegion(points,np.array([[0,1,2]]),bounds,'terrain',(),''))
        world.terrain=SimpleNamespace(region=lambda bounds: GeometryRegion(np.empty((0,3)),np.empty((0,3),dtype=int),bounds,'collision',(),''))
        region=world.region([[-1,-10000,-1],[2,10000,2]])
        self.assertAlmostEqual(region.bounds[0,1],199.9)
        self.assertAlmostEqual(region.bounds[1,1],204.)

    def test_spatial_partition_keeps_crossing_triangles_and_upper_floor(self):
        vertices=np.array([[-2,0,-2],[2,0,-2],[0,0,2],[-2,5,-2],[2,5,-2],[0,5,2],[9,0,9],[10,0,9],[9,0,10]])
        faces=np.arange(9).reshape(-1,3)
        points,triangles=intersecting_faces(vertices,faces,np.array([[-1,-10,-1],[1,10,1]]))
        self.assertEqual(len(triangles),2)
        self.assertEqual(set(points[:,1]),{0,5})
        self.assertLess(points[:,0].min(),-1)  # full source triangles, no artificial cut walls

    def test_block_seam_intersections_preserve_two_distinct_floors(self):
        floor=np.array([[-1,0,-1],[1,0,-1],[1,0,1],[-1,0,1]])
        segments=crossings([floor,floor+[0,5,0]],0,0)
        self.assertEqual(segments,[[[-1.,0.],[1.,0.]],[[-1.,5.],[1.,5.]]])
        self.assertEqual(len(block_cells([(0,-1),(1,-1)],256)),32)

    def test_excluded_targets_do_not_clip_shared_neighbor_sector(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'config').mkdir()
            (root/'world-heightfields').mkdir()
            (root/'metadata').mkdir()
            (root/'config/preprocessing.toml').write_text('''
[mondstadt]
country = "old"
excluded_region = "new"
[sources]
catalog = "catalog.jsonl"
sector_metadata = "metadata"
''', encoding='utf-8')
            points = [dict(id=1, name='old', country='old', type='TeleportWaypoint',
                           position=[100, 10, 100], areas=['old']),
                      dict(id=2, name='new', country='old', type='TeleportWaypoint',
                           position=[1100, 10, 100], areas=['new'])]
            (root/'teleports.json').write_text(json.dumps(dict(data=[
                dict(mapName='Teyvat', points=points),
                dict(mapName='Domain', points=points)])), encoding='utf-8')
            (root/'catalog.jsonl').write_text(json.dumps(dict(sha256='abc',source=__file__)),encoding='utf-8')
            (root/'metadata/source.json').write_text('{"sha256":"abc"}',encoding='utf-8')
            entries = [dict(name=f'BigWorld_{x}_0_Index',id=x,kind='behaviour') for x in (0,1,4)]
            (root/'metadata/assets.jsonl').write_text(json.dumps(dict(cab='source',entries=entries)),encoding='utf-8')
            (root/'world-heightfields/index.json').write_text('{"tiles":[{"tile":[0,0]}]}',encoding='utf-8')
            settings = SimpleNamespace(project=root,resources=root,data=root)
            self.assertEqual(load_teleports(root/'teleports.json')[1].areas, ('new',))
            result = inventory(settings)
            self.assertEqual([p['id'] for p in result['anchors']], [1])
            self.assertEqual([p['id'] for p in result['excluded_anchors']], [2])
            self.assertEqual([s['cell'] for s in result['sectors']], [(0,0),(1,0)])
            self.assertFalse(result['navigation_coverage_complete'])


class JobChecks(TestCase):
    def test_climb_job_delegates_to_query_map_owner_without_source_import(self):
        from unittest.mock import Mock
        with TemporaryDirectory() as directory:
            root=Path(directory)
            planner=Mock()
            planner.prepare_climbs.return_value=dict(completed=False,valid_connections=3)
            job=MapPreparation(SimpleNamespace(project=root,runs=root/'records'),planner)
            with patch('mygi.navigation.preparation.inventory') as source:
                started=job.start('prepare-climbs',scene_id='fixture',seconds=1.)
                job.thread.join(5)
                source.assert_not_called()
            self.assertEqual(job.snapshot()['status'],'succeeded')
            self.assertFalse(job.snapshot()['completed'])
            self.assertEqual(planner.prepare_climbs.call_args.args,('fixture',1.))
            manifest=json.loads((root/'records'/started['run_id']/'manifest.json').read_text(encoding='utf-8'))
            self.assertFalse(manifest['configuration']['sends_input'])
            self.assertIn('connections',manifest['outputs'])
            job.close()

    def test_restore_resume_checks_content_and_does_not_repeat_import(self):
        with TemporaryDirectory() as directory:
            root=Path(directory)
            for name in ('config','facts','client-data/client-bundle-index-01','client-data/client-catalog-full'):
                (root/name).mkdir(parents=True)
            (root/'config/preprocessing.toml').write_text('[sources]\nfacts="facts"\n',encoding='utf-8')
            for name in ('src/mygi/world/importers/restore_scene.py','src/mygi/world/importers/client_exports.py',
                         'src/mygi/world/importers/physics_components.py',
                         'src/mygi/world/resources.py','probe.dll','client-data/client-bundle-index-01/bundles.jsonl',
                         'client-data/client-catalog-full/catalog.jsonl'):
                path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('source',encoding='utf-8')
            settings=SimpleNamespace(project=root,resources=root,client_probe=root/'probe.dll')
            scene=dict(index_sha256='index',payload_sha256='payload',instances=[])
            source=root/'facts/instances.json';write_json(source,scene)
            manifest=dict(scope={},sectors=[dict(name='BigWorld_0_0',file='instances.json',sha256=digest(source))])
            def prepare(exports,client,path):
                plan=dict(instances=scene,targets={},unresolved_resources=[])
                write_json(exports.output/'resource-plan.json',plan)
                return plan
            def dependencies(exports,client,plan):
                write_json(exports.output/'templates.json',dict(templates={},rejected={},unresolved_cabs=[],ambiguous_cabs=[]))
            with patch('mygi.world.importers.restore_scene.prepare',side_effect=prepare) as importer, \
                 patch('mygi.world.importers.restore_scene.dependencies',side_effect=dependencies) as deps:
                first=restore_sectors(settings,manifest,lambda **kw:None,lambda:None)
                second=restore_sectors(settings,manifest,lambda **kw:None,lambda:None)
                self.assertEqual(first,second)
                self.assertEqual(importer.call_count,1)
                self.assertEqual(deps.call_count,1)
                output=Path(first['sectors'][0]['exports'])
                (output/'templates.json').write_text('{}',encoding='utf-8')
                with self.assertRaisesRegex(ValueError,'export changed'):
                    restore_sectors(settings,manifest,lambda **kw:None,lambda:None)
                self.assertEqual(deps.call_count,1)

    def test_ground_job_reuses_complete_geometry_without_source_import(self):
        with TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'config').mkdir();(root/'facts').mkdir();(root/'water').mkdir()
            (root/'config/preprocessing.toml').write_text('[sources]\nfacts="facts"\n',encoding='utf-8')
            geometry=dict(total=1,completed=1,packages=[{'name':'sector'}],
                          water_exports=[str(root/'water')],source_inventory={})
            write_json(root/'facts/geometry.json',geometry)
            regional=Mock()
            regional.prepare_index.return_value={'blocks':1}
            regional.prepare_actions.return_value={'completed':True}
            job=MapPreparation(SimpleNamespace(project=root,resources=root,runs=root/'records'),regional_router=regional)
            with patch('mygi.navigation.preparation.inventory') as source, \
                 patch('mygi.navigation.preparation.build_ground',return_value={'completed':1}) as ground:
                job.start('build-ground');job.thread.join(5)
                self.assertEqual(job.snapshot()['status'],'succeeded')
                source.assert_not_called()
                self.assertEqual(ground.call_args.args[1],geometry)
                regional.prepare_actions.assert_called_once()
            geometry['completed']=0
            write_json(root/'facts/geometry.json',geometry)
            with patch('mygi.navigation.preparation.build_ground') as ground:
                job.start('build-ground');job.thread.join(5)
                self.assertEqual(job.snapshot()['status'],'failed')
                ground.assert_not_called()
            job.close()

    def test_inventory_job_records_no_input_and_finishes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            settings = SimpleNamespace(project=root,runs=root/'records')
            job = MapPreparation(settings)
            with patch('mygi.navigation.preparation.inventory',return_value={'sectors': []}):
                started = job.start('inventory')
                job.thread.join(5)
            self.assertEqual(job.snapshot()['status'], 'succeeded')
            manifest = json.loads((settings.runs/started['run_id']/'manifest.json').read_text(encoding='utf-8'))
            self.assertFalse(manifest['configuration']['sends_input'])
            job.close()


class NativeBakeChecks(TestCase):
    def test_real_shore_contour_uses_monotone_without_losing_geometry(self):
        from zipfile import ZipFile
        from mygi.world.geometry import SurfaceExclusion
        fixture=Path(__file__).parent/'fixtures/terrain/shore-contour.zip'
        with ZipFile(fixture) as archive:
            request=json.loads(archive.read('request.json'))
            raw=archive.read('geometry.meshbin')
        _,nv,nf=struct.unpack_from('<iii',raw)
        points=np.frombuffer(raw,'<f4',nv*3,12).reshape(-1,3)
        faces=np.frombuffer(raw,'<i4',nf*3,12+nv*12).reshape(-1,3)
        region=GeometryRegion(points,faces,np.asarray(request['bounds']),'fixture',(),'test_fixture')
        exclusions=[SurfaceExclusion(tuple(map(tuple,e['bounds'])),e['kind'],e['source']) for e in request['exclusions']]
        with TemporaryDirectory() as directory:
            report=build_region(region,Path(directory)/'nav',AgentShape(**request['profile']),exclusions=exclusions)
            self.assertEqual(report['partition'],'monotone')
            self.assertIn('Bad outline',report['contourRetryReason'])
            self.assertGreater(report['polygons'],0)
            self.assertEqual(report['inputTriangles'],nf)
            self.assertEqual(report['profile'],request['profile'])

    def test_empty_walkable_surface_is_explicit_not_a_build_failure(self):
        with TemporaryDirectory() as directory:
            points=np.array([[0.,0.,0.],[0.,4.,0.],[0.,0.,4.]])
            region=GeometryRegion(points,np.array([[0,1,2]]),np.array([[-1.,-1.,-1.],[1.,5.,5.]]),
                                  'fixture',(),'test_fixture')
            output=Path(directory)/'empty'
            report=build_region(region,output,settings=load_settings())
            self.assertEqual(report['polygons'],0)
            self.assertIsNone(report['navmesh_sha256'])
            self.assertFalse((output/'navmesh.bin').exists())

    def test_two_overlapping_native_meshes_have_a_verified_walk_portal(self):
        settings=load_settings()
        blocks=[]
        with TemporaryDirectory() as directory:
            for x in (0,1):
                low,high=x*8-2,(x+1)*8+2
                points=np.array([[low,0.,-2.],[high,0.,-2.],[high,0.,10.],[low,0.,10.]])
                region=GeometryRegion(points,np.array([[0,2,1],[0,3,2]]),
                    np.array([[low,-.1,-2.],[high,3.,10.]]),'fixture',(),'test_fixture')
                output=Path(directory)/str(x)
                report=build_region(region,output,AgentShape(cellSize=.2,cellHeight=.05),settings=settings)
                blocks.append(dict(key=f'{x}_0',cell=[x,0],status='built_candidate',
                    core=[[x*8,-1,0],[(x+1)*8,3,8]],
                    layers={'ground':dict(directory=str(output),polygons=report['polygons'])}))
            seams=build_seams(settings,blocks,8,lambda **kw:None,lambda:None)
            self.assertEqual(len(seams),1)
            self.assertEqual(seams[0]['status'],'connected')
            self.assertTrue(seams[0]['portals'])

    def test_source_failure_does_not_become_successful_coverage(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job = MapPreparation(SimpleNamespace(project=root,runs=root/'records'))
            with patch('mygi.navigation.preparation.inventory',side_effect=ValueError('missing source')):
                job.start('inventory')
                job.thread.join(5)
            self.assertEqual(job.snapshot()['status'], 'failed')
            self.assertEqual(job.snapshot()['error'], 'missing source')
            job.close()
