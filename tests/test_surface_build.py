"""Build ownership: dependencies are assembled once and publication is last."""
from dataclasses import replace
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import numpy as np
import trimesh

from mygi.config import load_settings
from mygi.preprocessing import pipeline
from mygi.preprocessing.capabilities import Target
from mygi.movement.planning import PlanningResources
from mygi.movement.timing import MotionTiming
from mygi.world.holding import HoldingModel
from mygi.preprocessing.source import SurfaceGraph
from mygi.navigation.surface.query import route
from test_combined_navigation import scene_for


class SurfaceBuildChecks(TestCase):
    def test_interleaved_surface_domains_have_identical_first_and_incremental_layers(self):
        from test_surface_layers import SurfaceLayerChecks
        from mygi.preprocessing import baseline
        from mygi.preprocessing.storage import load
        from mygi.preprocessing.batch.storage import release_intermediates
        fixture=SurfaceLayerChecks();fixture.setUp();self.addCleanup(fixture.doCleanups)
        mesh=trimesh.creation.box([6,4,6]);mesh.apply_translation([0,2,0])
        scene=scene_for(mesh)
        world=(scene,mesh,np.full(len(mesh.faces),20006,object),
               mesh.bounds+np.array([[-1,-1,-1],[1,4,1]]),[],None)
        quiet=lambda *a,**k:None
        full_settings=replace(fixture.settings,preparation=fixture.root/'full')
        split_settings=replace(fixture.settings,preparation=fixture.root/'split')
        target=Target(('walk','climb','attach','mantle','drop','glide','glide_attack'))
        with patch.object(pipeline,'load_surface_world',return_value=world),redirect_stdout(StringIO()):
            full=pipeline.build(full_settings,'mixed',target=target,progress=quiet)
            first=pipeline.build(split_settings,'mixed',target=Target(('walk',)),progress=quiet)
            release_intermediates(split_settings,first)
            with patch.object(pipeline,'sample',side_effect=AssertionError('resampled')):
                added=pipeline.maintain(split_settings,first,target=target,progress=quiet)
        a,b=baseline.verify(full),baseline.verify(added)
        self.assertGreater(sum(row['passed'] for row in a['layers'] if row['name']=='climb'),0)
        self.assertGreater(np.count_nonzero(load(full/'states.npz')['modes']==0),0)
        right={baseline.key(row):row for row in b['layers']}
        for row in a['layers']:
            other=right.pop(baseline.key(row))
            for name in ('generated','passed','rejected','pending','info','generation','proof','parameters'):
                self.assertEqual(row[name],other[name],(baseline.key(row),name))
            x,y=load(full/row['file']),load(added/other['file'])
            self.assertEqual(x.keys(),y.keys())
            for name in x:np.testing.assert_array_equal(x[name],y[name],err_msg=str((baseline.key(row),name)))
        self.assertFalse(right)
        # Retaining air capabilities does not justify regenerating them when
        # only climbing is added. Its foundation survives construction cleanup.
        air_settings=replace(fixture.settings,preparation=fixture.root/'air')
        with patch.object(pipeline,'load_surface_world',return_value=world),redirect_stdout(StringIO()):
            first=pipeline.build(air_settings,'mixed',target=Target(('walk','drop','glide')),progress=quiet)
            release_intermediates(air_settings,first)
            with patch('mygi.preprocessing.actions.air.extend',side_effect=AssertionError('unrelated air regenerated')):
                added=pipeline.maintain(air_settings,first,target=Target(('walk','climb','drop','glide')),progress=quiet)
        layers=baseline.verify(added)['layers']
        self.assertGreater(sum(row['passed'] for row in layers if row['name']=='climb'),0)

    def test_connected_ground_without_air_landings_builds_and_routes(self):
        # A smooth floor needs no component bridges and offers no lower landing.
        # Both empty phases are normal map content, not failed preprocessing.
        mesh=trimesh.Trimesh(vertices=[[-2,0,-2],[2,0,-2],[2,0,2],[-2,0,2]],
                             faces=[[0,2,1],[0,3,2]],process=False)
        scene=scene_for(mesh)
        world=(scene,mesh,np.array([20006,20006],object),np.array([[-2,-1,-2],[2,5,2]]),[],None)
        with TemporaryDirectory() as temp:
            settings=replace(load_settings(),data=Path(temp),state=Path(temp)/'state',preparation=None)
            timing_source=load_settings().data/'reference/motion-audit/cost-coefficients.json'
            timing_target=settings.data/'reference/motion-audit/cost-coefficients.json'
            timing_target.parent.mkdir(parents=True)
            timing_target.write_bytes(timing_source.read_bytes())
            with patch.object(pipeline,'load_surface_world',return_value=world), redirect_stdout(StringIO()):
                directory=pipeline.build(settings,'flat-fixture',publish_result=False,progress=lambda *a,**k:None,
                    target=Target(('walk','climb','attach','mantle','drop','glide','glide_attack')))
            graph=SurfaceGraph(directory)
            self.assertEqual(graph.meta['ground_bridge_pairs'],0)
            self.assertEqual(graph.meta['format'],'certified-actions-v1')
            self.assertEqual(graph.meta['pending'],0)
            self.assertTrue(np.all(graph.kinds==0))
            result=route(graph,scene,graph.points[0],graph.points[-1])
            self.assertEqual(result['status'],'complete')
            self.assertTrue(result['timing_complete'])
            # First-build intermediates are disposable after certification;
            # maintenance and capability restoration must not depend on them.
            from mygi.preprocessing.batch.storage import release_intermediates
            removed=release_intermediates(settings,directory)
            self.assertTrue(removed)
            self.assertFalse((directory.parent.parent/'actions').exists())
            with (patch.object(pipeline,'load_surface_world',return_value=world),
                  patch.object(pipeline,'connect',side_effect=AssertionError('reclaimed ground rebuilt')),
                  patch.object(pipeline,'sample',side_effect=AssertionError('sampling repeated')),
                  redirect_stdout(StringIO())):
                resumed=pipeline.build(settings,'flat-fixture',publish_result=False,progress=lambda *a,**k:None,
                    target=Target(('walk','climb','attach','mantle','drop','glide','glide_attack')))
            self.assertEqual(resumed,directory)
            with redirect_stdout(StringIO()):
                reduced=pipeline.maintain(settings,directory,target=Target(('walk',)),progress=lambda *a,**k:None)
                restored=pipeline.maintain(settings,reduced,
                    target=Target(('walk','climb','attach','mantle','drop','glide','glide_attack')),
                    progress=lambda *a,**k:None)
            self.assertEqual(restored,directory)
            graph=SurfaceGraph(restored)
            self.assertEqual(route(graph,scene,graph.points[0],graph.points[-1])['status'],'complete')

    def test_failure_never_changes_active_selection_and_success_publishes_last(self):
        from test_surface_layers import SurfaceLayerChecks
        fixture=SurfaceLayerChecks()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        source,_=fixture.source()
        output=fixture.build(source)
        root=fixture.root
        (root/'config').mkdir()
        selection=root/'config/surface-demo.json'
        selection.write_text('{"directory":"old"}',encoding='utf-8')
        settings=replace(fixture.settings,project=root)
        manifest=output/'manifest.json'
        original=manifest.read_bytes()
        meta=json.loads(original)
        meta['pending']=1
        manifest.write_text(json.dumps(meta),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'fully certified'):
            pipeline.publish(settings,output)
        self.assertEqual(json.loads(selection.read_text(encoding='utf-8'))['directory'],'old')
        manifest.write_bytes(original)
        (root/'config/surface-build.json').write_text(json.dumps(dict(default='fixture',
            sources=[output.relative_to(root).as_posix()],surface_cell_metres=8.,guidance_step_metres=.01)),encoding='utf-8')
        with patch('mygi.preprocessing.package.compile_world',side_effect=RuntimeError('world failed')):
            with self.assertRaisesRegex(RuntimeError,'world failed'):pipeline.publish(settings,output)
        self.assertEqual(json.loads(selection.read_text(encoding='utf-8'))['directory'],'old')
        def world(regions,keys,destination,**kwargs):
            from mygi.world.build_runtime import write_payload
            write_payload(destination/'region.json.gz',dict(portals=[]))
            return dict(region='mondstadt',regions=[],blocks={},textures={})
        with patch('mygi.preprocessing.package.compile_world',side_effect=world):pipeline.publish(settings,output)
        active=json.loads(selection.read_text(encoding='utf-8'))
        self.assertNotIn('directory',active)
        package=root/active['package']
        self.assertEqual(json.loads((package/'manifest.json').read_text(encoding='utf-8'))['format'],'navigation-package-v1')

    def test_identity_tracks_timing_permissions_resources_and_source_geometry(self):
        settings=load_settings();model=HoldingModel.load(settings.project)
        resources=PlanningResources.load(settings.project)
        timing=MotionTiming.load(settings.data/'reference/motion-audit/cost-coefficients.json')
        mesh=SimpleNamespace(vertices=np.zeros((3,3)),faces=np.array([[0,1,2]]))
        world=(None,mesh,np.array([20006],object),np.array([[0,0,0],[1,1,1]]),[],None)
        def identity(m=model,r=resources,t=timing):
            return pipeline.digest(pipeline.build_inputs(settings,'fixture',2.,world,m,r,t))
        original=identity()
        self.assertNotEqual(original,identity(t=MotionTiming(dict(timing.speeds,run=timing.speeds['run']+1))))
        self.assertNotEqual(original,identity(r=replace(resources,usable_fraction=.5)))
        self.assertNotEqual(original,identity(m=replace(model,permissions=replace(model.permissions,climb_tags=frozenset()))))
        mesh.vertices[0,0]=1
        self.assertNotEqual(original,identity())

    def test_explicit_batch_sources_do_not_read_or_replace_active_sources(self):
        from test_surface_layers import SurfaceLayerChecks
        from mygi.preprocessing.package import compile_package
        fixture=SurfaceLayerChecks();fixture.setUp();self.addCleanup(fixture.doCleanups)
        source,_=fixture.source();output=fixture.build(source);root=fixture.root
        (root/'config').mkdir()
        config=root/'config/surface-build.json'
        config.write_text(json.dumps(dict(default='fixture',sources=['missing-old-source'],
            surface_cell_metres=8.,guidance_step_metres=.01)),encoding='utf-8')
        original=config.read_bytes()
        settings=replace(fixture.settings,project=root)
        with patch('mygi.preprocessing.package.compile_world',return_value={}) as world:
            package=compile_package(settings,settings.data/'runtime',source_directories=[output],
                                    world_selections=['fixture','water-only'],progress=lambda *a,**k:None)
        self.assertEqual(world.call_args.args[1],['fixture','water-only'])
        meta=json.loads((package/'manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(len(meta['graphs']),1)
        self.assertEqual(config.read_bytes(),original)
        self.assertFalse((root/'config/surface-demo.json').exists())
        settings_doc=json.loads(config.read_text(encoding='utf-8'))
        settings_doc['sources']=[str(output)];settings_doc['world_selections']=['fixture','water-only']
        config.write_text(json.dumps(settings_doc),encoding='utf-8')
        with patch('mygi.preprocessing.package.compile_world',return_value={}) as world:
            compile_package(settings,settings.data/'runtime',progress=lambda *a,**k:None)
        self.assertEqual(world.call_args.args[1],['fixture','water-only'])
        with self.assertRaisesRegex(ValueError,'single source override'):
            compile_package(settings,settings.data/'runtime',source_directory=output,source_directories=[output])

    def test_no_sampled_states_keep_evidence_without_creating_an_action_graph(self):
        from test_surface_layers import SurfaceLayerChecks
        fixture=SurfaceLayerChecks();fixture.setUp();self.addCleanup(fixture.doCleanups)
        mesh=trimesh.creation.box([2,.2,2]);scene=scene_for(mesh)
        world=(scene,mesh,np.full(len(mesh.faces),20006,object),mesh.bounds,[],None)
        empty=dict(points=np.empty((0,3)),contacts=np.empty((0,3)),normals=np.empty((0,3)),
                   modes=np.empty(0,np.uint8),triangles=np.empty((0,3,3)))
        with patch.object(pipeline,'load_surface_world',return_value=world), \
             patch.object(pipeline,'sample',return_value=empty) as sample, \
             patch.object(pipeline,'build_surfaces') as surfaces:
            for _ in range(2):
                with self.assertRaises(pipeline.NoStableStates) as caught:
                    pipeline.build(fixture.settings,'empty-fixture',publish_result=False)
                self.assertTrue((caught.exception.directory/'manifest.json').is_file())
            self.assertEqual(sample.call_count,1)
            surfaces.assert_not_called()
        self.assertFalse((fixture.settings.surface_graphs/'empty-fixture/indexes').exists())

    def test_first_construction_ignores_historical_indexes_and_water_only_reaches_queries(self):
        from mygi.world.water import WaterTile
        from mygi.preprocessing.compile import compile_graph
        from mygi.navigation.surface.runtime import RuntimeGraph
        from test_surface_layers import SurfaceLayerChecks
        fixture=SurfaceLayerChecks();fixture.setUp();self.addCleanup(fixture.doCleanups)
        mesh=trimesh.creation.box([20,.2,20]);mesh.apply_translation([0,-5.1,0]);scene=scene_for(mesh)
        masks=np.zeros((128,128),np.uint8);masks[:4,:4]=1
        tile=WaterTile('fixture',(-2.,-2.),masks,np.array([0.]),'fixture-primary')
        world=(scene,mesh,np.full(len(mesh.faces),20006,object),np.array([[-2,-6,-2],[2,5,2]]),[tile],None)
        old=fixture.settings.surface_graphs/'water-only/indexes/obsolete'
        old.mkdir(parents=True);(old/'manifest.json').write_text('invalid historical data',encoding='utf-8')
        quiet=lambda *a,**k:None
        with patch.object(pipeline,'load_surface_world',return_value=world),redirect_stdout(StringIO()):
            first=pipeline.build(fixture.settings,'water-only',target=Target(('swim',)),progress=quiet)
        source=SurfaceGraph(first)
        self.assertEqual(len(source.ground_ids),0)
        self.assertEqual(len(source.points),16)
        self.assertEqual(len(source.float_ids),16)
        self.assertGreater(source.meta['actions']['swim'],0)
        report_path=fixture.settings.preparation_state/'surface-planning/builds'/first.name/'report.json'
        original_report=json.loads(report_path.read_text(encoding='utf-8'))
        self.assertEqual(original_report['line'],'build')
        self.assertIn('baseline_seal_seconds',original_report['timings'])
        with patch.object(pipeline,'load_surface_world',side_effect=AssertionError('addition rebuilt world')), \
             patch('mygi.preprocessing.water_provider.facts_for',side_effect=AssertionError('update reread primary world facts')),redirect_stdout(StringIO()):
            added=pipeline.maintain(fixture.settings,first,progress=quiet)
        added_report=json.loads((fixture.settings.preparation_state/'surface-planning/builds'/added.name/'report.json').read_text(encoding='utf-8'))
        self.assertFalse(added_report['layers']['swim/float-float']['generated'])
        self.assertFalse(added_report['layers']['swim/float-float']['validated'])
        self.assertNotIn('swim_dash',added_report['target']['actions'])
        self.assertNotIn('swim_dash/float-float',added_report['layers'])
        first=added;source=SurfaceGraph(added)
        report_path=fixture.settings.preparation_state/'surface-planning/builds'/first.name/'report.json'
        with patch.object(pipeline,'load_surface_world',side_effect=AssertionError('update loaded world')), \
             patch.object(pipeline,'sample',side_effect=AssertionError('update sampled world')), \
             patch('mygi.preprocessing.certify.certify',side_effect=AssertionError('unchanged physical proof reran')), \
             patch('mygi.preprocessing.water_provider.facts_for',side_effect=AssertionError('update reread primary world facts')),redirect_stdout(StringIO()):
            reduced=pipeline.maintain(fixture.settings,first,target=Target(('swim',)),progress=quiet)
            restored=pipeline.maintain(fixture.settings,reduced,progress=quiet)
        self.assertEqual(first,restored)
        report=json.loads(report_path.read_text(encoding='utf-8'))
        self.assertEqual(report['line'],'update')
        self.assertNotIn('source_construction_seconds',report['timings'])
        self.assertFalse(any(row['generated'] or row['validated'] or row['priced'] for row in report['layers'].values()))
        runtime=compile_graph(source,fixture.root/'compiled',cell_metres=8.,guidance_step=.01,progress=quiet)
        graph=RuntimeGraph(runtime);scene.fact_files=graph.fact_files
        answer=route(graph,scene,graph.points[graph.float_ids[0]],graph.points[graph.float_ids[-1]])
        self.assertEqual(answer['status'],'complete')
        self.assertTrue(all(row['mode']=='swim' for row in answer['actions']))

    def test_update_rejects_historical_baseline_without_invoking_first_construction(self):
        from test_surface_layers import SurfaceLayerChecks
        fixture=SurfaceLayerChecks();fixture.setUp();self.addCleanup(fixture.doCleanups)
        source,_=fixture.source()
        with patch.object(pipeline,'build',side_effect=AssertionError('implicit rebuild')), \
             patch.object(pipeline,'load_surface_world',side_effect=AssertionError('implicit world load')):
            with self.assertRaisesRegex(ValueError,'fully certified'):
                pipeline.maintain(fixture.settings,source)

    def test_first_construction_resumes_unsealed_source_without_manual_repair(self):
        from test_surface_layers import SurfaceLayerChecks
        fixture=SurfaceLayerChecks();fixture.setUp();self.addCleanup(fixture.doCleanups)
        mesh=trimesh.Trimesh(vertices=[[-2,0,-2],[2,0,-2],[2,0,2],[-2,0,2]],
                             faces=[[0,2,1],[0,3,2]],process=False)
        scene=scene_for(mesh)
        world=(scene,mesh,np.array([20006,20006],object),np.array([[-2,-1,-2],[2,5,2]]),[],None)
        complete=pipeline.complete
        def interrupted(directory,inputs,files,**extra):
            if inputs.get('stage')=='surfaces':raise RuntimeError('interrupted before source completion')
            return complete(directory,inputs,files,**extra)
        with patch.object(pipeline,'load_surface_world',return_value=world),redirect_stdout(StringIO()):
            with patch.object(pipeline,'complete',side_effect=interrupted):
                with self.assertRaisesRegex(RuntimeError,'interrupted'):
                    pipeline.build(fixture.settings,'resumable',target=Target(('walk',)),progress=lambda *a,**k:None)
            with patch.object(pipeline,'sample',side_effect=AssertionError('sealed sampling repeated')):
                output=pipeline.build(fixture.settings,'resumable',target=Target(('walk',)),progress=lambda *a,**k:None)
        self.assertTrue(SurfaceGraph(output).geometry_ready)
