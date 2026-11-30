"""Capability changes must stay local even when raw/global IDs change."""
import json
from unittest.mock import patch
from unittest import TestCase
import numpy as np
import test_surface_layers as fixtures
from mygi.preprocessing import layers, pipeline
from mygi.preprocessing.capabilities import Target, CandidateSource
from mygi.preprocessing.storage import load,save
from mygi.preprocessing.source import SurfaceGraph
from mygi.movement.timing import MotionTiming
from mygi.preprocessing import validation


class MaintenanceChecks(TestCase):
    setUp=fixtures.SurfaceLayerChecks.setUp
    source=fixtures.SurfaceLayerChecks.source
    build=fixtures.SurfaceLayerChecks.build

    def test_build_reuses_sealed_candidates_after_construction_ancestors_are_reclaimed(self):
        provenance=dict(selection='fixture',spacing=2.,vertices='v',faces='f',tags=[],bounds=[],water=[],
                        body={},climb_tags=[],holding_source='fixture')
        with (patch.object(pipeline,'load_surface_world',return_value=(None,None,None,None,[],None)),
              patch.object(pipeline,'build_inputs',return_value=provenance),
              patch.object(pipeline,'reusable',side_effect=lambda directory,inputs:inputs.get('stage')=='air'),
              patch.object(pipeline,'sample',side_effect=AssertionError('reclaimed sampling reran')),
              patch.object(pipeline,'build_surfaces',side_effect=AssertionError('reclaimed surface construction reran')),
              patch.object(pipeline,'connect',side_effect=AssertionError('reclaimed ground construction reran')),
              patch.object(pipeline,'extend',side_effect=AssertionError('sealed air candidates regenerated')),
              patch.object(pipeline,'_finish',return_value=self.root/'finished') as finish):
            self.assertEqual(pipeline.build(self.settings,'fixture',target=Target(('walk',))),self.root/'finished')
            finish.assert_called_once()

    def test_new_domain_and_shifted_original_ids_leave_walk_geometry_untouched(self):
        source,_=self.source();first=self.build(source)
        a=load(source/'graph.npz')
        for field in ('points','contacts','normals','modes','triangles'):
            extra=a[field][:1].copy()
            if field=='modes':extra[:]=1
            a[field]=np.concatenate([extra,a[field]])
        a['edges']+=1
        save(source/'graph.npz',a)
        with patch.object(layers,'convert',wraps=layers.convert) as convert, \
             patch.object(layers,'certify',wraps=layers.certify) as certify:
            second=self.build(source,target=Target(('walk','climb')))
            self.assertTrue(all(len(call.args[1])==0 for call in convert.call_args_list))
            self.assertTrue(all(len(call.args[1]['edges'])==0 for call in certify.call_args_list))
        a,b=SurfaceGraph(first),SurfaceGraph(second)
        self.assertEqual(a.meta['layers'][0],b.meta['layers'][0])
        np.testing.assert_array_equal(a.points,b.points[:len(a.points)])
        with patch.object(layers,'convert',side_effect=AssertionError('unrelated action regenerated')), \
             patch.object(layers,'certify',side_effect=AssertionError('unrelated action rechecked')):
            removed=self.build(source,target=Target(('walk',)))
            restored=self.build(source,target=Target(('walk','climb')))
        self.assertEqual(first,removed)
        self.assertEqual(second,restored)

    def test_unused_speed_does_not_reprice_walk_or_rebuild_index(self):
        source,_=self.source();first=self.build(source)
        timing=MotionTiming.load(self.settings.data/'reference/motion-audit/cost-coefficients.json')
        changed=MotionTiming(dict(timing.speeds,swim=timing.speeds['swim']*2,climb_up=timing.speeds['climb_up']*2))
        with patch.object(layers.MotionTiming,'load',return_value=changed), \
             patch('mygi.preprocessing.pricing.price',side_effect=AssertionError('unused price called')), \
             patch.object(layers,'certify',side_effect=AssertionError('unused geometry rechecked')):
            second=self.build(source)
        self.assertEqual(first,second)

    def test_registering_an_unrelated_physical_rule_does_not_invalidate_old_certificates(self):
        source,_=self.source();first=self.build(source)
        with patch.dict(validation.SPAN_RULES,{99:validation.SpanRule(None)}), \
             patch.object(layers,'certify',side_effect=AssertionError('unused predicate invalidated old proof')):
            self.assertEqual(self.build(source),first)

    def test_missing_implementations_fail_before_world_loading(self):
        with self.assertRaisesRegex(ValueError,'Unimplemented.*dive'):Target(('walk','dive'))
        with self.assertRaisesRegex(ValueError,'Unimplemented.*jump'):Target(('walk','jump'))
        with patch('mygi.preprocessing.providers.GENERATORS',{}),patch.object(pipeline,'load_surface_world') as world:
            with self.assertRaisesRegex(ValueError,'Missing candidate producers'):
                pipeline.build(self.settings,'fixture',publish_result=False)
            world.assert_not_called()
        with patch('mygi.preprocessing.providers.PRICERS',{}),patch.object(pipeline,'load_surface_world') as world:
            with self.assertRaisesRegex(ValueError,'Missing action pricers'):
                pipeline.build(self.settings,'fixture',publish_result=False)
            world.assert_not_called()

    def test_disabling_glide_removes_compound_without_reenabling_it(self):
        target=Target(tuple(name for name in Target().allowed if name!='glide'))
        self.assertNotIn('glide_attack',[p.name for p in target.actions])
        self.assertIn('drop',[p.name for p in target.actions])
        self.assertEqual(target.document()['excluded']['glide_attack'],['glide'])

    def test_water_combinations_leave_when_their_handoff_or_drop_is_disabled(self):
        allowed=Target().allowed
        without_entry={p.name for p in Target(tuple(n for n in allowed if n!='enter_water')).actions}
        self.assertTrue({'glide_water','drop_water','glide_attack_water','climb_water'}.isdisjoint(without_entry))
        self.assertIn('swim',without_entry)
        without_drop={p.name for p in Target(tuple(n for n in allowed if n!='drop')).actions}
        self.assertNotIn('climb_water',without_drop)
        self.assertNotIn('drop_water',without_drop)
        self.assertNotIn('glide_attack_water',without_drop)
        self.assertIn('glide_water',without_drop)

    def test_compilation_cannot_reseal_a_changed_upstream_certificate_payload(self):
        source,_=self.source();completed=self.build(source)
        meta=json.loads((completed/'manifest.json').read_text(encoding='utf-8'))
        path=completed.parent.parent/meta['layers'][0]['checks']/'graph.npz'
        a=load(path);a['paths'][...,1]+=7;save(path,a)
        with self.assertRaisesRegex(ValueError,'Damaged immutable stage'):SurfaceGraph(completed)

    def test_batch_resume_checks_source_target_and_compiled_source(self):
        from mygi.preprocessing.batch import audit_result
        from mygi.preprocessing.compile import compile_graph
        source,_=self.source();completed=self.build(source)
        runtime=compile_graph(SurfaceGraph(completed),self.root/'compiled',cell_metres=8.,guidance_step=.01,
                              progress=lambda *a,**k:None)
        result=dict(source=str(completed),runtime=str(runtime))
        audit_result(result,Target(('walk',)))
        with self.assertRaisesRegex(ValueError,'target'):
            audit_result(result,Target(('walk','climb')))
        path=runtime/'manifest.json';meta=json.loads(path.read_text(encoding='utf-8'))
        meta['source_identity']='different';path.write_text(json.dumps(meta),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'runtime source'):
            audit_result(result,Target(('walk',)))

    def test_unpublished_baseline_record_needs_no_active_source_configuration(self):
        from dataclasses import replace
        from mygi.preprocessing.batch import inventory
        from mygi.preprocessing.store import digest,write_json
        source,_=self.source();completed=self.build(source)
        (self.root/'config').mkdir()
        write_json(self.root/'config/surface-build.json',dict(default='fixture',sources=['missing-active-source'],
                   surface_cell_metres=8.,guidance_step_metres=.01))
        record=self.root/'first-build';request=dict(line='build',actions=['walk'])
        write_json(record/'inventory.json',request)
        write_json(record/'blocks/fixture/result.json',dict(block='fixture',state='complete',
                   request_id=digest(request),source=str(completed)))
        # Certification belongs to the source, independently of consumer audit.
        write_json(record/'blocks/fixture/result.json',dict(block='fixture',state='running',stage='query_audit',
                   request_id=digest(request),source=str(completed)))
        settings=replace(self.settings,project=self.root)
        from mygi.preprocessing.batch import controller as batch, worker as batch_worker
        from pathlib import Path
        worker_source=self.root/'src/mygi/preprocessing/batch/controller.py'
        worker_source.parent.mkdir(parents=True,exist_ok=True)
        worker_source.write_bytes(Path(batch.__file__).read_bytes())
        block_source=worker_source.with_name('worker.py')
        block_source.write_bytes(Path(batch_worker.__file__).read_bytes())
        with patch('mygi.preprocessing.batch.controller.RegionalScenes') as regions:
            regions.return_value.ground.return_value=dict(source_fingerprint='fixture',
                blocks=[dict(key='fixture',status='built_candidate')])
            regions.return_value.display_fingerprint.return_value='display'
            product=inventory(settings,'update',Target(('walk',)),baseline_record=record)
            first=inventory(settings,'build',Target(('walk',)))
            self.assertEqual(first['baselines'],{})
            self.assertIsNone(first['selected'])
            worker_source.write_text(worker_source.read_text(encoding='utf-8')+'\nRESOURCE_POLL_SECONDS=3\n',encoding='utf-8')
            resource_source=worker_source.with_name('resources.py')
            resource_source.write_text('RESOURCE_BUDGET=2\n',encoding='utf-8')
            self.assertEqual(first,inventory(settings,'build',Target(('walk',))))
            block_source.write_text(block_source.read_text(encoding='utf-8').replace('costs={}',
                "costs={'audit_extra':0}",1),encoding='utf-8')
            self.assertNotEqual(first['worker_rules'],inventory(settings,'build',Target(('walk',)))['worker_rules'])
        self.assertEqual(product['baselines'],{'fixture':str(completed.resolve())})
        self.assertEqual(product['selected'],['fixture'])

    def test_missing_requested_input_stops_before_any_worker_is_launched(self):
        from mygi.preprocessing.batch import run
        request=dict(blocks=[dict(key='fixture',status='blocked',reason='missing_source_sector')],selected=None)
        record=self.root/'blocked-batch'
        with patch('mygi.preprocessing.batch.controller.inventory',return_value=request), \
             patch('mygi.preprocessing.batch.controller.subprocess.Popen') as launch:
            code=run(self.settings,record,1,8.,target=Target(('walk',)))
        self.assertEqual(code,2);launch.assert_not_called()
        state=json.loads((record/'status.json').read_text(encoding='utf-8'))
        self.assertEqual(state['state'],'inputs_blocked')
        self.assertEqual(len(state['blocked']),1)
