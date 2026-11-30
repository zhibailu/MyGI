"""Independent baselines must survive stage deletion and preserve maintenance."""
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch
import numpy as np

import test_surface_layers as fixtures
from mygi.preprocessing import baseline
from mygi.preprocessing.migration import compact_legacy
from mygi.preprocessing.capabilities import Target
from mygi.preprocessing.source import SurfaceGraph
from mygi.preprocessing.compile import compile_graph
from mygi.preprocessing.store import write_json, file_digest
from mygi.preprocessing.reclamation import reclaim
from mygi.movement.timing import MotionTiming
from mygi.navigation.surface.query import route

quiet=lambda *a,**k:None


class BaselineChecks(TestCase):
    setUp=fixtures.SurfaceLayerChecks.setUp
    source=fixtures.SurfaceLayerChecks.source
    build=fixtures.SurfaceLayerChecks.build

    def compact(self):
        source,scene=self.source();legacy=self.build(source)
        return legacy,baseline.construct(self.settings,source,target=Target(('walk',)),water_tiles=[],progress=quiet),scene

    def test_action_schedule_is_shared_and_skips_reused_layers(self):
        source,_=self.source();phases=[]
        sealed=baseline.construct(self.settings,source,target=Target(('walk',)),water_tiles=[],progress=quiet,
                                  schedule=phases.append)
        self.assertEqual(phases,['connections:walk','connections:seal'])
        phases.clear()
        restored=baseline.maintain(self.settings,sealed,target=Target(('walk',)),progress=quiet,schedule=phases.append)
        self.assertEqual(restored,sealed);self.assertEqual(phases,['connections:seal'])

    def test_explicit_legacy_conversion_preserves_actual_generation_inputs(self):
        source,_=self.source();legacy=self.build(source)
        sealed=compact_legacy(self.settings,legacy)
        layer=baseline.verify(sealed)['layers'][0]
        self.assertIn('legacy_inputs',layer['generation'])
        self.assertNotEqual(layer['generation'],baseline.base_rules(self.settings,'walk'))
        original=compile_graph(SurfaceGraph(legacy),self.root/'original',progress=quiet)
        converted=compile_graph(SurfaceGraph(sealed),self.root/'converted',progress=quiet)
        from mygi.preprocessing.migration import equivalent
        self.assertGreater(equivalent(original,converted),0)

    def test_reclaim_commit_boundary_and_independent_queries(self):
        legacy,sealed,scene=self.compact()
        settings=replace(self.settings,project=self.root)
        config=self.root/'config/surface-build.json'
        write_json(config,dict(sources=[str(legacy)]))
        self.assertEqual(reclaim(settings,sealed),[])
        self.assertTrue(legacy.exists())
        original=compile_graph(SurfaceGraph(legacy),self.root/'original',progress=quiet)
        write_json(config,dict(sources=[str(sealed)]))
        self.assertTrue(reclaim(settings,sealed));self.assertFalse(legacy.exists())
        graph=SurfaceGraph(sealed)
        self.assertEqual(route(graph,scene,[.15,0,0],[1.85,0,0])['status'],'complete')
        converted=compile_graph(graph,self.root/'converted',progress=quiet)
        with np.load(original/'runtime.npz') as a,np.load(converted/'runtime.npz') as b:
            self.assertEqual(a.files,b.files)
            for name in a.files:np.testing.assert_array_equal(a[name],b[name])
        same=baseline.maintain(self.settings,sealed,target=Target(('walk',)),progress=quiet)
        self.assertEqual(same,sealed)

    def test_pinned_prices_and_explicit_lightweight_repricing(self):
        _,sealed,_=self.compact();old=SurfaceGraph(sealed)
        timing=MotionTiming(old.meta['timing'])
        faster=MotionTiming(dict(timing.speeds,run=timing.speeds['run']*2))
        geometry=old.meta['files']['layer-00.npz']
        with patch.object(baseline.MotionTiming,'load',return_value=faster), \
             patch('mygi.preprocessing.certify.certify',side_effect=AssertionError('repricing recertified')):
            np.testing.assert_array_equal(SurfaceGraph(sealed).seconds,old.seconds)
            changed=baseline.maintain(self.settings,sealed,target=Target(('walk',)),progress=quiet)
        graph=SurfaceGraph(changed)
        self.assertEqual(graph.meta['files']['layer-00.npz'],geometry)
        np.testing.assert_array_equal(graph.seconds,old.seconds/2)
        report=baseline.read(self.settings.preparation_state/'surface-planning/builds'/changed.name/'report.json')
        self.assertTrue(report['layers']['walk/stand-stand']['priced'])
        self.assertFalse(report['layers']['walk/stand-stand']['generated'])

    def test_metadata_and_payload_damage_rejected(self):
        _,sealed,_=self.compact();manifest=sealed/'manifest.json';content=manifest.read_bytes()
        meta=baseline.read(manifest);meta['timing']['run']*=2;write_json(manifest,meta)
        with self.assertRaisesRegex(ValueError,'sealed inputs'):SurfaceGraph(sealed)
        manifest.write_bytes(content)
        payload=sealed/'layer-00.npz'
        payload.write_bytes(payload.read_bytes()+b'damaged')
        with self.assertRaisesRegex(ValueError,'Damaged immutable stage'):SurfaceGraph(sealed)

    def test_missing_action_regenerates_from_retained_states_after_reclaim(self):
        _,sealed,_=self.compact();meta=baseline.verify(sealed)
        # A valid baseline can retain the state foundation before an action is added.
        from mygi.preprocessing.storage import load
        from mygi.preprocessing.index import compact
        g=load(sealed/'layer-00.npz');g=compact(g,np.zeros(len(g['edges']),bool))
        record=dict(name='climb',kind=1,pair=['climb','climb'],states=['climb'],
                    generated=0,passed=0,rejected=0,pending=0,
                    generation=baseline.base_rules(self.settings,'climb'),
                    proof=baseline.proof_contract(self.settings,baseline.summarize(g),meta,meta['files']))
        empty=baseline.seal(self.settings,meta,sealed/'states.npz',[(record,g)],sealed,
            {n:sealed/n for n in meta['fact_names']},target=Target(('climb',)),provenance={})
        reclaim(self.settings,empty)
        with patch('mygi.preprocessing.pipeline.load_surface_world',side_effect=AssertionError('world rebuilt')), \
             patch('mygi.preprocessing.states.sample',side_effect=AssertionError('states resampled')):
            rebuilt=baseline.maintain(self.settings,empty,target=Target(('walk',)),progress=quiet)
        graph=SurfaceGraph(rebuilt)
        self.assertGreater(len(graph.edges),0)
        report=baseline.read(self.settings.preparation_state/'surface-planning/builds'/rebuilt.name/'report.json')
        self.assertTrue(report['layers']['walk/stand-stand']['validated'])

    def test_missing_required_layer_cannot_seal_or_enable_reclamation(self):
        _,sealed,_=self.compact();meta=baseline.verify(sealed)
        with self.assertRaisesRegex(ValueError,'Missing.*state pair'):
            baseline.seal(self.settings,meta,sealed/'states.npz',[],sealed,
                {n:sealed/n for n in meta['fact_names']},target=Target(('walk',)),provenance={})

    def test_seal_cannot_invent_generation_provenance(self):
        _,sealed,_=self.compact();meta=baseline.verify(sealed)
        record=dict(meta['layers'][0]);record.pop('generation')
        with self.assertRaisesRegex(ValueError,'Missing actual generation'):
            baseline.seal(self.settings,meta,sealed/'states.npz',[(record,sealed/record['file'])],sealed,
                {n:sealed/n for n in meta['fact_names']},target=Target(('walk',)))

    def test_bound_provider_must_cover_every_required_state_pair(self):
        from mygi.preprocessing.capabilities import CapabilitySources
        _,sealed,_=self.compact()
        with patch.dict('mygi.preprocessing.providers.GENERATORS',water=lambda *a,**k:CapabilitySources(())):
            with self.assertRaisesRegex(ValueError,'Missing candidate state-pair'):
                baseline.maintain(self.settings,sealed,target=Target(('walk','swim')),progress=quiet)

    def test_empty_target_domain_preserves_first_build_evidence(self):
        from mygi.preprocessing.pipeline import NoStableStates
        source,_=self.source()
        with self.assertRaises(NoStableStates) as caught:
            baseline.construct(self.settings,source,target=Target(('swim',)),water_tiles=[],progress=quiet)
        self.assertEqual(caught.exception.directory,source)
        self.assertTrue((caught.exception.directory/'manifest.json').is_file())

    def test_first_build_and_update_use_the_same_certified_flight_basis(self):
        from mygi.preprocessing.storage import load,save
        from mygi.preprocessing.providers import flight_basis
        from mygi.preprocessing.store import array_digest,digest
        source,_=self.source();raw=load(source/'graph.npz')
        # Endpoints remain supported; this detour loses ground support and must
        # disappear before any flight departure calculation reads walk links.
        raw['paths'][0,1:3]=[[.3,5,0],[.7,5,0]];save(source/'graph.npz',raw)
        full_target=Target(('walk','drop','glide','glide_attack'))
        full=baseline.construct(self.settings,source,target=full_target,water_tiles=[],progress=quiet)
        meta=baseline.verify(full)
        walk=next(r for r in meta['layers'] if r['name']=='walk')
        self.assertLess(walk['passed'],walk['generated'])
        expected=flight_basis(self.settings,full)[2]
        self.assertNotEqual(expected['walk'],array_digest(raw['edges']))
        attack=next(r for r in meta['layers'] if r['name']=='glide_attack')
        self.assertEqual(digest(attack['generation']['flight']),digest(expected))
        land=baseline.construct(self.settings,source,target=Target(('walk',)),water_tiles=[],progress=quiet)
        split=baseline.maintain(self.settings,land,target=full_target,progress=quiet)
        self.assertEqual(full,split)
        with patch('mygi.preprocessing.certify.certify',side_effect=AssertionError('restoration recertified')):
            reduced=baseline.maintain(self.settings,split,target=Target(('walk',)),progress=quiet)
            restored=baseline.maintain(self.settings,reduced,target=full_target,progress=quiet)
        self.assertEqual(full,restored)

    def test_changed_walk_rebinds_dependent_generation_before_reuse(self):
        from mygi.preprocessing.storage import load
        from mygi.preprocessing.providers import flight_basis
        from mygi.preprocessing.store import digest
        source,_=self.source();target=Target(('walk','drop','glide','glide_attack'))
        first=baseline.construct(self.settings,source,target=target,water_tiles=[],progress=quiet)
        raw=load(source/'graph.npz');raw['paths'][0,1:3]=[[.3,5,0],[.7,5,0]]
        original_rules=baseline.base_rules
        def changed_rules(settings,name):
            actual=original_rules(settings,name)
            return dict(actual,revision='changed-walk') if name=='walk' else actual
        with patch.object(baseline,'base_rules',side_effect=changed_rules), \
             patch.object(baseline.BaseCandidates,'get',return_value=(raw,baseline.read(source/'manifest.json'))):
            updated=baseline.maintain(self.settings,first,target=target,progress=quiet)
        report=baseline.read(self.settings.preparation_state/'surface-planning/builds'/updated.name/'report.json')
        self.assertTrue(report['layers']['glide_attack/stand-stand']['generated'])
        self.assertFalse(report['layers']['glide/stand-stand']['generated'])
        attack=next(r for r in baseline.verify(updated)['layers'] if r['name']=='glide_attack')
        self.assertEqual(digest(attack['generation']['flight']),digest(flight_basis(self.settings,updated)[2]))

    def test_original_rule_changes_cannot_be_relabelled_as_current(self):
        from mygi.preprocessing.migration import verify_original_proof
        with self.assertRaisesRegex(ValueError,'certification rules changed'):
            verify_original_proof(self.settings,dict(body='old'),dict(body='changed'))

    def test_reclaim_rejects_linked_directory(self):
        import subprocess
        _,sealed,_=self.compact();block=sealed.parent.parent
        other=self.root/'unowned';other.mkdir();(other/'keep').write_text('keep',encoding='utf-8')
        junction=block/'departures'
        subprocess.run(['cmd','/c','mklink','/J',str(junction),str(other)],check=True,capture_output=True)
        self.addCleanup(lambda:junction.rmdir() if junction.exists() else None)
        with self.assertRaisesRegex(ValueError,'link'):reclaim(self.settings,sealed)
        self.assertEqual((other/'keep').read_text(encoding='utf-8'),'keep')

    def test_owned_root_alias_preserves_physical_containment_and_inner_link_rejection(self):
        import subprocess
        from mygi.preprocessing.store import owned
        physical=self.root/'physical';physical.mkdir()
        child=physical/'child';child.mkdir()
        alias=self.root/'alias'
        subprocess.run(['cmd','/c','mklink','/J',str(alias),str(physical)],check=True,capture_output=True)
        self.addCleanup(lambda:alias.rmdir() if alias.exists() else None)
        self.assertEqual(owned(alias/'child',alias).resolve(),child.resolve())
        with self.assertRaisesRegex(ValueError,'escaped'):owned(alias/'child/..',alias)
        outside=self.root/'outside';outside.mkdir()
        with self.assertRaisesRegex(ValueError,'escaped'):owned(outside,alias)
        inner=physical/'linked'
        subprocess.run(['cmd','/c','mklink','/J',str(inner),str(outside)],check=True,capture_output=True)
        self.addCleanup(lambda:inner.rmdir() if inner.exists() else None)
        with self.assertRaisesRegex(ValueError,'link'):owned(alias/'linked',alias)
