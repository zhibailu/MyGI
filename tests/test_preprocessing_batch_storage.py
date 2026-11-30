"""Cleanup retains maintenance sources and never follows storage links."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from mygi.preprocessing.batch.storage import release_intermediates, release_scratch, deduplicate, DiskAdmission, block_lease,recover_temporary
from mygi.preprocessing.store import complete, digest, write_json


class StorageLifecycleChecks(TestCase):
    def test_crash_recovery_releases_only_uncommitted_payloads_under_exclusive_lease(self):
        settings=SimpleNamespace(surface_graphs=self.root,data=self.root.parent/'data',preparation_state=self.root.parent/'state')
        pending=self.block/'baselines/.pending-crashed';pending.mkdir(parents=True)
        (pending/'payload').write_bytes(b'partial')
        sealed=self.block/'baselines'/('a'*64);sealed.mkdir();(sealed/'payload').write_bytes(b'valid')
        with block_lease(settings,'fixture'):
            with self.assertRaises(OSError):
                with block_lease(settings,'fixture'):self.fail('Two block writers admitted')
            receipt=recover_temporary(settings,'fixture')
        self.assertEqual(receipt,[dict(path=str(pending),bytes=7)])
        self.assertTrue(sealed.exists());self.assertFalse(pending.exists())
        with block_lease(settings,'fixture'):self.assertEqual(recover_temporary(settings,'fixture'),[])

    def test_output_volumes_all_participate_in_capacity_admission(self):
        settings=SimpleNamespace(surface_graphs=self.root,data=self.root.parent/'data',preparation_state=self.root.parent/'state')
        record=self.root.parent/'record';record.mkdir()
        disk=DiskAdmission(settings,record,dict(fixture=1),dict(fixture=1),100)
        with patch.object(disk,'volumes',return_value={'first':dict(free_bytes=1000),'second':dict(free_bytes=150)}),patch.object(disk,'future',return_value=40):
            room,volumes=disk.room(100,['fixture'])
        self.assertEqual(room,10);self.assertEqual(volumes['first']['room_bytes'],860)

    def test_unseen_small_output_does_not_inherit_a_host_memory_baseline(self):
        record=Path(self.temp.name)/'disk-prediction';record.mkdir()
        disk=DiskAdmission(self.settings,record,dict(small=5),dict(small=5))
        disk.samples={'measured':dict(polygons=10,triangles=10,peak_private_bytes=100_000_000)}
        estimate=disk.estimate('small')
        self.assertGreaterEqual(estimate,50_000_000)
        self.assertLess(estimate,101_000_000)
        from mygi.preprocessing.batch.resources import GIB,estimate_peak
        self.assertGreaterEqual(estimate_peak(5,disk.samples,GIB,triangles=5),GIB)

    def setUp(self):
        self.temp = TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)/'graphs'
        self.block = self.root/'fixture';self.block.mkdir(parents=True)
        self.settings = SimpleNamespace(surface_graphs=self.root,preparation_source=lambda p:p)

    def stage(self, kind):
        inputs = dict(stage=kind)
        path = self.block/digest(inputs);path.mkdir()
        (path/'graph.npz').write_bytes(kind.encode())
        complete(path, inputs, ['graph.npz'])
        return path

    def index(self, candidate, key='current'):
        inputs = dict(selection=key)
        path = self.block/'indexes'/digest(inputs);path.mkdir(parents=True)
        (path/'index.npz').write_bytes(b'index')
        complete(path, inputs, ['index.npz'], schema=3,format='phase-layers-v1',
                 geometry_ready=True,pending=0,source_candidates=str(candidate))
        return path

    def test_only_disposable_stages_are_removed_and_repeat_is_safe(self):
        surfaces=self.stage('surfaces');ground=self.stage('ground');air=self.stage('air')
        index=self.index(air)
        # Disabled capability caches are not garbage merely because not selected.
        dormant=self.block/'actions/swim/dormant';dormant.mkdir(parents=True)
        (dormant/'graph.npz').write_bytes(b'restore me')
        removed=release_intermediates(self.settings,index)
        self.assertEqual({r['path'] for r in removed},{str(surfaces),str(ground)})
        self.assertTrue(air.exists());self.assertTrue(index.exists());self.assertTrue(dormant.exists())
        self.assertEqual(release_intermediates(self.settings,index),[])

    def test_historical_candidate_source_and_unsealed_stage_survive(self):
        surfaces=self.stage('surfaces');ground=self.stage('ground');air=self.stage('air')
        self.index(ground,'historical');index=self.index(air)
        (surfaces/'manifest.json').unlink()
        self.assertEqual(release_intermediates(self.settings,index),[])
        self.assertTrue(surfaces.exists());self.assertTrue(ground.exists())

    def test_bad_seal_or_external_candidate_prevents_reclamation(self):
        surfaces=self.stage('surfaces');air=self.stage('air');index=self.index(air)
        (air/'graph.npz').write_bytes(b'corrupted')
        with self.assertRaisesRegex(ValueError,'Damaged immutable stage'):
            release_intermediates(self.settings,index)
        self.assertTrue(surfaces.exists())
        meta=json.loads((index/'manifest.json').read_text(encoding='utf-8'))
        meta['source_candidates']=str(self.root.parent/'outside')
        write_json(index/'manifest.json',meta)
        self.assertEqual(release_intermediates(self.settings,index),[])
        self.assertTrue(surfaces.exists())

    def test_scratch_is_owned_and_released_separately_from_results(self):
        worker=self.root/'worker';scratch=worker/'scratch';scratch.mkdir(parents=True)
        (scratch/'temporary.npz').write_bytes(b'scratch')
        (worker/'result.json').write_bytes(b'result')
        self.assertEqual(release_scratch(worker),7)
        self.assertTrue((worker/'result.json').exists())
        self.assertEqual(release_scratch(worker),0)
        scratch.mkdir();(scratch/'linked').write_bytes(b'x')
        with patch.object(Path,'is_junction',side_effect=lambda:True):
            with self.assertRaisesRegex(ValueError,'link'):release_scratch(worker)
        self.assertTrue(scratch.exists())

    def test_exact_dedup_preserves_seals_and_survives_unlinking_one_name(self):
        import os
        from mygi.preprocessing.store import verify_stage
        air=self.stage('air');index=self.index(air)
        twin=self.block/'actions/swim'/digest(dict(stage='action'));twin.mkdir(parents=True)
        (twin/'graph.npz').write_bytes(b'air')
        complete(twin,dict(stage='action'),['graph.npz'])
        before=(twin/'manifest.json').read_bytes()
        links=deduplicate(self.settings,index)
        self.assertTrue(links)
        self.assertTrue(os.path.samefile(air/'graph.npz',twin/'graph.npz'))
        self.assertEqual((twin/'manifest.json').read_bytes(),before)
        (air/'graph.npz').unlink()
        verify_stage(twin)

    def test_disk_reservation_tracks_future_growth_and_keeps_high_water(self):
        settings=SimpleNamespace(surface_graphs=self.root,data=self.root.parent/'data',preparation_state=self.root.parent/'state')
        record=self.root.parent/'record';record.mkdir()
        disk=DiskAdmission(settings,record,dict(fixture=1),dict(fixture=1),100)
        disk.begin('fixture')
        (self.block/'payload').write_bytes(b'x'*40)
        self.assertEqual(disk.future('fixture'),60)
        (self.block/'payload').unlink()
        disk.observe('fixture',{})
        self.assertEqual(disk.samples['fixture']['peak_private_bytes'],40)

    def test_holding_output_is_part_of_the_block_disk_growth(self):
        settings=SimpleNamespace(surface_graphs=self.root,data=self.root.parent/'data',preparation_state=self.root.parent/'state')
        record=self.root.parent/'record';record.mkdir()
        disk=DiskAdmission(settings,record,dict(fixture=1),dict(fixture=1),100)
        disk.begin('fixture')
        holding=settings.preparation_state/'holding-surfaces/mondstadt/fixture';holding.mkdir(parents=True)
        (holding/'surfaces.json.gz').write_bytes(b'x'*40)
        self.assertEqual(disk.future('fixture'),60)

    def test_ntfs_link_limit_starts_another_group_without_failing_or_losing_data(self):
        from mygi.preprocessing.store import verify_stage
        air=self.stage('air');index=self.index(air)
        twin=self.block/'actions/swim'/digest(dict(stage='action'));twin.mkdir(parents=True)
        (twin/'graph.npz').write_bytes(b'air');complete(twin,dict(stage='action'),['graph.npz'])
        error=OSError('too many hard links');error.winerror=1142
        with patch('mygi.preprocessing.batch.storage.os.link',side_effect=error):
            self.assertEqual(deduplicate(self.settings,index),[])
        verify_stage(twin);verify_stage(air)
        self.assertFalse(list(self.block.rglob('*.pending-link')))

    def test_disk_growth_is_measured_at_phase_boundaries_and_after_restart(self):
        settings=SimpleNamespace(surface_graphs=self.root,data=self.root.parent/'data',preparation_state=self.root.parent/'state')
        record=self.root.parent/'record';record.mkdir()
        phase=record/'blocks/fixture/phase.json';phase.parent.mkdir(parents=True)
        phase.write_bytes(b'inputs')
        disk=DiskAdmission(settings,record,dict(fixture=1),dict(fixture=1),100)
        with patch('mygi.preprocessing.batch.storage.block_bytes',side_effect=[0,40,70,70,80]) as measure:
            disk.begin('fixture')
            self.assertEqual(disk.future('fixture'),60)
            for _ in range(20):self.assertEqual(disk.future('fixture'),60)
            self.assertEqual(measure.call_count,2)
            import os
            before=phase.stat().st_mtime_ns
            os.utime(phase,ns=(before+1_000_000,before+1_000_000))
            self.assertEqual(disk.future('fixture'),30)
            self.assertEqual(measure.call_count,3)
            disk.begin('fixture')
            self.assertEqual(disk.future('fixture'),90)
            self.assertEqual(measure.call_count,5)
