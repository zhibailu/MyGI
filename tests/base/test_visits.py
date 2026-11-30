from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from mygi.perception.flowers import FlowerBox, FlowerTracker
from mygi.tasks.visits import PointLedger


class LedgerTests(unittest.TestCase):
    def make(self, directory):
        return PointLedger(Path(directory)/'visits.json',[dict(id=1,x=0,z=0),dict(id=2,x=1,z=0)])

    def test_completion_and_failure_have_separate_counts(self):
        with TemporaryDirectory() as tmp:
            ledger = self.make(tmp)
            tracker = FlowerTracker()
            track = tracker.update([FlowerBox(930,500,990,600,.4)],None)[0]
            ledger.begin(1)
            ledger.finish(1,dict(id=1,status='simulated_reached'),track=track,
                position=SimpleNamespace(x=0,z=0),prompt={'text':'F'},evidence='a.png')
            tracker.mark_done(track)
            ledger.begin(2)
            ledger.finish(2,dict(id=2,status='visual_not_found'))
            self.assertEqual(len(ledger.records),1)
            self.assertEqual(len(ledger.outcomes),2)
            self.assertEqual(ledger.pending,[])
            with self.assertRaises(ValueError):
                ledger.begin(1)

    def test_failed_disk_commit_does_not_consume_point_or_track(self):
        with TemporaryDirectory() as tmp:
            ledger = self.make(tmp)
            track = FlowerTracker().update([FlowerBox(930,500,990,600,.4)],None)[0]
            ledger.begin(1)
            with patch('mygi.tasks.visits.write_json',side_effect=OSError('disk full')):
                with self.assertRaises(OSError):
                    ledger.finish(1,dict(id=1,status='simulated_reached'),track=track,
                        position=SimpleNamespace(x=0,z=0),prompt={'text':'F'},evidence='a.png')
            self.assertEqual(ledger.records,[])
            self.assertEqual(ledger.outcomes,[])
            self.assertTrue(ledger.is_running(1))
            self.assertFalse(track.done)

    def test_target_prompt_without_visual_track_can_complete_contact(self):
        with TemporaryDirectory() as tmp:
            ledger = self.make(tmp)
            ledger.begin(1)
            ledger.finish(1,dict(id=1,status='simulated_reached'),
                position=SimpleNamespace(x=0,z=0),prompt={'text':'F'},evidence='a.png')
            self.assertEqual(len(ledger.records),1)
            self.assertIsNone(ledger.records[0]['plant_id'])
