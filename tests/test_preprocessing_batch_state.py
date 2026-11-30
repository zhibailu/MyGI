"""Live state stays coherent during Windows snapshot replacement."""
import json
import errno
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread, Event
from unittest import TestCase,skipUnless
from unittest.mock import patch

from mygi.preprocessing.batch.state import read
from mygi.preprocessing.store import write_json


class StateSnapshotChecks(TestCase):
    @skipUnless(os.name=='nt','Windows file sharing contract')
    def test_writer_waits_for_short_lived_windows_reader(self):
        with TemporaryDirectory() as temporary:
            path=Path(temporary)/'grant.json';write_json(path,dict(token='old'))
            blocked=Event();errors=[]
            from mygi.preprocessing.store import time as publisher_time
            sleep=publisher_time.sleep
            def pause(seconds):
                blocked.set();sleep(seconds)
            def writer():
                try:write_json(path,dict(token='new'))
                except BaseException as error:errors.append(error)
            with path.open('r',encoding='utf-8') as old,patch('mygi.preprocessing.store.time.sleep',side_effect=pause):
                thread=Thread(target=writer);thread.start()
                self.assertTrue(blocked.wait(2),'Expected replacement to wait for open reader')
                self.assertEqual(json.load(old),dict(token='old'))
            thread.join(5)
            self.assertFalse(thread.is_alive())
            self.assertEqual(errors,[])
            self.assertEqual(read(path),dict(token='new'))

    def test_concurrent_reader_observes_only_complete_commits(self):
        with TemporaryDirectory() as temporary:
            path=Path(temporary)/'phase.json';write_json(path,dict(value=0,mirror=0))
            errors=[]
            def writer():
                try:
                    for i in range(100):write_json(path,dict(value=i,mirror=i))
                except BaseException as error:errors.append(error)
            thread=Thread(target=writer);thread.start()
            try:
                for _ in range(500):
                    snapshot=read(path);self.assertEqual(snapshot['value'],snapshot['mirror'])
            finally:thread.join()
            self.assertEqual(errors,[])
            self.assertEqual(read(path),dict(value=99,mirror=99))

    def test_missing_and_corrupt_state_are_not_silently_accepted(self):
        with TemporaryDirectory() as temporary:
            path=Path(temporary)/'grant.json'
            with self.assertRaises(FileNotFoundError):read(path)
            path.write_text('{incomplete',encoding='utf-8')
            with self.assertRaises(json.JSONDecodeError):read(path)

    def test_transient_sharing_failure_is_bounded_and_does_not_change_content(self):
        with TemporaryDirectory() as temporary:
            path=Path(temporary)/'grant.json';write_json(path,dict(token='valid'))
            payload=path.read_bytes();error=PermissionError('sharing violation');error.winerror=32
            with patch.object(Path,'read_bytes',side_effect=[error,payload]),patch('mygi.preprocessing.batch.state.time.sleep'):
                self.assertEqual(read(path),dict(token='valid'))
            with patch.object(Path,'read_bytes',side_effect=error) as opened,patch('mygi.preprocessing.batch.state.time.sleep'):
                with self.assertRaises(PermissionError):read(path)
                self.assertEqual(opened.call_count,8)

    @skipUnless(os.name=='nt','Windows CRT error mapping')
    def test_crt_access_error_without_winerror_is_retried(self):
        with patch.object(Path,'read_bytes',side_effect=[PermissionError(errno.EACCES,'Denied'),b'{"token":"valid"}']),patch('mygi.preprocessing.batch.state.time.sleep'):
            self.assertEqual(read('grant.json'),dict(token='valid'))
