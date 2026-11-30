"""Release transport restores exact bytes and rejects corrupt or unsafe input."""
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
import zipfile


SCRIPT = Path(__file__).resolve().parents[1]/'tools/Restore-Runtime.ps1'


@skipUnless(shutil.which('powershell'), 'Windows PowerShell is required')
class RuntimeRestoreChecks(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.parts = self.root/'download'
        self.parts.mkdir()
        self.destination = self.root/'installed'

    def prepare(self, files):
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
            for name, content in files.items():
                archive.writestr(name, content)
        payload = stream.getvalue()
        manifest = dict(format='mygi-download-v1', archive_bytes=len(payload),
                        archive_sha256=hashlib.sha256(payload).hexdigest(), parts=[])
        for number, start in enumerate(range(0, len(payload), 100), 1):
            data = payload[start:start+100]
            name = f'runtime.zip.part{number:03}'
            (self.parts/name).write_bytes(data)
            manifest['parts'].append(dict(name=name, bytes=len(data),
                                          sha256=hashlib.sha256(data).hexdigest()))
        (self.parts/'download.json').write_text(json.dumps(manifest), encoding='utf-8')

    def restore(self):
        result = subprocess.run(['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass',
                                 '-File', str(SCRIPT), '-ArchiveDirectory', str(self.parts),
                                 '-Destination', str(self.destination)], capture_output=True,
                                text=True, encoding='utf-8', errors='replace', timeout=30)
        self.assertEqual(list(self.root.glob('.mygi-install-*')), [])
        return result

    def test_restores_multiple_parts_and_cleans_intermediate_archive(self):
        files = {'data/runtime/example/runtime.npz': bytes(range(256))*4,
                 'config/surface-demo.json': b'{"package":"example"}'}
        self.prepare(files)
        result = self.restore()
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
        for name, content in files.items():
            self.assertEqual((self.destination/name).read_bytes(), content)

    def test_corrupt_part_does_not_install_or_delete_downloads(self):
        self.prepare({'data/runtime/example/data': b'original'})
        part = next(self.parts.glob('*.part*'))
        part.write_bytes(b'corrupt')
        self.assertNotEqual(self.restore().returncode, 0)
        self.assertFalse(self.destination.exists())
        self.assertTrue(part.exists())

    def test_archive_cannot_escape_destination(self):
        self.prepare({'../escaped.txt': b'forbidden'})
        self.assertNotEqual(self.restore().returncode, 0)
        self.assertFalse(self.destination.exists())
        self.assertFalse((self.root/'escaped.txt').exists())

    def test_existing_installation_is_untouched(self):
        self.prepare({'keep': b'replacement'})
        self.destination.mkdir()
        (self.destination/'keep').write_bytes(b'existing')
        self.assertNotEqual(self.restore().returncode, 0)
        self.assertEqual((self.destination/'keep').read_bytes(), b'existing')
