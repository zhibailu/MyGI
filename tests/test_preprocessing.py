"""Production preparation boundaries and aggregate publication failure cases."""
from dataclasses import replace
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from mygi.config import load_settings
from mygi.preprocessing import compile_package, activate_package
from mygi.preprocessing.store import digest, file_digest
from tools.resource_index import python_sources
import test_surface_layers as fixtures


class PreprocessingChecks(TestCase):
    setUp = fixtures.SurfaceLayerChecks.setUp
    source = fixtures.SurfaceLayerChecks.source
    build = fixtures.SurfaceLayerChecks.build

    def configure(self, sources):
        config = self.root/'config'
        config.mkdir(exist_ok=True)
        (config/'surface-build.json').write_text(json.dumps(dict(default='fixture',
            sources=[str(p) for p in sources], surface_cell_metres=8., guidance_step_metres=.01)),
            encoding='utf-8')
        (config/'surface-demo.json').write_text('{"package":"previous"}', encoding='utf-8')
        return replace(self.settings, project=self.root)

    def package(self):
        source, _ = self.source()
        completed = self.build(source)
        settings = self.configure([completed])
        with patch('mygi.preprocessing.package.compile_world', return_value={}):
            package = compile_package(settings, settings.data/'runtime', progress=lambda *a, **k: None)
        return settings, completed, package

    def test_runtime_import_closure_excludes_preparation_and_execution(self):
        project = load_settings().project
        files = python_sources(project, ['mygi.surface_app'])
        relative = [p.relative_to(project/'src').as_posix() for p in files]
        self.assertFalse(any(p.startswith(('mygi/preprocessing/', 'mygi/runtime/',
                                          'mygi/control/', 'mygi/perception/')) for p in relative))
        self.assertIn('mygi/navigation/surface/contracts.py', relative)
        self.assertIn('mygi/world/path_checks.py', relative)

    def test_certified_override_cannot_smuggle_a_retained_historical_source(self):
        source, _ = self.source()
        completed = self.build(source)
        manifest = source/'manifest.json'
        meta = json.loads(manifest.read_text(encoding='utf-8'))
        meta.update(selection='historical', geometry_ready=False, pending=3)
        manifest.write_text(json.dumps(meta), encoding='utf-8')
        settings = self.configure([source])
        before = (self.root/'config/surface-demo.json').read_bytes()
        with patch('mygi.preprocessing.package.compile_world') as world:
            with self.assertRaisesRegex(ValueError, 'fully certified.*historical'):
                compile_package(settings, settings.data/'runtime', source_directory=completed)
            with self.assertRaisesRegex(ValueError, 'fully certified.*historical'):
                compile_package(settings, settings.data/'runtime', source_directories=[completed, source])
            world.assert_not_called()
        self.assertEqual((self.root/'config/surface-demo.json').read_bytes(), before)

    def test_activation_rejects_unfinished_graph_even_with_consistent_checksums(self):
        settings, completed, package = self.package()
        manifest = package/'manifest.json'
        meta = json.loads(manifest.read_text(encoding='utf-8'))
        graph_manifest = package/meta['graphs'][0]/'manifest.json'
        graph = json.loads(graph_manifest.read_text(encoding='utf-8'))
        graph.update(geometry_ready=False, pending=1)
        graph_manifest.write_text(json.dumps(graph), encoding='utf-8')
        meta['files'][graph_manifest.relative_to(package).as_posix()] = file_digest(graph_manifest)
        meta['identity'] = digest(meta['files'])
        manifest.write_text(json.dumps(meta), encoding='utf-8')
        renamed = package.with_name(meta['identity'])
        package.rename(renamed)
        before = {p: p.read_bytes() for p in (self.root/'config').glob('*.json')}
        with self.assertRaisesRegex(ValueError, 'unfinished graph'):
            activate_package(settings, renamed, source_directory=completed)
        self.assertTrue(all(p.read_bytes() == content for p, content in before.items()))

    def test_activation_checks_integrity_before_updating_any_configuration(self):
        settings, completed, package = self.package()
        meta = json.loads((package/'manifest.json').read_text(encoding='utf-8'))
        # Change only this package's hard link, without touching its build cache.
        data = package/meta['graphs'][0]/'runtime.npz'
        content = data.read_bytes()
        data.unlink()
        data.write_bytes(content+b'changed')
        before = {p: p.read_bytes() for p in (self.root/'config').glob('*.json')}
        with self.assertRaisesRegex(ValueError, 'fingerprint'):
            activate_package(settings, package, source_directory=completed)
        self.assertTrue(all(p.read_bytes() == content for p, content in before.items()))

    def test_record_replace_retries_transient_lock_and_preserves_previous_on_failure(self):
        from mygi.preprocessing.store import write_json
        p=self.root/'record.json'
        write_json(p,{'version':1})
        replace=Path.replace;attempts=[]
        def locked_once(source,target):
            attempts.append(1)
            if len(attempts)<3:raise PermissionError('temporary reader lock')
            return replace(source,target)
        with patch.object(Path,'replace',locked_once),patch('mygi.preprocessing.store.time.sleep'):
            write_json(p,{'version':2})
        self.assertEqual(json.loads(p.read_text(encoding='utf-8')),{'version':2})
        with patch.object(Path,'replace',side_effect=PermissionError('persistent lock')), \
             patch('mygi.preprocessing.store.time.sleep'):
            with self.assertRaises(PermissionError):write_json(p,{'version':3})
        self.assertEqual(json.loads(p.read_text(encoding='utf-8')),{'version':2})
