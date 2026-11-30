"""Resource isolation: transitive water/evidence dependencies and portable paths."""
from dataclasses import replace
import json
import hashlib
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from mygi.config import Settings
from tools.resource_index import build_index, sha256, write_archive


class ResourceIndexTests(TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.settings = Settings(self.root, self.root/'resources', self.root/'data',
                                 self.root/'state', self.root/'records', self.root/'frontend/dist',
                                 self.root/'external-map', ocr_assets=self.root/'external-ocr')
        self.write('config/resource-index.toml', '''
schema = 1
storage = []
[runtime]
files = ["config/defaults.toml"]
trees = ["src/mygi"]
optional = []
[game]
files = []
optional = ["resources/hud/gliding.png"]
map_features = ["map.bin"]
ocr = ["model.onnx"]
''')
        self.write('config/defaults.toml', '[paths]')
        self.write('src/mygi/__init__.py', '')
        self.write('src/mygi/__pycache__/stale.pyc', 'exclude')
        self.write('resources/tools/dotnet-sdk10/shared/Microsoft.NETCore.App/10.0.15/runtime.dll', 'runtime')
        self.write('resources/tools/dotnet-sdk10/host/fxr/10.0.15/hostfxr.dll', 'host')
        self.write('resources/tools/dotnet-sdk10/sdk/unneeded.dll', 'sdk')
        self.write('external-map/map.bin', 'map')
        self.write('external-ocr/model.onnx', 'ocr')
        self.write('config/scenes.toml', '[scenes.demo]\npackage="demo"')
        mesh = self.write('resources/scenes/demo/meshes/demo.meshbin', 'mesh')
        original = 'Z:/old-machine/native-water.raw'
        water = self.write('resources/client-data/only-water.raw', 'water')
        self.write('resources/client-data/huge-research.bin', 'research')
        self.write('docs/resource-locations.json', json.dumps({original: 'client-data/only-water.raw'}))
        nav = self.write('resources/navigation/demo/navmesh.bin', 'nav')
        input_mesh = self.write('resources/navigation/demo/input.meshbin', 'input')
        polygons = self.write('resources/navigation/demo/polygons.json', '[]')
        build = dict(scene_geometry_sha256='scene', geometry_sha256=sha256(input_mesh),
                     navmesh_sha256=sha256(nav), polygons_sha256=sha256(polygons), profile={},
                     scene_complete=False, shape_calibrated_in_game=False,
                     water_tiles=[dict(name='water', source=original+' sha256:'+sha256(water))])
        build_path = self.write('resources/navigation/demo/build.json', json.dumps(build))
        doc = dict(schema=1, id='demo', title='demo', geometry_sha256='scene', scene_complete=False,
                   execution_blockers=[], bounds=[[0, 0, 0], [1, 1, 1]], kind='test', sources=[], summary={},
                   meshes={'mesh': dict(file='meshes/demo.meshbin', sha256=sha256(mesh))}, chunks={},
                   navigation=dict(directory='demo', scene_geometry_sha256='scene',
                                   geometry_sha256=sha256(input_mesh), metadata_sha256=sha256(build_path)))
        self.write('resources/scenes/demo/scene.json', json.dumps(doc))
        self.write('config/traveler-motion-trial.toml', 'evidence=["docs/motion.txt"]')
        self.write('docs/motion.txt', 'required evidence')

    def write(self, relative, content):
        path = self.root/relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding='utf-8')
        return path

    def test_runtime_expands_water_and_evidence_without_research_or_sdk(self):
        result = build_index(self.settings)
        self.assertTrue(result['complete'])
        targets = {f['target'] for f in result['files']}
        self.assertIn('docs/motion.txt', targets)
        self.assertIn('resources/scenes/demo/meshes/demo.meshbin', targets)
        self.assertTrue(any(t.startswith('resources/runtime-water/') for t in targets))
        self.assertFalse(any('sdk/' in t or '__pycache__' in t or 'research' in t for t in targets))
        mapping = json.loads(result['generated_files']['docs/resource-locations.json'])
        self.assertTrue(mapping['Z:/old-machine/native-water.raw'].startswith('runtime-water/'))
        self.assertNotIn(str(self.root), result['generated_files']['config/local.toml'])

    def test_holding_source_follows_selected_layer_two_configuration(self):
        self.write('config/holding-surfaces.toml', 'source="data/holding-fixture.json"')
        self.write('data/holding-fixture.json', '{"schema":1}')
        targets={row['target'] for row in build_index(self.settings,profile='preview')['files']}
        self.assertIn('data/holding-fixture.json',targets)
        (self.root/'data/holding-fixture.json').unlink()
        result=build_index(self.settings,profile='preview')
        self.assertFalse(result['complete'])
        self.assertTrue(any(row['target']=='data/holding-fixture.json' for row in result['missing']))

    def test_preview_does_not_require_game_assets(self):
        settings = replace(self.settings, ocr_assets=None, map_features=self.root/'missing-map')
        self.assertTrue(build_index(settings, profile='preview')['complete'])
        result = build_index(settings, profile='game')
        self.assertFalse(result['complete'])
        self.assertEqual(len(result['missing']), 2)

    def test_tampered_source_cannot_be_indexed_as_complete(self):
        self.write('resources/client-data/only-water.raw', 'changed')
        result = build_index(self.settings)
        self.assertFalse(result['complete'])
        self.assertEqual(len(result['mismatches']), 1)

    def test_unavailable_optional_template_does_not_invent_capability(self):
        result = build_index(self.settings)
        self.assertTrue(result['complete'])
        self.assertEqual([v['target'] for v in result['optional_absent']], ['resources/hud/gliding.png'])
        self.assertTrue(result['scenes'][0]['execution_blockers'])

    def test_missing_motion_evidence_is_required(self):
        self.write('config/traveler-motion-trial.toml', 'evidence=["docs/missing.txt"]')
        result = build_index(self.settings)
        self.assertFalse(result['complete'])
        self.assertIn('docs/missing.txt', [v['target'] for v in result['missing']])

    def test_archive_is_lossless_and_generated_paths_replace_developer_configuration(self):
        index=build_index(self.settings,profile='preview')
        index['generated_files']['config/defaults.toml']='[paths]\nportable=true\n'
        output=self.root/'release.zip';result=write_archive(index,output)
        with zipfile.ZipFile(output) as archive:
            names=archive.namelist();self.assertEqual(len(names),len(set(names)))
            self.assertEqual(archive.read('config/defaults.toml'),b'[paths]\nportable=true\n')
            manifest=json.loads(archive.read('payload-manifest.json'))
            self.assertEqual(result['unpacked_bytes'],sum(row['bytes'] for row in manifest['files']))
            for row in manifest['files']:
                data=archive.read(row['target'])
                self.assertEqual(hashlib.sha256(data).hexdigest(),row['sha256'])
                self.assertEqual(len(data),row['bytes'])
            for row in index['files']:
                if row['target'] not in index['generated_files']:
                    self.assertEqual(archive.read(row['target']),Path(row['source']).read_bytes())

    def test_archive_refuses_changed_sources_and_keeps_previous_release(self):
        index=build_index(self.settings,profile='preview');output=self.root/'release.zip'
        output.write_bytes(b'previous release')
        self.write('src/mygi/__init__.py','changed after indexing')
        with self.assertRaisesRegex(ValueError,'Resource changed'):write_archive(index,output)
        self.assertEqual(output.read_bytes(),b'previous release')

    def test_incomplete_index_cannot_be_archived(self):
        with self.assertRaisesRegex(ValueError,'incomplete'):
            write_archive(dict(complete=False),self.root/'release.zip')

    def test_compiled_package_has_no_preparation_dependencies_and_checks_payload(self):
        config=self.root/'config/resource-index.toml'
        with config.open('a',encoding='utf-8') as stream:
            stream.write('\n[surface]\nfiles=["config/defaults.toml"]\ntrees=[]\ncode_roots=[]\n')
        prefix='data/runtime/mondstadt/release'
        graph='blocks/8_-4/graphs/compact'
        record=self.write(prefix+'/'+graph+'/manifest.json',json.dumps(dict(identity='compact',selection='8_-4')))
        payload=self.write(prefix+'/'+graph+'/runtime.npz','sealed data')
        self.write(prefix+'/manifest.json',json.dumps(dict(format='navigation-package-v1',identity='release',
            graphs=[graph],default='compact',files={graph+'/manifest.json':self.sha(record),graph+'/runtime.npz':self.sha(payload)})))
        self.write('config/surface-demo.json',json.dumps(dict(package=prefix)))
        index=build_index(self.settings,profile='surface')
        self.assertTrue(index['complete'])
        self.assertFalse(any(r['target'].startswith(('resources/','state/')) for r in index['files']))
        self.assertIn(prefix,index['generated_files']['config/surface-demo.json'])
        payload.write_text('changed',encoding='utf-8')
        changed=build_index(self.settings,profile='surface')
        self.assertFalse(changed['complete']);self.assertEqual(len(changed['mismatches']),1)

    @staticmethod
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
