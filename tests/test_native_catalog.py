import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location(
    'native_catalog', Path(__file__).resolve().parents[1] / 'tools/client-probe/native_catalog.py')
catalog = importlib.util.module_from_spec(spec)
spec.loader.exec_module(catalog)


class NativeCatalogTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'outputs').mkdir()
        self.literals = self.root / 'literals.json'
        self.write(self.literals, [dict(index=1, value='ClimbHor')])
        self.write(self.root / 'manifest.json', dict(kind='native-metadata', status='succeeded',
            configuration=dict(literals_sha256=hashlib.sha256(self.literals.read_bytes()).hexdigest()),
            outputs={'types':'outputs/types.json','method-names':'outputs/methods.json',
                     'climbing-code-references':'outputs/refs.json'}))
        self.write(self.root / 'outputs/types.json', [dict(index=0, namespace='World', name='Motion',
            record_offset=20, method_start=0, method_count=2)])
        self.write(self.root / 'outputs/methods.json', [dict(index=j, name=name, code_rva=4096,
            record_offset=100+j*26) for j,name in enumerate(['Climb','SharedClimb'])])
        self.write(self.root / 'outputs/refs.json', [dict(instruction_rva=4100, function_rva=4096,
                                                       literal=dict(index=1, value='ClimbHor'))])
        self.database = self.root / 'catalog.sqlite'

    def write(self, path, value):
        path.write_text(json.dumps(value), encoding='utf-8')

    def test_portable_query_preserves_shared_code_and_ownership(self):
        bodies = self.root / 'bodies'
        bodies.mkdir()
        text = '// decompiler output, not original source\nvoid climb(void) {}\n'
        (bodies / '1000.c').write_bytes(text.encode('utf-8'))
        catalog.build(self.root, self.literals, self.database, bodies=bodies)
        (bodies / '1000.c').unlink()
        self.assertEqual(len(catalog.query(self.database, type_id=0)), 2)
        result = catalog.query(self.database, rva=4096)
        self.assertEqual([m['name'] for m in result['methods']], ['Climb','SharedClimb'])
        self.assertEqual(result['literals'][0]['value'], 'ClimbHor')
        self.assertEqual(result['body']['pseudocode'], text)
        self.assertEqual(result['body']['sha256'], hashlib.sha256(text.encode()).hexdigest())
        self.assertEqual(catalog.query(self.database, search='ClimbHor')[0]['kind'], 'literal')
        self.assertEqual(catalog.query(self.database, search='Climb" OR "NoSuchTerm'), [])

    def test_wrong_literal_source_and_overwrite_are_rejected(self):
        catalog.build(self.root, self.literals, self.database)
        with self.assertRaises(FileExistsError):
            catalog.build(self.root, self.literals, self.database)
        self.write(self.literals, [dict(index=1, value='Unrelated')])
        with self.assertRaisesRegex(ValueError, 'differs'):
            catalog.build(self.root, self.literals, self.root / 'bad.sqlite')
        self.assertFalse((self.root / 'bad.sqlite').exists())
