"""Lossless cache storage preserves records and survives interrupted conversion."""
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from mygi.world import holding_cache


class HoldingCacheStorageChecks(TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.record=dict(identity='sealed',source='fixture',
                         surfaces={'stand':[[1.2345678901234567,-0.0,12345.6789012345]]},
                         label='\u6c34\u9762')

    def legacy(self):
        payload=json.dumps(self.record,ensure_ascii=False,indent=2).encode('utf-8')
        (self.root/'surfaces.json').write_bytes(payload)
        return payload

    def test_new_writes_are_compressed_and_preserve_all_values(self):
        self.legacy()
        holding_cache.write_record(self.root,self.record)
        self.assertFalse((self.root/'surfaces.json').exists())
        self.assertTrue((self.root/'surfaces.json.gz').exists())
        self.assertEqual(holding_cache.read_record(self.root),self.record)

    def test_conversion_preserves_exact_original_bytes_and_is_repeatable(self):
        original=self.legacy()
        receipt=holding_cache.compress_record(self.root)
        self.assertEqual(receipt['original_bytes'],len(original))
        self.assertEqual(gzip.decompress((self.root/'surfaces.json.gz').read_bytes()),original)
        self.assertEqual(holding_cache.read_record(self.root),self.record)
        self.assertFalse((self.root/'surfaces.json').exists())
        self.assertIsNone(holding_cache.compress_record(self.root))

    def test_legacy_is_readable_and_failed_write_retains_it(self):
        original=self.legacy()
        self.assertEqual(holding_cache.read_record(self.root),self.record)
        with patch.object(holding_cache.gzip,'open',side_effect=OSError('disk full')):
            with self.assertRaisesRegex(OSError,'disk full'):
                holding_cache.write_record(self.root,dict(identity='replacement'))
        self.assertEqual((self.root/'surfaces.json').read_bytes(),original)
        self.assertEqual(holding_cache.read_record(self.root),self.record)
        self.assertFalse((self.root/'surfaces.json.gz.tmp').exists())

    def test_corrupt_compressed_record_never_silently_uses_legacy(self):
        self.legacy();(self.root/'surfaces.json.gz').write_bytes(b'broken')
        with self.assertRaises((gzip.BadGzipFile,EOFError)):
            holding_cache.read_record(self.root)
        with self.assertRaises((gzip.BadGzipFile,EOFError)):
            holding_cache.compress_record(self.root)
        self.assertTrue((self.root/'surfaces.json').exists())

    def test_conflicting_compressed_record_does_not_discard_legacy(self):
        original=self.legacy()
        (self.root/'surfaces.json.gz').write_bytes(gzip.compress(b'newer record'))
        with self.assertRaisesRegex(ValueError,'different'):
            holding_cache.compress_record(self.root)
        self.assertEqual((self.root/'surfaces.json').read_bytes(),original)

    def test_failed_conversion_verification_retains_original(self):
        from io import BytesIO
        original=self.legacy();real_open=gzip.open
        def damaged(path,mode,*args,**kwargs):
            return BytesIO(b'damaged output') if mode=='rb' else real_open(path,mode,*args,**kwargs)
        with patch.object(holding_cache.gzip,'open',side_effect=damaged):
            with self.assertRaisesRegex(ValueError,'changed original bytes'):
                holding_cache.compress_record(self.root)
        self.assertEqual((self.root/'surfaces.json').read_bytes(),original)
        self.assertFalse((self.root/'surfaces.json.gz').exists())
        self.assertFalse((self.root/'surfaces.json.gz.tmp').exists())

    def test_interrupted_conversion_can_finish_after_verified_commit(self):
        original=self.legacy()
        (self.root/'surfaces.json.gz').write_bytes(gzip.compress(original))
        holding_cache.compress_record(self.root)
        self.assertFalse((self.root/'surfaces.json').exists())
        self.assertEqual(holding_cache.read_record(self.root),self.record)
