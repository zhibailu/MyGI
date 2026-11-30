"""Offline decoder rejects unknown builds and malformed metadata reads."""
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location(
    'native_names', Path(__file__).resolve().parents[1] / 'tools/client-probe/native_names.py')
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)


class NativeNamesTests(unittest.TestCase):
    def test_actual_mscorlib_cipher_anchor(self):
        # Local encrypted bytes; plaintext is independently known from the runtime library.
        self.assertEqual(native.decode_name(bytes.fromhex('224d4a760e654b9e'), 0, 0x08000000), 'mscorlib')

    def test_truncated_and_negative_reads_fail(self):
        for data, section, index in [(b'1234567', 0, 0x08000000), (b'12345678', -1, 0x08000000)]:
            with self.subTest(section=section), self.assertRaises(ValueError):
                native.decode_name(data, section, index)

    def test_sentinel_and_empty_names(self):
        self.assertEqual(native.decode_name(b'', 0, 0xffffffff), '')
        self.assertEqual(native.decode_name(b'', 0, 0), '')

    def test_unknown_build_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'CN 7.2'):
            native.recover(b'other executable', b'other metadata')

    def test_index_is_unsigned(self):
        for index in (-1, 1 << 32):
            with self.subTest(index=index), self.assertRaises(ValueError):
                native.decode_name(b'', 0, index)
