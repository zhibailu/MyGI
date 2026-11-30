"""Validate real indexed scene boundaries and conservative missing fields."""

from mygi.config import load_settings
from pathlib import Path
import tempfile
import unittest

from mygi.world.instances import Reader, decode

ROOT=Path(__file__).resolve().parents[2]
INDEX=load_settings().resources/'client-data/client-windrise-sector-index-01/CAB-93480411ebb1a87ccc2ae7670ee365e8/-8540715938679787510.raw'
PAYLOAD=load_settings().resources/'client-data/client-windrise-bin-6932cb6c-01/CAB-6932cb6c5debf4514bac1e243a402cbf/3.bindata'


class InstanceChecks(unittest.TestCase):
    def test_real_sector_groups_end_exactly_at_their_index_boundaries(self):
        result=decode(INDEX,PAYLOAD)
        self.assertEqual(result['sector'],'BigWorld_1_-2')
        self.assertEqual(len(result['groups']),1607)
        self.assertEqual(len(result['instances']),16525)
        near=next(i for i in result['instances'] if i['instance_key']==58755303)
        self.assertAlmostEqual(near['position'][0],1976.3470459)
        self.assertIsNone(near['resource_key64'])
        self.assertEqual(near['resource_key32'],3079911971)
        self.assertFalse(result['geometry_resolved'])
        self.assertFalse(result['activation_resolved'])

    def test_wrong_payload_cannot_be_paired_using_a_plausible_sector_name(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts/test-runs') as temp:
            p=Path(temp)/'wrong.bin'
            p.write_bytes(PAYLOAD.read_bytes()+b'\0')
            with self.assertRaisesRegex(ValueError,'boundaries'):
                decode(INDEX,p)

    def test_invalid_varints_and_vector_masks_are_rejected(self):
        for data in (b'\x80',b'\x80\0',b'\xff\xff\xff\xff\x1f'):
            with self.assertRaises(ValueError):Reader(data).uint()
        with self.assertRaisesRegex(ValueError,'vector component'):
            Reader(b'\x08').vector()


if __name__=='__main__':
    unittest.main(verbosity=2)
