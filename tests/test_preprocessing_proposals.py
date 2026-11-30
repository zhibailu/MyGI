"""Batching is a memory schedule, never a motion or candidate restriction."""
from unittest import TestCase
import numpy as np
from mygi.preprocessing.actions.proposals import pack,pack_batches


class ProposalBatches(TestCase):
    def test_packs_own_reused_generator_buffers_during_lookahead(self):
        edges=np.empty((2,2),np.int64)
        points=np.arange(24,dtype=float).reshape(8,3)
        def batches():
            for offset in (0,4):
                edges[:]=np.arange(offset,offset+4).reshape(2,2)
                yield pack(edges,points[edges][:,None],[0],[1],np.zeros((2,1,5)))
        actual=pack_batches(batches())
        np.testing.assert_array_equal(actual['edges'],np.arange(8).reshape(4,2))
        from mygi.preprocessing.validation import check_phase_links
        check_phase_links(actual,points)

    def test_all_fields_match_monolithic_pack_across_batch_boundaries(self):
        rng=np.random.default_rng(510)
        points=rng.integers(-3,4,(19,5,3)).astype(float)
        points[1]=points[0,::-1];points[3]=points[0];points[5]=points[5,0]
        points[7,2]=points[7,1]
        paths=np.stack([points[:,:-1],points[:,1:]],axis=2)
        edges=rng.integers(0,100,(19,2));modes=[0,5,4,0]
        flags=np.tile([0,1,1,0],(19,1));flags[3]=[1,0,0,1]
        metrics=rng.random((19,4,5));resources=rng.random((19,4,3))
        normals=rng.random((19,4));missing=rng.integers(0,2,(19,4))
        def part(lo,hi):
            return pack(edges[lo:hi],paths[lo:hi],modes,flags[lo:hi],metrics[lo:hi],
                        resources[lo:hi],normals[lo:hi],missing[lo:hi])
        expected=part(0,19)
        for cuts in ([0,1,2,3,6,10,19],[0,0,19,19],[0,19]):
            actual=pack_batches(part(lo,hi) for lo,hi in zip(cuts,cuts[1:]))
            self.assertEqual(expected.keys(),actual.keys())
            for key in expected:np.testing.assert_array_equal(actual[key],expected[key],err_msg=key)

    def test_default_columns_and_empty_input(self):
        for n in (0,1,7):
            edges=np.zeros((n,2),int);paths=np.zeros((n,2,2,3))
            expected=pack(edges,paths,[0,5],[0,1],np.zeros((n,2,5)))
            actual=pack_batches(iter([expected]))
            for key in expected:np.testing.assert_array_equal(actual[key],expected[key],err_msg=key)

    def test_different_constant_batches_remain_distinct(self):
        def part(value):
            return pack([[0,1]],[[[[0,0,0],[1,0,0]]]],[0],[0],np.zeros((1,1,5)),
                        resources=np.full((1,1,3),value),normal_y=value)
        actual=pack_batches(iter([part(0),part(2)]))
        np.testing.assert_array_equal(actual['resource_metrics'],[[0,0,0],[2,2,2]])
        np.testing.assert_array_equal(actual['normal_y'],[0,2])


    def test_streamed_proofs_match_monolithic_rejection_and_source_ids(self):
        import tempfile
        from pathlib import Path
        from mygi.preprocessing.certify import certify,certify_batches
        from mygi.preprocessing.media import certify as medium
        from mygi.preprocessing.index import compact
        from mygi.world.holding import HoldingModel
        from mygi.config import load_settings
        from mygi.world.water_support import WaterSurface
        from mygi.navigation.surface.contracts import AIR
        from test_geometry_backends import scene_for
        import trimesh
        wall=trimesh.creation.box([.4,4,4]);wall.apply_translation([2,1,0])
        scene=scene_for([wall]);body=HoldingModel.load(load_settings().project).body
        states=np.array([[0,0,0],[1,0,0],[3,0,0],[0,0,1],[3,0,1]],float)
        edges=np.array([[0,1],[0,2],[0,3],[3,4],[1,0],[0,1]])
        paths=states[edges][:,None,:,:]
        def part(lo,hi):return pack(edges[lo:hi],paths[lo:hi],[0],[AIR],np.zeros((hi-lo,1,5)))
        g=part(0,len(edges));g['source_edges']=np.arange(len(edges))
        water=WaterSurface(np.array([[0,1]]),np.array([3.]))
        with tempfile.TemporaryDirectory() as temporary:
            checks=medium(water,g,certify(scene,g,body,Path(temporary)/'whole',lambda *a,**k:None),body,.76)
            expected=compact(g,checks['accepted'])
            self.assertGreater(int(checks['passed']),0);self.assertGreater(int(checks['rejected']),0)
            for cuts in ([0,1,3,6],[0,0,6,6],[0,6]):
                actual,totals,constraints=certify_batches(scene,(part(a,b) for a,b in zip(cuts,cuts[1:])),
                    states,body,water,.76,Path(temporary)/'packs',['walk'],lambda *a,**k:None)
                for key in expected:np.testing.assert_array_equal(actual[key],expected[key],err_msg=key)
                self.assertEqual(constraints,[AIR])
                for key in totals:self.assertEqual(totals[key],int(checks[key]))
            self.assertEqual(list((Path(temporary)/'packs').iterdir()),[])


    def test_native_span_table_matches_independent_numpy_row_sort(self):
        from mygi.preprocessing.storage import row_table
        rng=np.random.default_rng(730)
        for width in (3,7):
            table=rng.integers(-9,10,(15000,width)).astype(float)
            table[100:400]=table[:300]
            table[1,0]=-0.;table[2,0]=0.
            expected,inverse=np.unique(table,axis=0,return_inverse=True)
            actual,refs=row_table(table)
            np.testing.assert_array_equal(actual,expected)
            np.testing.assert_array_equal(refs,inverse)
