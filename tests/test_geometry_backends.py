"""Actual CPU/CUDA parity, including contacts and closed source colliders."""
import importlib.util
from pathlib import Path
from unittest import TestCase, skipUnless
from unittest.mock import patch, PropertyMock
import numpy as np
import trimesh

from mygi.world.geometry import TriangleScene
from mygi.world.geometry_backend import GeometryExecution, parse_device


def scene_for(meshes):
    scene = TriangleScene.__new__(TriangleScene)
    scene.directory, scene.kind, scene.loaded = Path('.'), 'collision', {}
    tiles = []
    for i,mesh in enumerate(meshes):
        key = str(i)
        tiles.append(dict(file=key,bounds=mesh.bounds.tolist(),pieces=[dict(name=key,triangles=len(mesh.faces))]))
        scene.loaded[key] = mesh
    scene.index = dict(tiles=tiles,activation='test')
    return scene


class DeviceContractChecks(TestCase):
    def test_submission_wave_follows_the_selected_device(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from mygi.world.geometry_backend.execution import device_rows
        device=Mock(side_effect=lambda index:SimpleNamespace(attributes={
            'MultiProcessorCount':(3,108)[index],'MaxThreadsPerMultiProcessor':(1536,2048)[index]}))
        cp=SimpleNamespace(cuda=SimpleNamespace(Device=device))
        self.assertEqual(device_rows(cp,0),4608)
        self.assertEqual(device_rows(cp,1),221184)

    def test_device_validation_and_cpu_identity(self):
        self.assertIsNone(parse_device('cpu'))
        self.assertEqual(parse_device('cuda:0'),0)
        for value in ['gpu','cuda','cuda:-1','cuda:00',None]:
            with self.assertRaises(ValueError):parse_device(value)
        scene = object()
        with GeometryExecution() as execution:
            self.assertIs(execution.scene(scene),scene)
            self.assertEqual(execution.evidence()['scenes'],[])


@skipUnless(importlib.util.find_spec('cupy'),'optional CUDA dependencies not installed')
class GeometryBackendChecks(TestCase):
    def setUp(self):
        floor=trimesh.creation.box([20,.2,20]);floor.apply_translation([0,-.1,0])
        wall=trimesh.creation.box([.2,7,12]);wall.apply_translation([3,3.5,0])
        box=trimesh.creation.box([2,2,2]);box.apply_translation([-3,1,0])
        self.cpu=scene_for([floor,wall,box])
        self.execution=self.enterContext(GeometryExecution('cuda:0'))
        self.gpu=self.execution.scene(self.cpu)

    def test_static_capsules_random_contacts_and_solid_interiors(self):
        rng=np.random.default_rng(7321)
        roots=rng.uniform([-9,-2,-9],[9,7,9],(2048,3))
        roots[:5]=[[0,0,0],[0,-1e-5,0],[0,1e-5,0],[-3,.2,0],[3,.2,0]]
        start,end=roots+[0,.2,0],roots+[0,1.36,0]
        np.testing.assert_array_equal(self.cpu.capsules_clear_mask(start,end,.2,tolerance=1e-6),
            self.gpu.capsules_clear_mask(start,end,.2,tolerance=1e-6))

    def test_continuous_sweep_random_vertical_stationary_and_crossing(self):
        rng=np.random.default_rng(914)
        starts=rng.uniform([-8,-1,-8],[8,6,8],(1800,3))
        ends=starts+rng.uniform(-4,4,starts.shape)
        ends[::11,[0,2]]=starts[::11,[0,2]]
        ends[::13]=starts[::13]
        starts[:4]=[[0,0,0],[0,0,0],[0,0,0],[-3,.2,0]]
        ends[:4]=[[2,0,0],[5,0,0],[0,4,0],[-3,4,0]]
        np.testing.assert_array_equal(self.cpu.swept_capsules_clear_mask(starts,ends,.2,1.56),
            self.gpu.swept_capsules_clear_mask(starts,ends,.2,1.56))

    def test_rays_preserve_every_source_hit_and_coordinates(self):
        rng=np.random.default_rng(281)
        starts=rng.uniform([-10,-2,-10],[10,8,10],(1100,3))
        ends=rng.uniform([-10,-2,-10],[10,8,10],(1100,3))
        a,b=self.cpu.segments(starts,ends),self.gpu.segments(starts,ends)
        for left,right in zip(a,b):
            self.assertEqual([(x.geometry_file,x.face,x.geometry_name) for x in left],
                             [(x.geometry_file,x.face,x.geometry_name) for x in right])
            np.testing.assert_allclose([x.position for x in left],[x.position for x in right],rtol=0,atol=1e-10)

    def test_invalid_input_never_becomes_a_pass(self):
        for scene in (self.cpu,self.gpu):
            with self.assertRaises(ValueError):scene.segments([[0,0,0]],[[0,0,0]])
            with self.assertRaises(ValueError):scene.capsules_clear_mask([[0,0,0]],[[0,1,0]],.2,tolerance=.3)
            with self.assertRaises(ValueError):scene.swept_capsules_clear_mask([[np.nan,0,0]],[[0,1,0]],.2,1.56)

    def test_solid_rays_keep_exact_hit_counts_at_vertices_edges_and_large_coordinates(self):
        rng=np.random.default_rng(20261129)
        for mesh in (trimesh.creation.box([3,.02,5]),
                     trimesh.creation.icosphere(subdivisions=2),
                     trimesh.creation.annulus(r_min=.5,r_max=2,height=3)):
            mesh.apply_translation([2600.,200.,-800.])
            cpu=scene_for([mesh]);gpu=self.execution.scene(cpu)
            points=np.vstack((rng.uniform(mesh.bounds[0]-1,mesh.bounds[1]+1,(1200,3)),
                              mesh.vertices,mesh.triangles_center))
            offsets=np.array([0.,1e-12,-1e-12,1e-8,-1e-8,1e-6,-1e-6])
            points=np.vstack([points+[0,d,0] for d in offsets])
            vectors=np.tile([1.,np.sqrt(2.),np.sqrt(3.)],(len(points),1))
            starts=np.vstack((points,points));vectors=np.vstack((vectors,-vectors))
            expected=TriangleScene._solid_ray_owners(mesh,starts,vectors)
            with gpu._query('solid_ray_test'):
                actual=gpu._solid_ray_owners(mesh,starts,vectors)
            np.testing.assert_array_equal(np.bincount(expected,minlength=len(starts)),
                                          np.bincount(actual,minlength=len(starts)))
            np.testing.assert_array_equal(cpu.solid_mask(points),gpu.solid_mask(points))

    def test_solid_candidate_batches_preserve_union_and_open_surface_semantics(self):
        box=trimesh.creation.box([4,4,4])
        other=box.copy();other.apply_translation([2,0,0])
        open_mesh=trimesh.Trimesh([[20,0,0],[20,5,0],[20,0,5]],[[0,1,2]],process=False)
        cpu=scene_for([box,other,open_mesh]);gpu=self.execution.scene(cpu)
        points=np.random.default_rng(29).uniform([-5,-3,-3],[25,6,6],(2000,3))
        with patch.object(gpu,'pair_batch',7),patch.object(gpu,'pair_capacity',11):
            np.testing.assert_array_equal(cpu.solid_mask(points),gpu.solid_mask(points))
        np.testing.assert_array_equal(cpu.solid_mask([]),gpu.solid_mask([]))
        with self.assertRaises(ValueError):gpu.solid_mask([[0,np.inf,0]])

    def test_merged_closed_components_keep_nested_union_and_source_bounds(self):
        rng=np.random.default_rng(912)
        meshes=[]
        for i in range(40):
            m=trimesh.creation.box(rng.uniform(.3,4,3))
            m.apply_translation(rng.uniform(-6,6,3)+[2600,200,-800]);meshes.append(m)
        cpu=scene_for(meshes);gpu=self.execution.scene(cpu)
        points=np.vstack([rng.uniform([-9,-9,-9],[9,9,9],(5000,3))+[2600,200,-800],
                          *[m.vertices for m in meshes],*[m.triangles_center for m in meshes]])
        solids,tree=cpu._solids
        ids,counts=tree.intersection_v(points,points)
        expected=np.column_stack((np.repeat(np.arange(len(points)),counts.astype(np.intp)),ids))
        actual_ids,owners=gpu._solid_candidates(solids,points)
        actual=np.column_stack((owners,actual_ids))
        expected=expected[np.lexsort(expected[:,::-1].T)]
        actual=actual[np.lexsort(actual[:,::-1].T)]
        np.testing.assert_array_equal(actual,expected)
        np.testing.assert_array_equal(cpu.solid_mask(points),gpu.solid_mask(points))
        with patch.object(gpu,'pair_batch',101),patch.object(gpu,'pair_capacity',1009):
            np.testing.assert_array_equal(cpu.solid_mask(points),gpu.solid_mask(points))

    def test_submission_budgets_and_deferred_timing_preserve_every_query(self):
        from mygi.world.path_checks import swept_clear
        from mygi.world.holding import HoldingModel
        from mygi.config import load_settings
        body=HoldingModel.load(load_settings().project).body
        rng=np.random.default_rng(3345)
        paths=rng.uniform([-8,-1,-8],[8,5,8],(311,3,3))
        expected=swept_clear(self.cpu,paths,body)
        with patch.object(self.gpu,'query_batch',17),patch.object(self.gpu,'pair_batch',7):
            np.testing.assert_array_equal(swept_clear(self.gpu,paths,body),expected)
        with patch.object(self.gpu,'query_batch',4096):
            np.testing.assert_array_equal(swept_clear(self.gpu,paths,body),expected)
        evidence=self.gpu.evidence()
        self.assertGreater(evidence['kernels']['sweep_clear']['calls'],0)
        self.assertGreater(evidence['kernel_seconds'],0.)
        self.assertEqual(self.gpu._events,[])

    def test_support_random_multitile_stationary_and_reversed(self):
        rng=np.random.default_rng(37)
        starts=rng.uniform([-9,-.5,-9],[9,.5,9],(1400,3))
        ends=starts+rng.uniform(-3,3,starts.shape);ends[:,1]=starts[:,1]
        ends[::11]=starts[::11]
        expected=self.cpu.ground_support_mask(starts,ends,.78,52.5)
        np.testing.assert_array_equal(self.gpu.ground_support_mask(starts,ends,.78,52.5),expected)
        # An uneven, tiny submission budget exercises every split and the tail.
        with patch.object(self.gpu,'support_batch',17):
            np.testing.assert_array_equal(self.gpu.ground_support_mask(starts,ends,.78,52.5),expected)
        np.testing.assert_array_equal(self.gpu.ground_support_mask(ends,starts,.78,52.5),
                                     self.cpu.ground_support_mask(ends,starts,.78,52.5))

    def test_support_subcell_hole_and_steep_upper_surface(self):
        def floor(left=-2,right=2,y=0):
            return trimesh.Trimesh([[left,y,-2],[left,y,2],[right,y,2],[right,y,-2]],
                                  [[0,1,2],[0,2,3]],process=False)
        sliver=trimesh.Trimesh([[.06,.02,-1],[.06,.02,1],[.14,.2,1],[.14,.2,-1]],
                             [[0,1,2],[0,2,3]],process=False)
        for meshes in ([floor(right=.06),floor(left=.14)],[floor(),sliver]):
            cpu=scene_for(meshes);gpu=self.execution.scene(cpu)
            np.testing.assert_array_equal(cpu.ground_support_mask([[0,0,0]],[[.2,0,0]],.78,52.5),[False])
            np.testing.assert_array_equal(gpu.ground_support_mask([[0,0,0]],[[.2,0,0]],.78,52.5),[False])
        shift=np.array([2600.,200.,-800.]);mesh=floor();mesh.apply_translation(shift)
        cpu=scene_for([mesh]);gpu=self.execution.scene(cpu)
        starts=np.array([[-1,0,0],[1,0,0],[0,0,0]])+shift
        ends=np.array([[1,0,0],[-1,0,0],[0,0,0]])+shift
        np.testing.assert_array_equal(gpu.ground_support_mask(starts,ends,.78,52.5),[True]*3)

    def test_spatial_bounds_match_exhaustive_faces_with_padding_duplicates_and_empty(self):
        from mygi.world.geometry_backend.spatial import TriangleBVH
        cp=self.gpu.cp
        rng=np.random.default_rng(20261128)
        for n in (0,1,4,5,257,1001):
            centers=rng.uniform(-20,20,(n,1,3))
            triangles=centers+rng.uniform(-2,2,(n,3,3))
            if n>4:
                triangles[1:4]=triangles[0]  # Morton ties and repeated surfaces.
                triangles[4,:,1]=3.        # Exactly flat bounds.
            triangles += [2600.,200.,-800.]
            with cp.cuda.Device(0):
                tree=TriangleBVH(cp,cp.asarray(triangles),self.gpu._launch)
                a=rng.uniform([-25,-25,-25],[25,25,25],(173,3))+[2600.,200.,-800.]
                b=a+rng.uniform(0,12,a.shape)
                if n:
                    a[:3]=triangles[:1].min(axis=1)
                    b[:3]=a[:3]  # Inclusive contacts with zero-volume queries.
                dl,du=cp.asarray(a),cp.asarray(b)
                counts=cp.empty(len(a),cp.int64);empty=cp.empty(0,cp.int64)
                self.gpu._launch('bvh_boxes',len(a),(*tree.arguments(),dl,du,np.int32(len(a)),
                    empty,empty,counts,np.int32(0)))
                counts=cp.asnumpy(counts)
                offsets=np.r_[np.int64(0),np.cumsum(counts)]
                faces=cp.empty(int(offsets[-1]),cp.int64)
                self.gpu._launch('bvh_boxes',len(a),(*tree.arguments(),dl,du,np.int32(len(a)),
                    cp.asarray(offsets),faces,empty,np.int32(1)))
                faces=cp.asnumpy(faces)
                low=triangles.min(axis=1);high=triangles.max(axis=1)
                for i,(lower,upper) in enumerate(zip(a,b)):
                    expected=np.flatnonzero(np.all((upper>=low)&(lower<=high),axis=1))
                    np.testing.assert_array_equal(np.sort(faces[offsets[i]:offsets[i+1]]),expected)

    def test_open_scene_queries_do_not_use_cpu_triangle_index(self):
        # CPU remains available for containment and coincident-hit ordering,
        # neither of which is needed by these distinct open planes.
        meshes=[]
        for y in (0.,2.,4.):
            meshes.append(trimesh.Trimesh([[-5,y,-5],[0,y,5],[5,y,-5]],[[0,1,2]],process=False))
        cpu=scene_for(meshes);gpu=self.execution.scene(cpu)
        starts=np.array([[.3,5.,.6],[1.,3.,.2],[-1.,1.,-.3]])
        ends=starts-[0,6,0]
        expected=cpu.segments(starts,ends)
        support_start=np.array([[-.3,0,0],[.4,0,.2]])
        support_end=support_start+[.1,0,.1]
        support=cpu.ground_support_mask(support_start,support_end,.78,52.5)
        capsules=cpu.capsules_clear_mask(starts,starts+[0,1,0],.2)
        sweeps=cpu.swept_capsules_clear_mask(starts,ends,.2,1.56)
        # Materialize CPU topology before forbidding spatial dispatch.
        cpu.solid_mask(starts)
        with patch.object(trimesh.Trimesh,'triangles_tree',new_callable=PropertyMock,
                          side_effect=AssertionError('CPU triangle index used')):
            actual=gpu.segments(starts,ends)
            np.testing.assert_array_equal(gpu.ground_support_mask(support_start,support_end,.78,52.5),support)
            np.testing.assert_array_equal(gpu.capsules_clear_mask(starts,starts+[0,1,0],.2),capsules)
            np.testing.assert_array_equal(gpu.swept_capsules_clear_mask(starts,ends,.2,1.56),sweeps)
        for a,b in zip(expected,actual):
            self.assertEqual([(h.geometry_file,h.face) for h in a],[(h.geometry_file,h.face) for h in b])

    def test_device_pair_batches_preserve_global_owners_under_small_memory_budget(self):
        rng=np.random.default_rng(2918)
        triangles=rng.uniform(-2,2,(257,3,3))
        mesh=trimesh.Trimesh(triangles.reshape(-1,3),np.arange(771).reshape(-1,3),process=False)
        gpu=self.execution.scene(scene_for([mesh]));cp=gpu.cp
        lower=rng.uniform(-3,2,(19,3));upper=lower+.4
        lower[::4]=-3;upper[::4]=3
        selected=rng.permutation(19)[::2].astype(np.int64)
        with cp.cuda.Device(0):
            tree=gpu._index(gpu.index['tiles'][0]);dl,du=cp.asarray(lower),cp.asarray(upper)
            # A working-set budget must split batches, never cap one query's
            # coverage, even when that query alone exceeds the preferred size.
            with patch.object(cp.cuda.runtime,'memGetInfo',return_value=(16384,1<<30)):
                batches=[(cp.asnumpy(f),cp.asnumpy(o)) for f,o in gpu._pairs(tree,dl,du,selected)]
        self.assertGreater(len(batches),1)
        faces=np.concatenate([a for a,b in batches]);owners=np.concatenate([b for a,b in batches])
        lo,hi=triangles.min(axis=1),triangles.max(axis=1)
        self.assertTrue(set(owners)<=set(selected))
        for owner in selected:
            expected=np.flatnonzero(np.all((upper[owner]>=lo)&(lower[owner]<=hi),axis=1))
            np.testing.assert_array_equal(np.sort(faces[owners==owner]),expected)

    def test_fused_rays_keep_dense_hits_and_near_edge_tolerances(self):
        meshes=[]
        for y in np.linspace(-1,1,97):
            meshes.append(trimesh.Trimesh([[-1,y,-1],[0,y,1],[1,y,-1]],[[0,1,2]],process=False))
        # Keep the near-edge ray inside the tile bounds, so the original
        # triangle tolerance rather than tile admission decides its hits.
        meshes.append(trimesh.Trimesh([[-3,-2,-3],[-3,2,-2],[-2,0,-3]],[[0,1,2]],process=False))
        cpu=scene_for([trimesh.util.concatenate(meshes)]);gpu=self.execution.scene(cpu)
        starts=np.array([[0.,2.,0.],[0.,2.,-1.],[0.,2.,-1.-5e-10]])
        ends=starts-[0,4,0]
        expected,actual=cpu.segments(starts,ends),gpu.segments(starts,ends)
        self.assertEqual(len(actual[0]),97)
        self.assertEqual(len(actual[2]),97)
        for a,b in zip(expected,actual):
            self.assertEqual([(h.geometry_file,h.face) for h in a],[(h.geometry_file,h.face) for h in b])
            np.testing.assert_allclose([h.distance for h in a],[h.distance for h in b],rtol=0,atol=1e-12)

    def test_ray_pruning_keeps_exhaustive_hits_at_edges_and_near_parallel_planes(self):
        rng=np.random.default_rng(151129)
        triangles=rng.uniform(-3,3,(257,3,3))
        # Thin, repeated, axis-aligned and degenerate faces are all retained in
        # the source; pruning must not silently substitute a mesh cleanup.
        triangles[:4]=np.array([[[-1,0,-1],[1,0,-1],[0,0,1]]]*4)
        triangles[4,:,1]=[0.,1e-10,2e-10]
        triangles[5]=0.
        for shift in (np.array([2600.,200.,-800.]),np.array([1e8,-1e8,1e8])):
            t=triangles+shift
            mesh=trimesh.Trimesh(t.reshape(-1,3),np.arange(t.size//3).reshape(-1,3),process=False)
            gpu=self.execution.scene(scene_for([mesh]));cp=gpu.cp
            starts=rng.uniform(-5,5,(331,3));ends=rng.uniform(-5,5,(331,3))
            starts[:7]=[[0,1,-1],[0,-1,-1],[0,1,-1-5e-10],[0,1,0],[0,1e-9,-2],[-1,0,-1],[0,1,0]]
            ends[:7]=[[0,-1,-1],[0,1,-1],[0,-1,-1-5e-10],[0,1e-9,0],[0,-1e-9,2],[1,0,1],[0,-1e-9,0]]
            starts+=shift;ends+=shift
            lower=np.minimum(starts,ends)-1e-8;upper=np.maximum(starts,ends)+1e-8
            with cp.cuda.Device(0):
                tree=gpu._index(gpu.index['tiles'][0]);ds,de=cp.asarray(starts),cp.asarray(ends)
                owners=np.repeat(np.arange(len(starts)),len(t)).astype(np.int64)
                faces=np.tile(np.arange(len(t)),len(starts)).astype(np.int64)
                distances=cp.empty(len(faces),cp.float64)
                gpu._launch('segment_hits',len(faces),(tree.triangles,ds,de,cp.asarray(owners),cp.asarray(faces),np.int32(len(faces)),distances))
                hit=np.isfinite(cp.asnumpy(distances))
                overlap=np.all((upper[owners]>=t.min(axis=1)[faces])&(lower[owners]<=t.max(axis=1)[faces]),axis=1)
                expected=set(zip(owners[hit&overlap],faces[hit&overlap]))
                found=set()
                for f,o in gpu._pairs(tree,cp.asarray(lower),cp.asarray(upper),np.arange(len(starts)),rays=(ds,de)):
                    d=cp.empty(len(f),cp.float64)
                    gpu._launch('segment_hits',len(f),(tree.triangles,ds,de,o,f,np.int32(len(f)),d))
                    hit=np.isfinite(cp.asnumpy(d));fo,ow=cp.asnumpy(f),cp.asnumpy(o)
                    found.update(zip(ow[hit],fo[hit]))
                self.assertTrue(expected)
                self.assertEqual(expected,found)
