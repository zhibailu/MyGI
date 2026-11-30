"""Resident GPU spatial traversal and exact predicates, retaining source ownership."""
from functools import lru_cache
import math
import time
import numpy as np
import trimesh

from ..geometry import TriangleScene
from .kernels import SOURCE, NAMES
from .spatial import SOURCE as SPATIAL_SOURCE, NAMES as SPATIAL_NAMES, TriangleBVH, BoundsBVH
from .execution import CudaWork
from .segments import SegmentHits, TileHits, materialize, first_contacts


@lru_cache(maxsize=None)
def runtime(index):
    try:
        import cupy as cp
    except ImportError as exc:
        raise RuntimeError('CUDA preprocessing requires the preprocessing-cuda dependency group') from exc
    if index >= cp.cuda.runtime.getDeviceCount():
        raise ValueError(f'CUDA device {index} does not exist')
    with cp.cuda.Device(index):
        names = (*NAMES, *SPATIAL_NAMES)
        module = cp.RawModule(code=SOURCE+SPATIAL_SOURCE, options=('--std=c++17', '--fmad=false'), name_expressions=names)
        functions = {name:module.get_function(name) for name in names}
        cp.cuda.get_current_stream().synchronize()
    return cp, functions


class CudaScene(CudaWork, TriangleScene):
    """Same scene query contract; only geometric arithmetic changes device."""
    @staticmethod
    def preflight(index):
        runtime(index)

    def __init__(self, source, index):
        self.cpu = source
        self.directory, self.index, self.kind, self.loaded = source.directory, source.index, source.kind, source.loaded
        cp, functions = runtime(index)
        CudaWork.__init__(self, cp, functions, index)
        self.triangles = {}
        self.spatial = {}
        self.solid_scene = None

    def _mesh(self, tile):
        key = tile['file']
        if key not in self.triangles:
            self.triangles[key] = self._upload(np.asarray(self._tile(tile).triangles, np.float64))
        return self.triangles[key]

    def _index(self, tile=None):
        if tile is None and len(self.index['tiles']) == 1:
            return self._index(self.index['tiles'][0])
        key = tile['file'] if tile is not None else '_support_merged'
        if key not in self.spatial:
            at = time.perf_counter()
            if tile is None and key not in self.triangles:
                self.triangles[key] = self.cp.concatenate([self._mesh(t) for t in self.index['tiles']])
            triangles = self._mesh(tile) if tile is not None else self.triangles[key]
            self.spatial[key] = TriangleBVH(self.cp, triangles, self._launch)
            self.cp.cuda.get_current_stream().synchronize()
            self.metrics['spatial_build_seconds'] += time.perf_counter()-at
        return self.spatial[key]

    def _pairs(self, tree, lower, upper, selected, *, rays=None):
        """Enumerate complete GPU candidates, then parallelize per-face predicates.

        Only the small per-query counts cross to the host for memory budgeting.
        Face/owner lists and rejected ray hits never leave device memory.
        """
        empty=self.cp.empty(0,self.cp.int64)
        name='bvh_pairs' if rays is None else 'bvh_rays'
        extra=() if rays is None else rays
        for offset in range(0,len(selected),self.pair_batch):
            batch=self._upload(selected[offset:offset+self.pair_batch].astype(np.int64))
            counts_device=self.cp.empty(len(batch),self.cp.int64)
            self._launch(name,len(batch),(*tree.arguments(),lower,upper,batch,np.int32(len(batch)),
                empty,empty,empty,counts_device,np.int32(0),*extra))
            counts=self._download(counts_device)
            begin=0
            while begin<len(batch):
                capacity=max(1,min(self.pair_capacity,self.cp.cuda.runtime.memGetInfo()[0]//128))
                cumulative=np.cumsum(counts[begin:])
                length=max(1,int(np.searchsorted(cumulative,capacity,side='right')))
                end=begin+length;offsets=np.r_[np.int64(0),np.cumsum(counts[begin:end])]
                count=int(offsets[-1])
                if count:
                    faces=self.cp.empty(count,self.cp.int64);owners=self.cp.empty(count,self.cp.int64)
                    self._launch(name,length,(*tree.arguments(),lower,upper,batch[begin:end],np.int32(length),
                        self._upload(offsets),faces,owners,empty,np.int32(1),*extra))
                    self.metrics['pairs']+=count
                    yield faces,owners
                begin=end

    def solid_mask(self, points):
        with self._query('solid_mask'):
            points=np.asarray(points,dtype=float).reshape(-1,3)
            if not np.isfinite(points).all():raise ValueError('Expected finite XYZ points')
            inside=np.zeros(len(points),bool)
            solids,_=self.cpu._solids
            if not solids or not len(points):return inside
            ids,owners=self._solid_candidates(solids,points)
            if not len(ids):return inside
            # A single merged traversal replaces one synchronous CUDA query per
            # closed component. Pair-local owners retain union/nesting semantics.
            if self.solid_scene is None:
                mesh=trimesh.util.concatenate(solids)
                face_solids=np.repeat(np.arange(len(solids)),[len(m.faces) for m in solids])
                self.solid_scene=(mesh,self._upload(face_solids.astype(np.int64)))
            mesh,face_solids=self.solid_scene
            origins=np.tile(points[owners],(2,1))
            direction=np.array([1.,np.sqrt(2.),np.sqrt(3.)])
            directions=np.repeat([direction,-direction],len(owners),axis=0)
            pair_solids=np.tile(ids,2).astype(np.int64)
            hits=self._merged_solid_ray_owners(mesh,solids,pair_solids,face_solids,origins,directions)
            parity=np.bincount(hits,minlength=len(origins)).reshape(2,-1)%2==1
            accepted=parity[0].copy()
            # The unchanged CPU solid-angle refinement handles disagreeing
            # opposite rays. No approximate parity result is accepted here.
            ambiguous=np.flatnonzero(parity[0]!=parity[1])
            for solid in np.unique(ids[ambiguous]):
                selected=ambiguous[ids[ambiguous]==solid]
                accepted[selected]=TriangleScene._inside_solid(solids[int(solid)],points[owners[selected]])
            np.logical_or.at(inside,owners,accepted)
            return inside

    def _solid_candidates(self,solids,points):
        """Same inclusive source bounds as the CPU R-tree, traversed on device."""
        key='_solid_bounds'
        if key not in self.spatial:
            self.spatial[key]=BoundsBVH(self.cp,self._upload(np.asarray([m.bounds for m in solids])),self._launch)
        locations=self._upload(points);ids=[];owners=[]
        for faces,rows in self._pairs(self.spatial[key],locations,locations,np.arange(len(points))):
            ids.append(self._download(faces));owners.append(self._download(rows))
        if not ids:return np.empty(0,np.int64),np.empty(0,np.int64)
        return np.concatenate(ids),np.concatenate(owners)

    @property
    def _solids(self):
        return self.cpu._solids

    def _inside_solid(self,mesh,points):
        return TriangleScene._inside_solid(mesh,points,self._solid_ray_owners)

    def _merged_solid_ray_owners(self,mesh,solids,pair_solids,face_solids,origins,directions):
        key='_closed_components'
        if key not in self.spatial:
            at=time.perf_counter()
            self.spatial[key]=TriangleBVH(self.cp,self._upload(mesh.triangles),self._launch)
            self.cp.cuda.get_current_stream().synchronize()
            self.metrics['spatial_build_seconds']+=time.perf_counter()-at
        tree=self.spatial[key]
        boxes=np.asarray([m.bounds for m in solids])[pair_solids]
        bounds=TriangleScene._ray_bounds(origins,directions,boxes)
        dl,du=self._upload(bounds[:,:3]),self._upload(bounds[:,3:])
        squared=np.einsum('ij,ij->i',directions,directions)
        starts=origins-directions*(1e-6/squared)[:,None]
        extent=np.maximum(np.abs(boxes[:,0]-origins),np.abs(boxes[:,1]-origins))
        ends=origins+directions*(1+np.linalg.norm(extent,axis=1)/np.sqrt(squared))[:,None]
        ds,de,solid_ids=self._upload(starts),self._upload(ends),self._upload(pair_solids)
        results=[]
        for faces,owners in self._pairs(tree,dl,du,np.arange(len(origins)),rays=(ds,de)):
            keep=face_solids[faces]==solid_ids[owners]
            faces,owners=self._download(faces[keep]),self._download(owners[keep])
            at=time.perf_counter()
            results.append(TriangleScene._solid_ray_hits(mesh,origins,directions,faces,owners))
            self.metrics['cpu_geometry_seconds']+=time.perf_counter()-at
        return np.concatenate(results) if results else np.empty(0,dtype=int)

    def _solid_ray_owners(self,mesh,origins,directions):
        key=('solid',id(mesh))
        if key not in self.spatial:
            at=time.perf_counter()
            self.spatial[key]=TriangleBVH(self.cp,self._upload(mesh.triangles),self._launch)
            self.cp.cuda.get_current_stream().synchronize()
            self.metrics['spatial_build_seconds']+=time.perf_counter()-at
        tree=self.spatial[key]
        bounds=TriangleScene._ray_bounds(origins,directions,mesh.bounds)
        dl,du=self._upload(bounds[:,:3]),self._upload(bounds[:,3:])
        # A hit is allowed slightly behind the ray origin by the shared forward
        # dot rule. The other endpoint encloses the entire solid in a sphere.
        # Existing conservative ray-box padding also retains face-edge hits.
        squared=np.einsum('ij,ij->i',directions,directions)
        starts=origins-directions*(1e-6/squared)[:,None]
        extent=np.maximum(np.abs(mesh.bounds[0]-origins),np.abs(mesh.bounds[1]-origins))
        ends=origins+directions*(1+np.linalg.norm(extent,axis=1)/np.sqrt(squared))[:,None]
        ds,de=self._upload(starts),self._upload(ends)
        results=[]
        for faces,owners in self._pairs(tree,dl,du,np.arange(len(origins)),rays=(ds,de)):
            ids,owners=self._download(faces),self._download(owners)
            at=time.perf_counter()
            results.append(TriangleScene._solid_ray_hits(mesh,origins,directions,ids,owners))
            self.metrics['cpu_geometry_seconds']+=time.perf_counter()-at
        return np.concatenate(results) if results else np.empty(0,dtype=int)

    def ground_support_mask(self, starts, ends, extent, max_slope):
        starts, ends = np.asarray(starts, float).reshape(-1, 3), np.asarray(ends, float).reshape(-1, 3)
        if (starts.shape != ends.shape or not np.isfinite([starts,ends]).all() or
                not math.isfinite(extent) or extent<=0 or not math.isfinite(max_slope) or not 0<=max_slope<90):
            raise ValueError('Expected finite foot spans, positive association extent and ground slope')
        with self._query('ground_support_mask'):
            result = np.zeros(len(starts),bool)
            tiles = self.index['tiles']
            if not tiles or not len(starts):return result
            tree = self._index()
            triangles = tree.triangles
            lower, upper = np.minimum(starts,ends)-[0,extent,0], np.maximum(starts,ends)+[0,extent,0]
            for offset in range(0,len(starts),self.support_batch):
                stop=min(len(starts),offset+self.support_batch)
                dl,du=self._upload(lower[offset:stop]),self._upload(upper[offset:stop])
                counts_device=self.cp.empty(stop-offset,self.cp.int64)
                empty=self.cp.empty(0,self.cp.int64)
                self._launch('bvh_boxes',stop-offset,(*tree.arguments(),dl,du,np.int32(stop-offset),
                    empty,empty,counts_device,np.int32(0)))
                counts=self._download(counts_device)
                self.metrics['pairs']+=int(counts.sum())
                # Reserve exact worst-case event storage, then split by budget.
                sizes=2+2*counts+counts*(counts-1)//2
                capacity=max(1,self.cp.cuda.runtime.memGetInfo()[0]//4)
                begin=0
                while begin<len(counts):
                    memory=np.cumsum(sizes[begin:]*8+counts[begin:]*48)
                    length=int(np.searchsorted(memory,capacity,side='right'))
                    if length==0:
                        # A single extreme upper-envelope query can exceed the
                        # card. Preserve exact CPU semantics without truncation.
                        i=offset+begin;at=time.perf_counter()
                        result[i]=self.cpu.ground_support_mask(starts[i:i+1],ends[i:i+1],extent,max_slope)[0]
                        self.metrics['cpu_geometry_seconds']+=time.perf_counter()-at
                        self.metrics['support_memory_refinements']=self.metrics.get('support_memory_refinements',0)+1
                        begin+=1;continue
                    end=begin+length
                    offsets=np.r_[np.int64(0),np.cumsum(counts[begin:end])]
                    event_offsets=np.r_[np.int64(0),np.cumsum(sizes[begin:end])]
                    n=end-begin
                    faces=self.cp.empty(int(offsets[-1]),self.cp.int64)
                    device_offsets=self._upload(offsets)
                    self._launch('bvh_boxes',n,(*tree.arguments(),dl[begin:end],du[begin:end],np.int32(n),
                        device_offsets,faces,empty,np.int32(1)))
                    output=self.cp.empty(n,self.cp.int32)
                    self._launch('support_clear',n,(triangles,self._upload(starts[offset+begin:offset+end]),
                        self._upload(ends[offset+begin:offset+end]),device_offsets,
                        faces,self.cp.empty(len(faces)*5,self.cp.float64),self._upload(event_offsets),
                        self.cp.empty(int(event_offsets[-1]),self.cp.float64),np.int32(n),np.float64(extent),
                        np.float64(math.cos(math.radians(max_slope))),output))
                    result[offset+begin:offset+end]=self._download(output).astype(bool)
                    begin=end
            return result

    def capsules_clear_mask(self, starts, ends, radius, *, tolerance=.005):
        starts, ends = np.asarray(starts, float).reshape(-1, 3), np.asarray(ends, float).reshape(-1, 3)
        if (starts.shape != ends.shape or not np.isfinite([starts, ends]).all()
                or not math.isfinite(radius) or radius <= 0):
            raise ValueError('Expected finite capsule axes and positive radius')
        if not math.isfinite(tolerance) or not 0 <= tolerance < radius:
            raise ValueError('Expected numerical tolerance below capsule radius')
        lengths = np.linalg.norm(ends-starts, axis=1)
        if np.any(lengths <= 1e-9) or not np.isfinite(lengths).all():
            raise ValueError('Segment length must be positive and finite')
        with self._query('capsules_clear_mask'):
            clear = ~self.solid_mask((starts+ends)/2)
            ds, de = self._upload(starts), self._upload(ends)
            output = self._upload(clear.astype(np.int32))
            lower, upper = np.minimum(starts, ends)-radius, np.maximum(starts, ends)+radius
            dl,du=self._upload(lower),self._upload(upper)
            for tile in self.index['tiles']:
                low, high = np.asarray(tile['bounds'])
                selected = np.flatnonzero(clear & np.all((upper >= low) & (lower <= high), axis=1))
                if not len(selected):
                    continue
                tree = self._index(tile)
                for faces,owners in self._pairs(tree,dl,du,selected):
                    self._launch('capsule_clear',len(faces),(tree.triangles,ds,de,owners,faces,np.int32(len(faces)),
                        np.float64(radius),np.float64(tolerance),np.float64(trimesh.constants.tol.zero),output))
            return self._download(output).astype(bool)

    def swept_capsules_clear_mask(self, starts, ends, radius, height, *, tolerance=1e-6):
        starts, ends = np.asarray(starts, float).reshape(-1, 3), np.asarray(ends, float).reshape(-1, 3)
        if starts.shape != ends.shape or not np.isfinite([starts, ends]).all() or not 0 < radius < height/2:
            raise ValueError('Expected finite body translations and capsule dimensions')
        if not 0 <= tolerance < radius:
            raise ValueError('Invalid geometric tolerance')
        with self._query('swept_capsules_clear_mask'):
            clear = ~self.solid_mask(starts+[0, height/2, 0])
            vertical = np.linalg.norm((ends-starts)[:, [0, 2]], axis=1) < 1e-9
            ids = np.flatnonzero(vertical)
            if len(ids):
                bottom, top = starts[ids].copy(), starts[ids].copy()
                bottom[:, 1] = np.minimum(starts[ids, 1], ends[ids, 1])+radius
                top[:, 1] = np.maximum(starts[ids, 1], ends[ids, 1])+height-radius
                clear[ids] &= self.capsules_clear_mask(bottom, top, radius, tolerance=tolerance)
            ds, de, output = self._upload(starts), self._upload(ends), self._upload(clear.astype(np.int32))
            lower = np.minimum(starts, ends)-[radius, 0, radius]
            upper = np.maximum(starts, ends)+[radius, height, radius]
            dl,du=self._upload(lower),self._upload(upper)
            for tile in self.index['tiles']:
                low, high = np.asarray(tile['bounds'])
                selected = np.flatnonzero(clear & ~vertical & np.all((upper >= low) & (lower <= high), axis=1))
                if not len(selected):
                    continue
                tree = self._index(tile)
                for faces,owners in self._pairs(tree,dl,du,selected):
                    self._launch('sweep_clear',len(faces),(tree.triangles,ds,de,owners,faces,np.int32(len(faces)),
                        np.float64(radius),np.float64(height),np.float64(tolerance),
                        np.float64(trimesh.constants.tol.zero),output))
            return self._download(output).astype(bool)

    def first_contacts(self,starts,ends):
        hits=self.segment_hits(starts,ends);at=time.perf_counter()
        result=first_contacts(self.cpu,starts,ends,hits,self.metrics)
        self.metrics['materialization_seconds']=self.metrics.get('materialization_seconds',0.)+time.perf_counter()-at
        return result

    def segments(self, starts, ends):
        hits=self.segment_hits(starts,ends);at=time.perf_counter()
        result=materialize(self.cpu,starts,ends,hits,self.metrics)
        self.metrics['materialization_seconds']=self.metrics.get('materialization_seconds',0.)+time.perf_counter()-at
        return result

    def segment_hits(self, starts, ends):
        starts, ends = np.asarray(starts, float).reshape(-1, 3), np.asarray(ends, float).reshape(-1, 3)
        if starts.shape != ends.shape or not np.isfinite([starts, ends]).all():
            raise ValueError('Expected matching finite XYZ segments')
        delta = ends-starts
        lengths = np.linalg.norm(delta, axis=1)
        if np.any(lengths <= 1e-9) or not np.isfinite(lengths).all():
            raise ValueError('Segment length must be positive and finite')
        with self._query('segments'):
            lower, upper = np.minimum(starts, ends), np.maximum(starts, ends)
            ds, de = self._upload(starts), self._upload(ends)
            dl,du=self._upload(lower-1e-8),self._upload(upper+1e-8)
            results = SegmentHits(len(starts))
            for tile_index,tile in enumerate(self.index['tiles']):
                low, high = np.asarray(tile['bounds'])
                selected = np.flatnonzero(np.all((upper >= low) & (lower <= high), axis=1))
                if not len(selected):
                    continue
                tree = self._index(tile)
                for faces,owners in self._pairs(tree,dl,du,selected,rays=(ds,de)):
                    distances=self.cp.empty(len(faces),self.cp.float64)
                    self._launch('segment_hits',len(faces),(tree.triangles,ds,de,owners,faces,np.int32(len(faces)),distances))
                    hits=self.cp.flatnonzero(self.cp.isfinite(distances))
                    if not len(hits):continue
                    faces,owners,distances=(self._download(a[hits]) for a in (faces,owners,distances))
                    results.tiles.append(TileHits(tile_index,owners,faces,distances))
            return results

    def evidence(self):
        with self.cp.cuda.Device(self.device_index):
            self.cp.cuda.get_current_stream().synchronize()
            self._collect()
            resident=sum(t.bounds.nbytes+t.boxes.nbytes+t.order.nbytes for t in self.spatial.values())
            return dict(self.metrics, device=f'cuda:{self.device_index}',
                        submission=dict(query_batch=self.query_batch, pair_batch=self.pair_batch,
                                        pair_capacity=self.pair_capacity, support_batch=self.support_batch),
                        spatial_resident_bytes=resident,
                        accelerated=['spatial_index','capsule_clearance', 'continuous_sweep', 'segment_intersections','ground_support','solid_bounds','solid_ray_candidates'],
                        cpu=['solid_ray_predicates', 'solid_angle_refinement', 'coincident_ray_refinement', 'water_medium'])

    def close(self):
        with self.cp.cuda.Device(self.device_index):
            self.cp.cuda.get_current_stream().synchronize()
            self._collect()
            self._uploads.clear()
            self.spatial.clear()
            self.triangles.clear()
            self.solid_scene = None
            self.cp.get_default_memory_pool().free_all_blocks()
