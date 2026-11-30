"""Sparse primary water cells and continuous water/shoreline support."""
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
import numpy as np


@dataclass
class WaterSurface:
    cells: np.ndarray  # integer native x,z cell origins
    levels: np.ndarray

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(data['cells'], data['levels'])

    @cached_property
    def lookup(self):
        return {tuple(cell): float(h) for cell, h in zip(self.cells, self.levels)}

    def height(self, point):
        return self.lookup.get(tuple(np.floor(np.asarray(point)[[0,2]]).astype(int)))

    @cached_property
    def grid(self):
        if not len(self.cells):
            return np.zeros(2,int), np.empty((0,0))
        origin=self.cells.min(axis=0);shape=self.cells.max(axis=0)-origin+1
        levels=np.full(tuple(shape),np.nan)
        levels[tuple((self.cells-origin).T)]=self.levels
        return origin,levels

    def heights(self, xz):
        cells=np.floor(xz).astype(np.int64);origin,grid=self.grid
        ids=cells-origin
        inside=np.all((ids>=0)&(ids<grid.shape),axis=1)
        result=np.full(len(cells),np.nan)
        result[inside]=grid[tuple(ids[inside].T)]
        return result

    def permits(self, paths, depth):
        """Exact native-cell traversal: no wet interval may exceed root depth.

        Batched DDA visits every open cell interval, including thin crossings;
        vertical paths and negative travel at cell boundaries are explicit.
        This checks the medium only, independently of solid collision proofs.
        """
        paths=np.asarray(paths,float);good=np.ones(len(paths),bool)
        if not len(self.cells) or not len(paths):return good
        a,b=paths[:,0],paths[:,1];delta=b-a
        lower=self.cells.min(axis=0);upper=self.cells.max(axis=0)+1
        overlap=np.all((np.maximum(a[:,[0,2]],b[:,[0,2]])>=lower)&
                       (np.minimum(a[:,[0,2]],b[:,[0,2]])<=upper),axis=1)
        ids=np.flatnonzero(overlap);t=np.zeros(len(ids))
        # Coordinates immediately inside the segment select the initial cell.
        xz=a[ids][:,[0,2]];direction=delta[ids][:,[0,2]]
        cells=np.floor(np.nextafter(xz,xz+direction)).astype(np.int64)
        while len(ids):
            direction=delta[ids][:,[0,2]]
            boundary=cells+(direction>0)
            next_axis=np.divide(boundary-a[ids][:,[0,2]],direction,
                out=np.full_like(direction,np.inf),where=direction!=0)
            end=np.minimum(1.,next_axis.min(axis=1))
            height=self.heights(cells+.5)
            y0=a[ids,1]+t*delta[ids,1];y1=a[ids,1]+end*delta[ids,1]
            bad=np.isfinite(height)&(height-np.minimum(y0,y1)>depth+1e-8)
            good[ids[bad]]=False
            active=(end<1)&~bad
            crossed=next_axis<=end[:,None]+1e-12
            cells+=crossed*np.sign(direction).astype(np.int64)
            ids,t,cells=ids[active],end[active],cells[active]
        return good

    def intervals(self, a, b):
        """Split exactly at native water-cell boundaries, including dry holes."""
        a, b = np.asarray(a), np.asarray(b)
        delta = b-a
        cuts = [0., 1.]
        for axis in (0, 2):
            if abs(delta[axis]) < 1e-12:
                continue
            low, high = sorted((a[axis], b[axis]))
            grid = np.arange(np.floor(low)+1, np.ceil(high))
            cuts.extend(((grid-a[axis])/delta[axis]).tolist())
        cuts = np.unique(cuts)
        for lo, hi in zip(cuts[:-1], cuts[1:]):
            yield lo, hi, self.height(a+(lo+hi)/2*delta)

    def interval_batches(self, starts, ends, *, interval_batch=65536):
        """Ragged native-cell intervals, with the exact scalar cut rules."""
        starts,ends=np.asarray(starts,float).reshape(-1,3),np.asarray(ends,float).reshape(-1,3)
        if starts.shape!=ends.shape or interval_batch<=0:raise ValueError('Matching paths and positive interval budget required')
        a,b=starts,ends;delta=b-a
        first=np.floor(np.minimum(a[:,[0,2]],b[:,[0,2]]))+1
        counts=np.maximum(0,np.ceil(np.maximum(a[:,[0,2]],b[:,[0,2]]))-first).astype(np.int64)
        counts[np.abs(delta[:,[0,2]])<1e-12]=0
        begin=0
        while begin<len(a):
            work=np.cumsum(counts[begin:].sum(axis=1)+1)
            size=max(1,int(np.searchsorted(work,interval_batch,side='right')));stop=min(len(a),begin+size)
            aa,dd=a[begin:stop],delta[begin:stop];n=len(aa)
            owners=[np.repeat(np.arange(n),2)];cuts=[np.tile([0.,1.],n)]
            for column,axis in enumerate((0,2)):
                number=counts[begin:stop,column];owner=np.repeat(np.arange(n),number)
                offsets=np.repeat(np.cumsum(number)-number,number)
                grid=np.repeat(first[begin:stop,column],number)+np.arange(len(owner))-offsets
                owners.append(owner);cuts.append((grid-aa[owner,axis])/dd[owner,axis])
            owner=np.concatenate(owners);cut=np.concatenate(cuts);order=np.lexsort((cut,owner))
            owner,cut=owner[order],cut[order]
            unique=np.r_[True,(owner[1:]!=owner[:-1])|(cut[1:]!=cut[:-1])]
            owner,cut=owner[unique],cut[unique]
            same=owner[:-1]==owner[1:];ids=owner[:-1][same];lo=cut[:-1][same];hi=cut[1:][same]
            midpoint=aa[ids]+((lo+hi)/2)[:,None]*dd[ids]
            height=self.heights(midpoint[:,[0,2]])
            yield begin,stop,ids,lo,hi,height
            begin=stop

    def contacts(self, starts, ends, *, interval_batch=65536):
        """First descending contact, with the scalar interval/tolerance rules.

        The interval budget partitions work, never path length or tested cells.
        """
        starts,ends=np.asarray(starts,float).reshape(-1,3),np.asarray(ends,float).reshape(-1,3)
        if starts.shape!=ends.shape or interval_batch<=0:raise ValueError('Matching paths and positive interval budget required')
        result=np.full_like(starts,np.nan)
        descending=np.flatnonzero(ends[:,1]<starts[:,1])
        if not len(descending) or not len(self.cells):return result
        a,b=starts[descending],ends[descending];delta=b-a
        for begin,stop,ids,lo,hi,height in self.interval_batches(a,b,interval_batch=interval_batch):
            aa,dd=a[begin:stop],delta[begin:stop]
            at=(height-aa[ids,1])/dd[ids,1]
            hit=np.isfinite(height)&(lo-1e-10<=at)&(at<=hi+1e-10)
            submerged=np.isfinite(height)&(aa[ids,1]+lo*dd[ids,1]<height-1e-8)
            events=np.flatnonzero(hit|submerged)
            if len(events):
                _,which=np.unique(ids[events],return_index=True);events=events[which];events=events[hit[events]]
                local=ids[events]
                result[descending[begin+local]]=aa[local]+np.clip(at[events],lo[events],hi[events])[:,None]*dd[local]
        return result

    def supported_many(self, paths, body, *, interval_batch=65536):
        """Every open interval must retain the original floating-root height."""
        paths=np.asarray(paths,float).reshape(-1,2,3)
        good=np.ones(len(paths),bool);offset=body.height*body.swim_height_ratio
        if not len(self.cells):return np.zeros(len(paths),bool)
        for begin,stop,ids,lo,hi,height in self.interval_batches(paths[:,0],paths[:,1],interval_batch=interval_batch):
            a,b=paths[begin:stop,0],paths[begin:stop,1];dy=b[:,1]-a[:,1]
            y0=a[ids,1]+lo*dy[ids]+offset;y1=a[ids,1]+hi*dy[ids]+offset
            valid=np.isfinite(height)&np.isclose(y0,height,rtol=0,atol=1e-6)&np.isclose(y1,height,rtol=0,atol=1e-6)
            np.logical_and.at(good,begin+ids,valid)
        return good

    def supported(self, a, b, body):
        offset = body.height*body.swim_height_ratio
        delta = np.asarray(b)-a
        for lo, hi, height in self.intervals(a, b):
            if height is None:
                return False
            ys = np.asarray(a)[1]+np.array([lo, hi])*delta[1]+offset
            if not np.allclose(ys, height, rtol=0, atol=1e-6):
                return False
        return True


def swimming_supported(scene, paths, body):
    water = WaterSurface.load(scene.fact_files['water.npz'])
    return water.supported_many(paths,body)


def shore_supported(scene, paths, body):
    """Short pose change at a supported shoreline, not a walk over deep water."""
    water = WaterSurface.load(scene.fact_files['water.npz'])
    start=body.height*scene.swim_start_ratio
    stop=body.height*body.stop_swim_height_ratio;floating=body.height*body.swim_height_ratio
    paths=np.asarray(paths,float).reshape(-1,2,3)
    heights=water.heights(paths.mean(axis=1)[:,[0,2]])
    depths=heights[:,None]-paths[:,:,1]
    wet=np.isclose(depths,floating,rtol=0,atol=1e-6)
    good=np.isfinite(heights)&wet.any(axis=1)&(depths.min(axis=1)>=stop-1e-6)&(depths.max(axis=1)<=start+1e-6)
    ids=np.flatnonzero(good)
    if len(ids):
        a,b=paths[ids,0].copy(),paths[ids,1].copy()
        vertical=np.all(np.isclose(a[:,[0,2]],b[:,[0,2]],rtol=0,atol=1e-8),axis=1)
        # Preserve the original vertical-foot choice, including both-wet poses.
        foot=np.where((wet[ids,0]&~wet[ids,1])[:,None],b,a)
        a[vertical]=foot[vertical];b[vertical]=foot[vertical]
        good[ids]=scene.ground_support_mask(a,b,body.height/2,body.stand_slope)
    return good


def air_water_supported(scene, paths, body):
    """Vertical entry from the first water contact into the floating pose."""
    water=WaterSurface.load(scene.fact_files['water.npz'])
    paths=np.asarray(paths,float).reshape(-1,2,3)
    heights=water.heights(paths.mean(axis=1)[:,[0,2]])
    vertical=np.all(np.isclose(paths[:,0][:,[0,2]],paths[:,1][:,[0,2]],rtol=0,atol=1e-8),axis=1)
    levels=np.column_stack((heights-body.height*body.swim_height_ratio,heights))
    return np.isfinite(heights)&vertical&np.all(np.isclose(np.sort(paths[:,:,1],axis=1),levels,rtol=0,atol=1e-6),axis=1)
