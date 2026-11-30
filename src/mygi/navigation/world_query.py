"""Storage selection for a continuous-world query; no movement rules live here."""
from dataclasses import dataclass
from math import floor

import numpy as np


def segment_box(a,b,lower,upper):
    """Closed segment/AABB intersection, including corner-touching cells."""
    a,b,lower,upper=map(lambda p:np.asarray(p,float),(a,b,lower,upper))
    enter,leave=0.,1.
    for p,d,lo,hi in zip(a,b-a,lower,upper):
        if d==0:
            if not lo<=p<=hi:return False
        else:
            first,last=sorted(((lo-p)/d,(hi-p)/d))
            enter=max(enter,first);leave=min(leave,last)
            if enter>leave:return False
    return True


@dataclass(frozen=True)
class ModelSelection:
    keys: tuple[str,...]
    missing: tuple[str,...]


class WorldLoading:
    def __init__(self,ground):
        self.size=ground['scope']['block_size']
        self.blocks={b['key']:b for b in ground['blocks']}

    def key(self,point):return f'{floor(point[0]/self.size)}_{floor(point[2]/self.size)}'

    def corridor(self,a,b,radius):
        """First batch is the whole straight corridor, regardless of block count.

        Body-radius expansion is geometric clearance, not a fixed grid halo.
        Source blocks already retain complete intersecting objects and overlap.
        """
        a,b=np.asarray(a)[[0,2]],np.asarray(b)[[0,2]]
        low=np.floor((np.minimum(a,b)-radius)/self.size).astype(int)
        high=np.floor((np.maximum(a,b)+radius)/self.size).astype(int)
        keys=[];missing=[]
        for x in range(low[0],high[0]+1):
            for z in range(low[1],high[1]+1):
                if not segment_box(a,b,np.array([x,z])*self.size-radius,
                                   np.array([x+1,z+1])*self.size+radius):continue
                key=f'{x}_{z}';block=self.blocks.get(key)
                # A cliff/roof-only block has collision even with no walkable
                # polygons. Surface availability must not erase solid geometry.
                if block is None or block['status']!='built_candidate':
                    missing.append(key)
                else:keys.append(key)
        return ModelSelection(tuple(sorted(keys)),tuple(sorted(missing)))

    def next_batch(self,loaded,a,b,upper):
        """Expand one best geometric frontier band; no fixed spatial radius."""
        rows=[];a,b=np.asarray(a)[[0,2]],np.asarray(b)[[0,2]]
        def distance(p,lo,hi):return float(np.linalg.norm(np.maximum(np.maximum(lo-p,p-hi),0.)))
        for key,block in self.blocks.items():
            if key in loaded or block['status']!='built_candidate':continue
            x,z=map(int,key.split('_'))
            if not any(f'{i}_{j}' in loaded for i,j in ((x-1,z),(x+1,z),(x,z-1),(x,z+1))):continue
            lo=np.array([x,z])*self.size;hi=lo+self.size
            bound=distance(a,lo,hi)+distance(b,lo,hi)
            if bound<upper:rows.append((bound,key))
        if not rows:return ()
        minimum=min(r[0] for r in rows)
        return tuple(key for bound,key in sorted(rows) if bound==minimum)
