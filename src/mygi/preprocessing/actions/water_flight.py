"""Land/air and wall entries stop at water, sharing the existing flight model."""
import numpy as np
from scipy.spatial import cKDTree
from mygi.navigation.surface.contracts import NAMES, AIR, GROUND, WATER, AIR_WATER
from .swimming import geometry
from .proposals import pack_batches,BATCH_EDGES


def contact(water,a,b):
    if b[1]>=a[1]:return None
    delta=b-a
    for lo,hi,height in water.intervals(a,b):
        if height is None:continue
        at=(height-a[1])/delta[1]
        if lo-1e-10<=at<=hi+1e-10:
            return a+np.clip(at,lo,hi)*delta
        if a[1]+lo*delta[1]<height-1e-8:return None
    return None


def generate(local,action,water,body,flight,spacing):
    return pack_batches(batches(local,action,water,body,flight,spacing))


def batches(local,action,water,body,flight,spacing):
    points=np.empty((BATCH_EDGES,7,3));edges=np.empty((BATCH_EDGES,2),np.int64);count=0
    def packed(n):
        p=points[:n]
        modes=np.array([0,0,5,4,NAMES.index('enter_water'),NAMES.index('swim')])
        constraints=np.array([GROUND,AIR,AIR,AIR,AIR_WATER,WATER])
        # Shared point layout has an unused stationary leg for simple glide
        # or drop. It must not invent a dependency on the other capability.
        keep=np.ones(6,bool)
        if action=='glide_water':keep[3]=False
        if action=='drop_water':keep[2]=False
        g=geometry(edges[:n],np.stack([p[:,:-1],p[:,1:]],axis=2)[:,keep],modes[keep],constraints[keep])
        g['missing'][g['phase_modes']==4]=1
        return g
    for edge,row in _rows(local,action,water,body,flight,spacing):
        edges[count]=edge;points[count]=row;count+=1
        if count==BATCH_EDGES:
            yield packed(count);count=0
    yield packed(count)


def _rows(local,action,water,body,flight,spacing):
    launches=flight['launches'];starts=launches['starts'];owners=launches['owners']
    approaches=launches['approaches'];velocity=flight['resources'].glide.velocity(launches['directions'])
    floating=np.flatnonzero(local['modes']==2);tree=cKDTree(local['points'][floating])
    offset=body.height*body.swim_height_ratio
    def add(at,bend,hit):
        root=hit-[0,offset,0]
        for i in tree.query_ball_point(root,spacing):
            target=int(floating[i])
            if abs(local['points'][target,1]-root[1])>1e-6:continue
            yield ((int(owners[at]),target),
                   [local['points'][owners[at]],approaches[at],starts[at],bend,hit,root,local['points'][target]])
    if len(floating):
        if action in ('glide_water','drop_water'):
            duration=flight['resources'].usable_stamina/flight['resources'].glide.stamina_per_second
            ends=starts+velocity*duration
            if action=='drop_water':ends=starts.copy();ends[:,1]=flight['bounds'][0,1]
            hits=water.contacts(starts,ends)
            for at in np.flatnonzero(np.isfinite(hits[:,1])):
                hit=hits[at]
                yield from add(at,hit if action=='glide_water' else starts[at],hit)
        else:
            travel=flight['limits']['travel']
            for distance in np.arange(spacing,travel.max(initial=0),spacing):
                ids=np.flatnonzero(travel>distance+1e-8)
                bends=starts[ids]+velocity[ids]*(distance/flight['resources'].glide.horizontal_speed)
                heights=water.heights(bends[:,[0,2]])
                selected=np.flatnonzero(np.isfinite(heights)&(bends[:,1]>heights))
                for i in selected:
                    at=ids[i];bend=bends[i];hit=bend.copy();hit[1]=heights[i]
                    yield from add(at,bend,hit)


def climb_entry(local,water,body,spacing):
    floating=np.flatnonzero(local['modes']==2);climbing=np.flatnonzero(local['modes']==1)
    tree=cKDTree(local['points'][floating]);edges=[];rows=[]
    for at in climbing:
        a=local['points'][at];height=water.height(a)
        if height is None or a[1]<height:continue
        hit=a.copy();hit[1]=height;root=hit-[0,body.height*body.swim_height_ratio,0]
        for i in tree.query_ball_point(root,spacing):
            target=int(floating[i]);edges.append((int(at),target))
            rows.append([a,hit,root,local['points'][target]])
    p=np.asarray(rows).reshape(-1,4,3)
    g=geometry(edges,np.stack([p[:,:-1],p[:,1:]],axis=2),
               [4,NAMES.index('enter_water'),NAMES.index('swim')],[AIR,AIR_WATER,WATER])
    g['missing'][g['phase_modes']==4]=1
    return g
