"""Glide cancellation branches. No endpoint or query budget enters generation."""
import numpy as np
from .proposals import pack,pack_batches,BATCH_EDGES
from mygi.navigation.surface.contracts import AIR,GROUND,RUN,GLIDE


def generate(states, launches, limits, scene, body, resources, bounds, spacing, progress=print):
    return pack_batches(batches(states,launches,limits,scene,body,resources,bounds,spacing,progress))


def batches(states, launches, limits, scene, body, resources, bounds, spacing, progress=print):
    from scipy.spatial import cKDTree
    owners,starts,approaches,directions=(launches[k] for k in ('owners','starts','approaches','directions'))
    ground=np.flatnonzero(states['modes']==0);tree=cKDTree(states['points'][ground])
    velocity=resources.glide.velocity(directions)
    return _batches(states,launches,limits,scene,body,resources,bounds,spacing,
                    progress,ground,tree,velocity)


def _batches(states,launches,limits,scene,body,resources,bounds,spacing,progress,ground,tree,velocity):
    from mygi.world.holding import pose_roots
    owners,starts,approaches=(launches[k] for k in ('owners','starts','approaches'))
    edges=np.empty((BATCH_EDGES,2),np.int64);points=np.empty((BATCH_EDGES,6,3))
    count=total=0
    def packed(n):
        p=points[:n]
        paths=np.stack([p[:,:-1],p[:,1:]],axis=2)
        delta=p[:,1:]-p[:,:-1];metrics=np.zeros((n,5,5))
        metrics[:,[0,1,4],RUN]=np.linalg.norm(delta[:,[0,1,4]],axis=2)
        metrics[:,2,GLIDE]=np.linalg.norm(delta[:,2][:,[0,2]],axis=1)
        return pack(edges[:n],paths,[0,0,5,4,0],[GROUND,AIR,AIR,AIR,GROUND],metrics,missing=[0,0,0,1,0])
    travel=limits['travel']
    for distance in np.arange(spacing,travel.max(initial=0),spacing):
        ids=np.flatnonzero(travel>distance+1e-8)
        bends=starts[ids]+velocity[ids]*(distance/resources.glide.horizontal_speed)
        valid=np.all((bends>=bounds[0])&(bends<=bounds[1]),axis=1)&(bends[:,1]>bounds[0,1])
        ids,bends=ids[valid],bends[valid]
        ends=bends.copy();ends[:,1]=bounds[0,1]
        if len(ids):
            contacts=scene.first_contacts(bends,ends)
            valid=(bends[:,1]-contacts.positions[:,1]>1e-8)&(contacts.normals[:,1]>=np.cos(np.radians(body.stand_slope)))
            arrivals=np.flatnonzero(valid);normals=contacts.normals[arrivals]
            normals=normals/np.linalg.norm(normals,axis=1)[:,None]
            landings=pose_roots(contacts.positions[arrivals],normals,body,True)
            inside=np.all((landings>=bounds[0])&(landings<=bounds[1]),axis=1)
            arrivals,landings=arrivals[inside],landings[inside]
            if len(arrivals):
                landings=np.asarray(landings);arrivals=np.asarray(arrivals)
                near=tree.query_ball_point(landings,spacing,return_sorted=False)
                sizes=np.fromiter(map(len,near),dtype=np.int64,count=len(near))
                row=np.repeat(np.arange(len(near)),sizes)
                targets=ground[np.concatenate(near).astype(np.int64)] if len(row) else np.empty(0,np.int64)
                keep=np.abs(states['points'][targets,1]-landings[row,1])<=body.height/2
                row,targets=row[keep],targets[keep]
                offset=0
                while offset<len(row):
                    stop=min(len(row),offset+BATCH_EDGES-count);r=row[offset:stop]
                    at=ids[arrivals[r]];end=count+len(r)
                    edges[count:end]=np.column_stack([owners[at],targets[offset:stop]])
                    points[count:end]=np.stack([states['points'][owners[at]],approaches[at],starts[at],
                        bends[arrivals[r]],landings[r],states['points'][targets[offset:stop]]],axis=1)
                    total+=len(r);count=end;offset=stop
                    if count==BATCH_EDGES:yield packed(count);count=0
        progress(f'glide attack distance {distance:.1f}, candidates {total}',flush=True)
    yield packed(count)
