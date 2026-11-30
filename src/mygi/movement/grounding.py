"""Recover short raster gaps only where original walkable support is continuous.

This geometric check uses the existing build profile, not new avatar physics.
It does not authorize execution across a native navmesh discontinuity.
"""
from math import ceil
import numpy as np
from mygi.world.body import swept_body_clear, excluded_path
from .types import ActionSegment
from .ledges import boundary_reach


def bridge(scene,start,goal,profile,exclusions=()):
    start,goal=np.asarray(start,float),np.asarray(goal,float)
    gap=float(np.linalg.norm((goal-start)[[0,2]]))
    if not 0<gap<=boundary_reach(profile) or abs(goal[1]-start[1])>profile['maxClimb']:
        return None
    count=max(1,ceil(gap/profile['cellSize']))
    samples=start+np.linspace(0,1,count+1)[:,None]*(goal-start)
    # A local support band excludes lower floors under bridges/caves. Search
    # precision and the band come from the same profile as the baked mesh.
    band=profile['maxClimb']+profile['cellHeight']
    hits=scene.segments(samples+[0,band,0],samples-[0,band,0])
    minimum_normal=np.cos(np.radians(profile['maxSlope']))
    path=[]
    for sample,crossings in zip(samples,hits):
        floors=[hit for hit in crossings if hit.normal[1]>=minimum_normal]
        if not floors:return None
        point=np.asarray(min(floors,key=lambda h:abs(h.position[1]-sample[1])).position)
        if path and abs(point[1]-path[-1][1])>profile['maxClimb']:return None
        path.append(point)
    points=np.vstack((start,path,goal))
    points=points[np.r_[True,np.linalg.norm(np.diff(points,axis=0),axis=1)>1e-8]]
    # Projection samples are not a continuous path certificate: a span between
    # two walkable faces may cross a steep face or a gap. Check the resulting
    # complete 3-D spans, including endpoint joins. The
    # first surface owns support; a walkable floor below it cannot stand in.
    extent=profile['height']/2
    if not scene.ground_support_mask(points[:-1],points[1:],extent,profile['maxSlope']).all():
        return None
    radius,height=profile['radius'],profile['height']
    if excluded_path(points,exclusions,radius,height) or not swept_body_clear(scene,points,radius,height):
        return None
    tuples=tuple(map(tuple,points))
    return ActionSegment('walk',tuples,(tuple(start),tuple(goal)),
        float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum()),
        ('Original-surface bridge across disconnected ground raster; execution support tracking requires validation',),
        dict(ground_support_step=profile['cellSize'],body_radius=radius,body_height=height))
