"""Native-cell swimming and directed, physically checked shore proposals."""
import numpy as np
from scipy.spatial import cKDTree
from mygi.navigation.surface.contracts import NAMES, WATER, SHORE, GROUND, AIR, AIR_WATER
from .proposals import pack

SWIM = NAMES.index('swim')


def sample(water, scene, body):
    contacts = np.column_stack([water.cells[:,0]+.5, water.levels, water.cells[:,1]+.5])
    points = contacts-[0,body.height*body.swim_height_ratio,0]
    good = scene.capsules_clear_mask(points+[0,body.radius,0], points+[0,body.height-body.radius,0], body.radius, tolerance=1e-6)
    points, contacts = points[good], contacts[good]
    triangles = contacts[:,None,:]+np.array([[-.5,0,-.5],[.5,0,-.5],[0,0,.5]])
    return dict(points=points, contacts=contacts, triangles=triangles,
                normals=np.tile([0.,1.,0.],(len(points),1)), modes=np.full(len(points),2,np.uint8))


def geometry(edges, paths, modes, constraint):
    paths = np.asarray(paths).reshape(-1,len(modes),2,3)
    g = pack(edges, paths, modes, np.broadcast_to(constraint,(len(modes),)), np.zeros((len(edges),len(modes),5)))
    lengths = np.linalg.norm(np.diff(g['paths'][g['segment_ids']],axis=1)[:,0],axis=1)
    # Frozen water layout: walk, ordinary swim, reserved zero, glide metres.
    g['metrics'] = np.column_stack([np.where(g['phase_modes']==0,lengths,0.),
        np.where(g['phase_modes']==SWIM,lengths,0.),
        np.zeros(len(lengths)),
        np.where(g['phase_modes']==5,np.linalg.norm(np.diff(g['paths'][g['segment_ids']][:,:,[0,2]],axis=1)[:,0],axis=1),0.)])
    return g


def generate(local, action, spacing, water, body, scene=None, start_ratio=.8):
    points = local['points']
    floating = np.flatnonzero(local['modes']==2)
    if action == 'swim':
        lookup = {tuple(np.floor(points[i,[0,2]]).astype(int)):i for i in floating}
        edges = [(int(i), int(j)) for cell,i in lookup.items()
                 for dx in (-1,0,1) for dz in (-1,0,1) if dx or dz
                 if (j:=lookup.get((cell[0]+dx,cell[1]+dz))) is not None]
        edges = np.asarray(edges,np.int64).reshape(-1,2)
        return geometry(edges, points[edges][:,None], [NAMES.index(action)], WATER)
    stand = np.flatnonzero(local['modes']==0)
    near = cKDTree(points[floating]).query_ball_point(points[stand],spacing*2)
    edges = np.asarray([(int(a),int(floating[b])) for a,rows in zip(stand,near) for b in rows],np.int64).reshape(-1,2)
    a,b = points[edges[:,0]],points[edges[:,1]]
    if scene is None:raise ValueError('Shore generation requires physical support')
    height=np.array([water.height(p) for p in b])
    # Project the far end onto actual bed geometry, then propose a supported
    # approach to the directional threshold. Full continuous proof follows.
    upper=b.copy();upper[:,1]=height+body.height
    lower=b.copy();lower[:,1]=np.minimum(a[:,1],b[:,1])-np.linalg.norm((b-a)[:,[0,2]],axis=1)*np.tan(np.radians(body.stand_slope))-body.height
    from mygi.world.holding import surface_pose
    beds=np.full_like(b,np.nan)
    for i,hits in enumerate(scene.segments(upper,lower)):
        if hits:
            mode,root=surface_pose(hits[0].position,hits[0].normal,body,climbable=False)
            if mode=='stand':beds[i]=root
    ratio=body.stop_swim_height_ratio if action=='leave_water' else start_ratio
    boundary=height-body.height*ratio
    fraction=np.divide(boundary-a[:,1],beds[:,1]-a[:,1],out=np.full(len(a),np.nan),where=abs(beds[:,1]-a[:,1])>1e-12)
    valid=np.isfinite(fraction)&(fraction>=0)&(fraction<=1)
    edges,a,b,beds,fraction=edges[valid],a[valid],b[valid],beds[valid],fraction[valid]
    middle=a+fraction[:,None]*(beds-a)
    wet=middle.copy();wet[:,1]=b[:,1]
    paths=np.stack([np.stack([a,middle],axis=1),np.stack([middle,wet],axis=1),np.stack([wet,b],axis=1)],axis=1)
    if action == 'leave_water':
        # The floating root reaches the bed before the stop-depth threshold.
        # Follow the supported shallows to that threshold instead of dragging
        # a fixed-height underwater capsule into the rising bank.
        f=(b[:,1]-a[:,1])/(beds[:,1]-a[:,1])
        touch=a+f[:,None]*(beds-a)
        paths=np.stack([np.stack([b,touch],axis=1),np.stack([touch,middle],axis=1),np.stack([middle,a],axis=1)],axis=1)
        return geometry(edges[:,::-1],paths,[SWIM,SWIM,0],[WATER,SHORE,GROUND])
    return geometry(edges,paths,[0,NAMES.index('enter_water'),SWIM],[GROUND,SHORE,WATER])
