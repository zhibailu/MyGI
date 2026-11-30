"""One-time conversion of recorded candidates to explicit planning phases.

Historical point-role decoding lives only here, never in search/verification.
This imports geometry, not certificates: every imported span is checked offline.
"""
import numpy as np
from mygi.navigation.surface.contracts import AIR, GROUND, CONTACT, HANDOFF, RUN, UP, DOWN, SIDE, GLIDE


def convert(arrays, ids, meta):
    edges = arrays['edges'][ids]; p = arrays['paths'][ids]
    kinds = arrays['kinds'][ids]; air = arrays.get('air_arc',np.full(len(arrays['edges']),-1))[ids]>=0
    if air.any() and meta.get('air_path_schema') != 2:
        raise ValueError('Import requires explicit v2 historical air layout')
    delta = np.diff(p,axis=1); lengths = np.linalg.norm(delta,axis=2)
    keep = lengths>1e-10
    # Preserve a degenerate handoff as an explicit checked stationary span.
    keep[~keep.any(axis=1),0] = True
    row, leg = np.nonzero(keep); d = delta[row,leg]; length = lengths[row,leg]
    modes = kinds[row].copy(); constraint = np.full(len(row),AIR,dtype=np.uint8)
    metrics = np.zeros((len(row),5)); resource = np.zeros((len(row),3)); missing = np.zeros(len(row),np.uint8)
    normal_y = np.zeros(len(row))
    walking = ~air[row] & (kinds[row]==0)
    constraint[walking] = GROUND;metrics[walking,RUN] = length[walking]
    climbing = ~air[row] & (kinds[row]==1)
    if climbing.any():
        e = row[climbing]; n = arrays['normals'][edges[e,0]]
        up = np.tile([0.,1.,0.],(len(e),1))-n[:,1,None]*n
        up /= np.linalg.norm(up,axis=1)[:,None]
        # Match the original directed edge timing; resources use actual spans.
        displacement = arrays['contacts'][edges[e,1]]-arrays['contacts'][edges[e,0]]
        rise = np.einsum('ij,ij->i',displacement,up)
        side = np.linalg.norm(displacement-rise[:,None]*up,axis=1)
        share = np.divide(length[climbing],lengths[e].sum(1),out=np.ones(len(e)),where=lengths[e].sum(1)>0)
        metrics[climbing,UP] = np.maximum(rise,0)*share
        metrics[climbing,DOWN] = np.maximum(-rise,0)*share
        metrics[climbing,SIDE] = side*share
        actual = np.einsum('ij,ij->i',d[climbing],up)
        resource[climbing,0] = abs(actual)
        resource[climbing,1] = np.linalg.norm(d[climbing]-actual[:,None]*up,axis=1)
        normal_y[climbing] = n[:,1];constraint[climbing] = CONTACT
    handoff = ~air[row] & np.isin(kinds[row],[2,3,6])
    constraint[handoff] = HANDOFF
    metrics[handoff,UP] = np.maximum(d[handoff,1],0)
    metrics[handoff,DOWN] = np.maximum(-d[handoff,1],0)
    metrics[handoff,RUN] = np.linalg.norm(d[handoff][:,[0,2]],axis=1)
    resource[handoff,2] = length[handoff]
    flying = air[row]
    walk = flying & np.isin(leg,[0,1,4,5])
    modes[walk] = 0;metrics[walk,RUN] = length[walk]
    constraint[flying & np.isin(leg,[0,4,5])] = GROUND
    glide = flying & (leg==2)
    modes[glide] = 5;metrics[glide,GLIDE] = np.linalg.norm(d[glide][:,[0,2]],axis=1)
    drop = flying & (leg==3)
    modes[drop] = 4;missing[drop] = 1
    paths = np.stack([p[row,leg],p[row,leg+1]],axis=1)
    # Canonical orientation permits exact reuse of reverse support/body checks.
    reverse = np.zeros(len(paths),bool)
    for axis in range(2,-1,-1):
        unequal = paths[:,0,axis] != paths[:,1,axis]
        reverse[unequal] = paths[unequal,0,axis]>paths[unequal,1,axis]
    canonical = paths.copy();canonical[reverse] = canonical[reverse,::-1]
    records = np.column_stack([canonical.reshape(-1,6),constraint])
    unique, segment_ids = np.unique(records,axis=0,return_inverse=True)
    counts = np.bincount(row,minlength=len(edges))
    return dict(edges=edges,edge_offsets=np.r_[0,np.cumsum(counts)],
        paths=unique[:,:6].reshape(-1,2,3),constraints=unique[:,6].astype(np.uint8),
        segment_ids=segment_ids.astype(np.int32),reverse=reverse,phase_modes=modes,
        metrics=metrics,resource_metrics=resource,normal_y=normal_y,missing=missing,
        source_edges=np.asarray(ids,dtype=np.int64))

