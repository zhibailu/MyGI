"""Continuous foot-support coverage by the upper envelope of source triangles."""
import numpy as np


def supported_span(start, end, triangles, extent, minimum_normal):
    """Every open interval must have a first, walkable vertical source hit.

    Triangle projection and the association height band give linear parameter
    intervals. Their endpoints and overlapping plane intersections partition the
    upper envelope. Numerical equality is scaled to input floating-point units;
    it is not a gap-crossing or movement allowance.
    """
    if not len(triangles):
        return False
    delta = end-start
    edge1,edge2 = triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]
    determinant = edge1[:,0]*edge2[:,2]-edge1[:,2]*edge2[:,0]
    valid = determinant != 0
    triangles,edge1,edge2,determinant = (a[valid] for a in (triangles,edge1,edge2,determinant))
    if not len(triangles):
        return False
    offset = start-triangles[:,0]
    alpha = (offset[:,0]*edge2[:,2]-offset[:,2]*edge2[:,0])/determinant
    beta = (edge1[:,0]*offset[:,2]-edge1[:,2]*offset[:,0])/determinant
    dalpha = (delta[0]*edge2[:,2]-delta[2]*edge2[:,0])/determinant
    dbeta = (edge1[:,0]*delta[2]-edge1[:,2]*delta[0])/determinant
    # Heights relative to the start avoid cancellation at large world offsets.
    height = triangles[:,0,1]-start[1]+alpha*edge1[:,1]+beta*edge2[:,1]
    change = dalpha*edge1[:,1]+dbeta*edge2[:,1]
    lo,hi = np.zeros(len(triangles)),np.ones(len(triangles))
    for intercept,slope in ((alpha,dalpha),(beta,dbeta),(1-alpha-beta,-dalpha-dbeta),
                            (extent+height,change-delta[1]),
                            (extent-height,delta[1]-change)):
        root = np.divide(-intercept,slope,out=np.zeros_like(slope),where=slope!=0)
        lo = np.maximum(lo,np.where(slope>0,root,0))
        hi = np.minimum(hi,np.where(slope<0,root,1))
        hi[(slope==0)&(intercept<0)] = -1
    selected = hi>lo
    lo,hi,height,change = (a[selected] for a in (lo,hi,height,change))
    normals = np.cross(edge1[selected],edge2[selected])
    normal_y = normals[:,1]/np.linalg.norm(normals,axis=1)
    if not len(lo):
        return False
    scale = max(1.,float(np.abs([start,end]).max()))
    equality = 128*np.finfo(float).eps*scale
    length = float(np.linalg.norm(delta))
    if length==0:
        top = height.max()
        return bool(np.any((np.abs(height-top)<=equality)&(normal_y>=minimum_normal)))
    events = [0.,1.,*lo,*hi]
    # Two linear face heights can change first-contact ownership at most once.
    for i in range(len(lo)):
        difference = change[i]-change[i+1:]
        crossing = np.divide(height[i+1:]-height[i],difference,
                             out=np.zeros_like(difference),where=difference!=0)
        inside = ((difference!=0)&(crossing>np.maximum(lo[i],lo[i+1:]))&
                  (crossing<np.minimum(hi[i],hi[i+1:])))
        events.extend(crossing[inside])
    events = np.unique(events)
    for lower,upper in zip(events,events[1:]):
        if (upper-lower)*length<=equality:
            continue
        at = (lower+upper)/2
        active = (lo<=at)&(hi>=at)
        if not active.any():
            return False
        heights = height+change*at
        top = heights[active].max()
        if not np.any(active&(np.abs(heights-top)<=equality)&(normal_y>=minimum_normal)):
            return False
    return True
