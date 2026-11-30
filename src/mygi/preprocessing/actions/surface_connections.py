"""Source-edge adjacency with batched descriptors and a stable interval sweep."""
import numpy as np


def connections(triangles, modes, origin):
    """Preserve source order, T junctions and the first portal for each pair.

    The original 1e-8 edge cutoff, five-decimal line keys and 1e-7 overlap
    tolerance are unchanged. Sorting replaces Python descriptor objects; it
    does not reduce the set of edges or intersecting intervals considered.
    """
    triangles=np.asarray(triangles,float).reshape(-1,3,3)
    a=triangles.reshape(-1,3)
    b=np.roll(triangles,-1,axis=1).reshape(-1,3)
    delta=b-a;length=np.linalg.norm(delta,axis=1)
    rows=np.flatnonzero(length>=1e-8)
    if not len(rows):return np.empty((0,2),int),np.empty((0,3),float)
    a=a[rows];delta=delta[rows];u=delta/length[rows,None]
    reverse=u[np.arange(len(u)),np.argmax(np.abs(u),axis=1)]<0
    u[reverse]=-u[reverse]
    relative=a-origin
    keys=np.round(np.column_stack((u,np.cross(relative,u))),5)
    # vecdot retains the scalar three-component dot evaluation order.
    first=np.vecdot(relative,u);last=np.vecdot(b[rows]-origin,u)
    lower=np.minimum(first,last);upper=np.maximum(first,last)
    faces=rows//3
    _,starts,groups=np.unique(keys,axis=0,return_index=True,return_inverse=True)
    # Dict insertion order is first source edge; x sorting remains stable.
    order=np.lexsort((rows,lower,starts[groups]))
    cuts=np.r_[0,np.flatnonzero(np.diff(groups[order]))+1,len(order)]
    portals={}
    for lo,hi in zip(cuts[:-1],cuts[1:]):
        if hi-lo<2:continue
        active=[]
        for row in order[lo:hi]:
            x,y=lower[row],upper[row];i=int(faces[row])
            active=[r for r in active if upper[r]>x+1e-7]
            for other in active:
                j=int(faces[other])
                if i==j or modes[i]!=modes[j]:continue
                end=min(y,upper[other]);begin=max(x,lower[other])
                if end-begin<=1e-7:continue
                middle=(end+begin)/2
                portal=a[row]+u[row]*(middle-first[row])
                portals.setdefault(tuple(sorted((i,j))),portal)
            active.append(row)
    return (np.asarray(list(portals),dtype=int).reshape(-1,2),
            np.asarray(list(portals.values()),dtype=float).reshape(-1,3))
