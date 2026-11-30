"""Distance tests for the continuous sweep of an upright capsule.

The swept axis is a parallelogram. Its two triangles, dilated by the body
radius, exactly describe one linear translation, including tangential contact.
"""
import numpy as np
import trimesh


def dot(a, b):
    return np.einsum('ij,ij->i', a, b)


def triangle_distance_squared(a, b):
    """One minimum squared distance for each pair of nondegenerate triangles."""
    distance = np.full(len(a), np.inf)
    for source, target in ((a, b), (b, a)):
        normal = np.cross(target[:, 1]-target[:, 0], target[:, 2]-target[:, 0])
        for index in range(3):
            p = source[:, index]
            closest = trimesh.triangles.closest_point(target, p)
            distance = np.minimum(distance, dot(p-closest, p-closest))
            q = source[:, (index+1) % 3]
            delta = q-p
            denom = dot(normal, delta)
            t = np.divide(dot(normal, target[:, 0]-p), denom,
                          out=np.full(len(a), -1.), where=np.abs(denom)>1e-14)
            hit = p+t[:, None]*delta
            # Oriented edge half-planes avoid a nearly singular barycentric
            # denominator for tiny source slivers and almost vertical sweeps.
            inside=np.ones(len(a),dtype=bool)
            for edge in range(3):
                side=np.cross(target[:,(edge+1)%3]-target[:,edge],hit-target[:,edge])
                inside&=dot(side,normal)>=-1e-10*dot(normal,normal)
            crossing = (t>=0)&(t<=1)&inside
            distance[crossing] = 0.
    for i in range(3):
        p = a[:, i]; u = a[:, (i+1) % 3]-p
        for j in range(3):
            q = b[:, j]; v = b[:, (j+1) % 3]-q; w = p-q
            aa, bb, cc, dd, ee = dot(u,u), dot(u,v), dot(v,v), dot(u,w), dot(v,w)
            denom = aa*cc-bb*bb
            s = np.divide(bb*ee-cc*dd, denom, out=np.zeros(len(a)), where=denom>1e-20)
            t = np.divide(aa*ee-bb*dd, denom, out=np.zeros(len(a)), where=denom>1e-20)
            interior = (denom>1e-20)&(s>=0)&(s<=1)&(t>=0)&(t<=1)
            delta = w+s[:,None]*u-t[:,None]*v
            distance = np.minimum(distance, np.where(interior, dot(delta,delta), np.inf))
    return distance
