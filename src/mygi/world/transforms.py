"""Explicit Unity instance transforms shared by resource assembly."""
import numpy as np
from scipy.spatial.transform import Rotation


def placement_matrix(position, euler, scale):
    arrays=[np.asarray(v,dtype=float) for v in (position,euler,scale)]
    if any(v.shape!=(3,) or not np.isfinite(v).all() for v in arrays):
        raise ValueError('Explicit finite position, Euler rotation and scale required')
    position,euler,scale=arrays
    if np.any(np.abs(scale)<1e-8):raise ValueError('Degenerate instance scale')
    matrix=np.eye(4)
    # Unity Quaternion.Euler applies Z, then X, then Y in world axes.
    matrix[:3,:3]=Rotation.from_euler('zxy',euler[[2,0,1]],degrees=True).as_matrix()@np.diag(scale)
    matrix[:3,3]=position
    return matrix
