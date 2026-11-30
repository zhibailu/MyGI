"""Centimetre display triangles, shared vertices; never used for collision."""
from functools import lru_cache
import numpy as np


def save_surfaces(path, surfaces, step):
    if not np.isfinite(step) or step<=0 or np.sqrt(3)*step/2>.01:
        raise ValueError('Display coordinate error must stay within one centimetre')
    modes=list(surfaces);counts=[len(surfaces[mode]) for mode in modes]
    points=np.concatenate([np.asarray(surfaces[m],float).reshape(-1,3) for m in modes]) if modes else np.empty((0,3))
    origin=np.rint(points.mean(axis=0)/step)*step if len(points) else np.zeros(3)
    grid=np.rint((points-origin)/step).astype(np.int64)
    grid,triangles=np.unique(grid,axis=0,return_inverse=True)
    small=np.int16 if not len(grid) or max(abs(grid.min()),abs(grid.max()))<=np.iinfo(np.int16).max else np.int32
    np.savez_compressed(path,origin=origin,step=step,points=grid.astype(small),
                        triangles=triangles.astype(np.int32).reshape(-1,3),
                        offsets=np.r_[0,np.cumsum(counts)],modes=np.asarray(modes))


@lru_cache(maxsize=8)
def read_surfaces(path):
    with np.load(path,allow_pickle=False) as data:
        points=data['origin']+data['points']*float(data['step'])
        offsets=data['offsets'];triangles=data['triangles']
        return {str(mode):points[triangles[a:b]].tolist()
                for mode,a,b in zip(data['modes'],offsets[:-1],offsets[1:])}
