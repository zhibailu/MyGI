"""Pure body clearance checks for polylines on a source world."""
import numpy as np


def swept_clear(scene, paths, body, progress=None):
    """One result per polyline using continuous, unshifted body sweeps."""
    paths=np.asarray(paths)
    result = np.ones(len(paths),dtype=bool)
    batch=scene.query_batch_size(1024)
    for lo in range(0,len(paths),batch):
        stop=min(lo+batch,len(paths));active=np.arange(lo,stop)
        for j in range(paths.shape[1]-1):
            active=active[result[active]]
            if not len(active):break
            result[active]&=scene.swept_capsules_clear_mask(paths[active,j],paths[active,j+1],body.radius,body.height)
        if progress:progress('clearance',stop,len(paths))
    return result
