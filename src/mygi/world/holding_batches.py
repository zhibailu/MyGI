"""Bounded clearance submission; the surface classifier retains payload order."""
import numpy as np


def capsule_axes(roots, body):
    """The same upright capsule as holding.body_clear."""
    roots=np.asarray(roots,dtype=float).reshape(-1,3)
    up=np.array([0.,1.,0.])
    return roots+up*body.radius,roots+up*(body.height-body.radius)


def clearance_mask(scene, roots, body):
    """Numerical clearance rule, independent of submission budgets."""
    starts,ends=capsule_axes(roots,body)
    return scene.capsules_clear_mask(starts,ends,body.radius,tolerance=1e-6)


def checked(scene, candidates, body):
    """Yield (payload, clear) for all (optional root, payload) proposals.

    A missing root needs no collision query. Budgets bound work arrays, never
    the number of patches, and every payload retains its original order.
    """
    batch=scene.query_batch_size(4096)
    pending=[]

    def flush():
        indices=[i for i,(root,_) in enumerate(pending) if root is not None]
        clear=np.ones(len(pending),dtype=bool)
        if indices:
            clear[indices]=clearance_mask(scene,[pending[i][0] for i in indices],body)
        return [(payload,bool(valid)) for (_,payload),valid in zip(pending,clear)]

    for candidate in candidates:
        pending.append(candidate)
        if len(pending)>=batch:
            yield from flush()
            pending.clear()
    if pending:yield from flush()
