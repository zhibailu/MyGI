"""Water-medium proof, independent of reusable solid collision certificates."""
import numpy as np
from mygi.navigation.surface.contracts import AIR, GROUND, CONTACT, HANDOFF


def certify(water, geometry, physical, body, start_ratio):
    g=geometry;status=physical['span_status'].copy()
    ids=np.flatnonzero(status==1)
    # A supported ground segment can reach the entry threshold. Air/contact
    # cannot continue below water: explicit water handoffs own that transition.
    for constraint in (AIR,GROUND,CONTACT,HANDOFF):
        selected=ids[g['constraints'][ids]==constraint]
        depth=body.height*start_ratio if constraint==GROUND else 0.
        good=water.permits(g['paths'][selected],depth)
        status[selected[~good]]=2
    at=g['edge_offsets'][:-1]
    accepted=(np.logical_and.reduceat(status[g['segment_ids']]==1,at)
              if len(at) else np.empty(0,bool))
    return dict(accepted=accepted,span_status=status,generated=np.array(len(accepted)),
                passed=np.array(accepted.sum()),rejected=np.array((~accepted).sum()),pending=np.array(0))
