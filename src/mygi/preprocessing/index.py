"""Build read-only search arrays; retain all resource-distinct parallel actions."""
import numpy as np
from mygi.navigation.surface.search_index import search_arrays


def compact(g, accepted):
    ids = np.flatnonzero(accepted);counts = np.diff(g['edge_offsets'])[ids]
    offsets = np.r_[0,np.cumsum(counts)]
    if len(ids):
        phase_ids = np.repeat(g['edge_offsets'][ids]-offsets[:-1],counts)+np.arange(offsets[-1])
    else:phase_ids = np.empty(0,np.int64)
    spans, inverse = np.unique(g['segment_ids'][phase_ids],return_inverse=True)
    result = dict(edges=g['edges'][ids],edge_offsets=offsets,paths=g['paths'][spans],
                  constraints=g['constraints'][spans],segment_ids=inverse.astype(np.int32))
    for key in ('phase_modes','reverse','metrics','resource_metrics','normal_y','missing'):
        result[key] = g[key][phase_ids]
    result['source_edges'] = g['source_edges'][ids]
    return result
