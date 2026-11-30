"""Reduce irrelevant wall islands and neighboring flight alternatives offline.

Local walking, climbing and handoffs remain exact. Flight representatives are
selected using certified walking access costs, but their endpoints are never
moved to an artificial cell center. Runtime always searches the original paths.
"""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components, dijkstra


@dataclass
class Skeleton:
    representatives: np.ndarray
    source_edges: np.ndarray
    edges: np.ndarray
    stats: dict


def terminal_core(graph):
    """Keep all standing states and every possible standing-to-standing path."""
    edges=graph.edges
    if hasattr(graph,'air_status'):edges=edges[graph.air_status==1]
    n=len(graph.points);ground=np.flatnonzero(np.isin(graph.modes,[0,2]));masks=[]
    for a,b in (edges.T,edges[:,::-1].T):
        rows=np.r_[a,np.full(len(ground),n)];columns=np.r_[b,ground]
        matrix=csr_matrix((np.ones(len(rows),np.uint8),(rows,columns)),shape=(n+1,n+1))
        mask=np.zeros(n+1,bool)
        mask[breadth_first_order(matrix,n,directed=True,return_predecessors=False)]=True
        masks.append(mask[:n])
    return masks[0]&masks[1]


def contract(graph, cell_metres, *, progress=print):
    if not np.isfinite(cell_metres) or cell_metres<=0:
        raise ValueError('A positive finite approximation scale is required')
    n=len(graph.points);edges=graph.edges;keep=terminal_core(graph)
    accepted=keep[edges].all(axis=1)
    if hasattr(graph,'air_status'):accepted &= graph.air_status==1
    # A wall state must fit between two standing/resting states within the
    # existing continuous stamina budget. These are optimistic lower bounds,
    # so removing an impossible state cannot remove a feasible route.
    ids=np.flatnonzero(accepted)
    order=np.lexsort((graph.stamina[ids],edges[ids,1],edges[ids,0]));ids=ids[order]
    pairs=edges[ids]
    if len(ids):ids=ids[np.r_[True,(pairs[1:]!=pairs[:-1]).any(axis=1)]]
    matrix=csr_matrix((graph.stamina[ids],edges[ids].T),shape=(n,n))
    terminals=np.flatnonzero(np.isin(graph.modes,[0,2]))
    forward=dijkstra(matrix,indices=terminals,min_only=True)
    backward=dijkstra(matrix.T.tocsr(),indices=terminals,min_only=True)
    limit=graph.meta['usable_stamina']+1e-7
    keep &= forward+backward<=limit
    accepted &= keep[edges].all(axis=1) & (forward[edges[:,0]]+graph.stamina+backward[edges[:,1]]<=limit)
    cells=np.floor((graph.points-np.asarray(graph.meta['bounds'][0]))/cell_metres).astype(np.int64)
    # Only mutually connected standing samples can share a flight neighborhood.
    # Separate floors, obstacles and isolated platforms never merge by proximity.
    local=(accepted & (graph.kinds==0) &
           (cells[edges[:,0]]==cells[edges[:,1]]).all(axis=1))
    ids=np.flatnonzero(local)
    order=np.lexsort((graph.seconds[ids],edges[ids,1],edges[ids,0]));ids=ids[order]
    pairs=edges[ids]
    if len(ids):ids=ids[np.r_[True,(pairs[1:]!=pairs[:-1]).any(axis=1)]]
    matrix=csr_matrix((graph.seconds[ids],edges[ids].T),shape=(n,n))
    _,labels=connected_components(matrix,directed=True,connection='strong')
    grounds=graph.ground_ids;_,clusters=np.unique(labels[grounds],return_inverse=True)
    centers=(cells[grounds]+.5)*cell_metres+np.asarray(graph.meta['bounds'][0])
    distance=np.linalg.norm(graph.points[grounds]-centers,axis=1)
    order=np.lexsort((grounds,distance,clusters));ordered=clusters[order]
    roots=grounds[order[np.r_[True,ordered[1:]!=ordered[:-1]]]] if len(order) else grounds
    ids=ids[labels[edges[ids,0]]==labels[edges[ids,1]]]
    matrix=csr_matrix((graph.seconds[ids],edges[ids].T),shape=(n,n))
    forward=dijkstra(matrix,indices=roots,min_only=True)
    backward=dijkstra(matrix.T.tocsr(),indices=roots,min_only=True)
    air=accepted & np.isin(graph.kinds,[5,7]) & (graph.modes[edges]==0).all(axis=1)
    ids=np.flatnonzero(air)
    seconds=forward[edges[ids,0]]+graph.seconds[ids]+backward[edges[ids,1]]
    # Keep all nondominated time/stamina variants for each primitive and
    # unknown-time class. No movement type or repetition quota is introduced.
    order=np.lexsort((graph.stamina[ids],seconds,graph.unknown[ids],graph.kinds[ids],
                      labels[edges[ids,1]],labels[edges[ids,0]]))
    groups=np.column_stack([labels[edges[ids[order]]],graph.kinds[ids[order]],graph.unknown[ids[order]]])
    boundaries=np.r_[0,np.flatnonzero((groups[1:]!=groups[:-1]).any(axis=1))+1,len(order)] if len(order) else [0]
    chosen=[]
    for lo,hi in zip(boundaries[:-1],boundaries[1:]):
        rows=order[lo:hi];values=graph.stamina[ids[rows]]
        chosen.extend(ids[rows[np.r_[True,values[1:]<np.minimum.accumulate(values)[:-1]]]])
    selected=np.r_[np.flatnonzero(accepted&~air),np.asarray(chosen,dtype=np.int64)]
    # All standing samples remain available to endpoint access and sampling.
    representatives=np.flatnonzero(keep);remap=np.full(n,-1,np.int32)
    remap[representatives]=np.arange(len(representatives))
    stats=dict(source_states=n,states=len(representatives),source_edges=len(edges),edges=len(selected),
               flight_candidates=int(air.sum()),retained_flights=len(chosen),cell_metres=float(cell_metres),
               feasible_surface_connections_preserved=True)
    progress('surface skeleton '+str(stats),flush=True)
    return Skeleton(representatives,selected,remap[edges[selected]],stats)
