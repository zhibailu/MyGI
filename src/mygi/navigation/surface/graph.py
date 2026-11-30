"""Shared read-only graph operations, independent of preparation storage."""
import numpy as np
from functools import cached_property
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from .contracts import NAMES, RETIRED_CODES


class EdgeLookup:
    """Resolve a directed pair through sorted CSR rows, without a giant dict."""
    def __init__(self,matrix,winners):
        self.matrix=matrix;self.winners=winners

    def __getitem__(self,pair):
        a,b=pair;lo,hi=self.matrix.indptr[a:a+2]
        at=int(lo)+int(np.searchsorted(self.matrix.indices[lo:hi],b))
        if at>=hi or self.matrix.indices[at]!=b:raise KeyError(pair)
        return int(self.winners[at])


class NavigationGraph:
    def require_query_ready(self):
        if not self.geometry_ready:
            raise ValueError('This graph has unfinished offline connection verification; rebuild it before querying')
        if np.isin(self.kinds,list(RETIRED_CODES)).any():
            raise ValueError('This graph contains retired motion capabilities; update it before querying')

    def _finish(self):
        self.ground_ids=np.flatnonzero(self.modes==0)
        self.tree=cKDTree(self.points[self.ground_ids])
        self.float_ids=np.flatnonzero(self.modes==2)
        self.float_tree=cKDTree(self.points[self.float_ids])
        self.terminal_ids=np.flatnonzero(np.isin(self.modes,[0,2]))
        # Facts are small, authoritative query inputs; keep them resident with
        # the decoded graph rather than requiring its preparation files later.
        self.water
        for value in vars(self).values():
            if isinstance(value,np.ndarray):value.flags.writeable=False
        for a in (self.matrix.data,self.matrix.indices,self.matrix.indptr):a.flags.writeable=False

    @cached_property
    def water(self):
        from mygi.world.water_support import WaterSurface
        path=getattr(self,'fact_files',{}).get('water.npz')
        return WaterSurface.load(path) if path is not None else None

    def search_matrix(self,allowed=None,view=None):
        from .search_index import search_arrays
        mask=np.ones(len(self.edges),bool) if allowed is None else np.isin(self.kinds,[NAMES.index(m) for m in allowed])
        if hasattr(self,'air_status'):mask&=self.air_status==1
        if view is not None:mask &= view.enabled
        costs=self.seconds if view is None else view.seconds
        ids=np.flatnonzero(mask);index=search_arrays(self.edges[ids],costs[ids],len(self.points))
        matrix=csr_matrix((index['matrix_data'],index['matrix_indices'],index['matrix_indptr']),shape=(len(self.points),)*2)
        return matrix,EdgeLookup(matrix,ids[index['winner_edges']])

    def describe(self,nodes,lookup=None,elapsed=0.,edge_ids=None):
        lookup=self.edge_lookup if lookup is None else lookup
        actions=[];known=0.;unknown=0;unknown_metres=0.
        def append(kind,path,seconds,missing=0):
            nonlocal unknown_metres
            distance=float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum())
            if missing:unknown_metres+=distance
            if distance<1e-10:return
            if actions and actions[-1]['mode']==kind:
                actions[-1]['points'].extend(np.asarray(path)[1:].tolist())
                actions[-1]['seconds']+=seconds;actions[-1]['unknown_phases']+=missing
            else:actions.append(dict(mode=kind,points=np.asarray(path).tolist(),seconds=seconds,unknown_phases=missing))
        for step,(a,b) in enumerate(zip(nodes,nodes[1:])):
            i=lookup[a,b] if edge_ids is None else edge_ids[step]
            for mode,path,seconds,missing in self.phases(i):
                append(NAMES[mode],path,seconds,missing)
            known+=float(self.seconds[i]);unknown+=int(self.unknown[i])
        for action in actions:
            if action['mode']=='swim':
                action['display_points']=(np.asarray(action['points'])+[0,self.meta['body']['height']*self.meta['body']['swim_height_ratio'],0]).tolist()
        return dict(status='complete',nodes=nodes,actions=actions,known_seconds=known,
                    equivalent_metres=known*self.meta['run_mps'],unknown_switches=unknown,
                    timing_complete=not unknown,unknown_motion_metres=unknown_metres,query_ms=elapsed*1000,
                    optimality='minimum known-time lower bound on the stored graph' if unknown else 'minimum time on the stored graph')
