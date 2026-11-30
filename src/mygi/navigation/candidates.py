"""Air-only boundary proposals; wall ascents are discovered on their surface."""
from dataclasses import dataclass
from time import perf_counter
from heapq import heappush, heappop
from itertools import count

import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class Candidate:
    source: int
    target: int
    mode: str
    edge_cost: float


class PortalSet:
    def __init__(self, rows):
        self.rows = rows
    def __len__(self):return len(self.rows)
    def __getitem__(self, i):
        row = self.rows[i]
        return Candidate(int(row[0]),int(row[1]),('drop','glide')[int(row[2])],float(row[3]))
    def __iter__(self):
        return (self[i] for i in range(len(self)))


class CandidateIndex:
    def __init__(self, points, labels, geometry, modes, *, departure_count=None):
        self.points, self.labels, self.geometry = points, labels, geometry
        self.modes = modes
        self.departure_count = len(points) if departure_count is None else departure_count
        self.regions, owners = np.unique(labels, return_inverse=True)
        self.lows=np.full((len(self.regions),3),np.inf)
        self.highs=np.full((len(self.regions),3),-np.inf)
        np.minimum.at(self.lows,owners,points)
        np.maximum.at(self.highs,owners,points)
        if 'climb' in modes:raise ValueError('Climbing uses surface discovery, not endpoint pairs')
        self.radius = geometry.air_radius(modes)

    def region_costs(self, stats, deadline):
        # Region AABBs deliberately underestimate distances. Exact boundary
        # samples are loaded only for a pair on the current region path.
        # This avoids constructing the Cartesian product of all scene samples.
        lows,highs = self.lows,self.highs
        costs = np.full((len(self.regions), len(self.regions)), np.inf)
        for i in range(len(self.regions)):
            if perf_counter() >= deadline:
                return None
            horizontal = np.maximum(np.maximum(lows[:, [0,2]]-highs[i,[0,2]],
                                                lows[i,[0,2]]-highs[:,[0,2]]),0.)
            gap = np.linalg.norm(horizontal,axis=1)
            for mode in self.modes:
                if mode == 'walk':continue
                height = np.maximum(0.,lows[i,1]-highs[:,1])
                possible = (highs[i,1]>lows[:,1]) & (gap<=self.radius)
                if mode=='drop':possible &= gap<=self.geometry.drop_radius
                elif self.geometry.resources is not None:
                    possible &= gap<=self.geometry.resources.glide_range_limit
                    flight=self.geometry.glide_dynamics
                    possible &= gap*flight.descent_speed <= (highs[i,1]-lows[:,1])*flight.horizontal_speed
                lengths = np.hypot(height,gap)
                costs[i,possible] = np.minimum(costs[i,possible], lengths[possible])
        np.fill_diagonal(costs,0.)
        stats['region_pairs'] = int(np.count_nonzero(np.isfinite(costs)))-len(self.regions)
        return costs

    def ranked_batches(self, source, target, pose, endpoint, backward=False, size=32):
        """Best-first spatial join, globally ordered across all anchor batches.

        An anchor's via-point distance bounds every pair it can produce. Expand
        its KD neighbourhood only when this bound beats the next concrete pair.
        Batch size bounds transport/memory, never the candidate population.
        """
        sources=np.flatnonzero(self.labels[:self.departure_count]==source)
        targets=np.flatnonzero(self.labels==target)
        anchors,partners=(targets,sources) if backward else (sources,targets)
        if not len(anchors) or not len(partners) or not self.radius:return
        tree=cKDTree(self.points[partners][:,[0,2]])
        bounds=np.linalg.norm(self.points[anchors]-pose,axis=1)+np.linalg.norm(self.points[anchors]-endpoint,axis=1)
        order=np.argsort(bounds,kind='stable');cursor=0;queue=[];serial=count();batch=[]
        while cursor<len(order) or queue:
            if cursor<len(order) and (not queue or bounds[order[cursor]]<=queue[0][0]):
                anchor=int(anchors[order[cursor]]);cursor+=1
                neighbours=partners[tree.query_ball_point(self.points[anchor,[0,2]],self.radius)]
                if not len(neighbours):continue
                ai,bi=(neighbours,np.full(len(neighbours),anchor)) if backward else (
                    np.full(len(neighbours),anchor),neighbours)
                kinds=self.geometry.kinds(self.points[ai],self.points[bi],self.modes)
                valid=np.isin(kinds,('drop','glide'))
                ai,bi,kinds=ai[valid],bi[valid],kinds[valid]
                length=np.linalg.norm(self.points[ai]-self.points[bi],axis=1)
                near,far=(self.points[bi],self.points[ai]) if backward else (self.points[ai],self.points[bi])
                ranks=np.linalg.norm(near-pose,axis=1)+length+np.linalg.norm(far-endpoint,axis=1)
                rows=np.column_stack((ai,bi,kinds=='glide',length))
                order_rows=np.argsort(ranks,kind='stable')
                if len(order_rows):
                    i=int(order_rows[0])
                    heappush(queue,(float(ranks[i]),next(serial),rows,ranks,order_rows,0))
                continue
            _,_,rows,ranks,order_rows,cursor_row=heappop(queue)
            batch.append(rows[int(order_rows[cursor_row])])
            cursor_row+=1
            if cursor_row<len(order_rows):
                i=int(order_rows[cursor_row])
                heappush(queue,(float(ranks[i]),next(serial),rows,ranks,order_rows,cursor_row))
            if len(batch)==size:
                yield PortalSet(np.asarray(batch,float));batch=[]
        if batch:yield PortalSet(np.asarray(batch,float))

