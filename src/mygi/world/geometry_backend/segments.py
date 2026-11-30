"""Columnar intersection transport and producer-owned source materialization."""
from dataclasses import dataclass, field
import time

import numpy as np

from ..geometry import SurfaceHit, SurfaceContacts


@dataclass
class TileHits:
    tile: int
    owners: np.ndarray
    faces: np.ndarray
    distances: np.ndarray


@dataclass
class SegmentHits:
    rows: int
    tiles: list[TileHits] = field(default_factory=list)
    resolved: dict[int,list[SurfaceHit]] = field(default_factory=dict)

    def slice(self,begin,end):
        tiles=[]
        for tile in self.tiles:
            selected=(tile.owners>=begin)&(tile.owners<end)
            if selected.any():tiles.append(TileHits(tile.tile,tile.owners[selected]-begin,
                                                  tile.faces[selected],tile.distances[selected]))
        return SegmentHits(end-begin,tiles,{i-begin:h for i,h in self.resolved.items() if begin<=i<end})

    @classmethod
    def concatenate(cls,parts):
        offset=0;tiles=[];resolved={}
        for part in parts:
            tiles.extend(TileHits(t.tile,t.owners+offset,t.faces,t.distances) for t in part.tiles)
            resolved.update({i+offset:h for i,h in part.resolved.items()});offset+=part.rows
        return cls(offset,tiles,resolved)


def ordered_hits(hits):
    owners=np.concatenate([t.owners for t in hits.tiles]) if hits.tiles else np.empty(0,np.int64)
    distances=np.concatenate([t.distances for t in hits.tiles]) if hits.tiles else np.empty(0)
    clamped=np.maximum(0.,distances);order=np.lexsort((clamped,owners))
    ordered=owners[order]
    tied=(ordered[1:]==ordered[:-1])&(np.diff(clamped[order])<=1e-8)
    ambiguous=np.unique(ordered[1:][tied])
    skip=np.zeros(hits.rows,bool);skip[ambiguous]=True
    for i in hits.resolved:skip[i]=True
    ambiguous=ambiguous[[i not in hits.resolved for i in ambiguous]] if len(ambiguous) else ambiguous
    return owners,order,ambiguous,skip


def refine(source,starts,ends,ambiguous,metrics):
    if not len(ambiguous):return []
    at=time.perf_counter();rows=source.segments(starts[ambiguous],ends[ambiguous])
    if metrics is not None:
        metrics['cpu_geometry_seconds']=metrics.get('cpu_geometry_seconds',0.)+time.perf_counter()-at
        metrics['coincident_rays_refined']=metrics.get('coincident_rays_refined',0)+len(ambiguous)
    return rows


def first_contacts(source,starts,ends,hits,metrics=None):
    """The same stable first hit, without metadata or per-hit Python objects."""
    starts,ends=np.asarray(starts,float).reshape(-1,3),np.asarray(ends,float).reshape(-1,3)
    if hits.rows!=len(starts):raise ValueError('Intersection row count mismatch')
    positions=np.full_like(starts,np.nan);normals=np.full_like(starts,np.nan)
    owners,order,ambiguous,skip=ordered_hits(hits)
    selected=order[np.r_[True,np.diff(owners[order])!=0]] if len(order) else order
    chosen=np.zeros(len(owners),bool);chosen[selected]=True;offset=0
    directions=(ends-starts)/np.linalg.norm(ends-starts,axis=1)[:,None]
    for batch in hits.tiles:
        keep=chosen[offset:offset+len(batch.owners)]&~skip[batch.owners];offset+=len(batch.owners)
        ids=batch.owners[keep]
        positions[ids]=starts[ids]+directions[ids]*batch.distances[keep,None]
        normals[ids]=source._tile(source.index['tiles'][batch.tile]).face_normals[batch.faces[keep]]
    for i,row in zip(ambiguous,refine(source,starts,ends,ambiguous,metrics)):
        if row:positions[i]=row[0].position;normals[i]=row[0].normal
    for i,row in hits.resolved.items():
        if row:positions[i]=row[0].position;normals[i]=row[0].normal
    return SurfaceContacts(positions,normals)


def materialize(source,starts,ends,hits,metrics=None):
    """Restore the original winding, attribution, stable ordering and CPU ties.

    Only compact hit columns cross the device service boundary. Object creation
    and exact CPU refinement belong to the producer's original source scene.
    """
    starts,ends=np.asarray(starts,float).reshape(-1,3),np.asarray(ends,float).reshape(-1,3)
    if hits.rows!=len(starts):raise ValueError('Intersection row count mismatch')
    delta=ends-starts;directions=delta/np.linalg.norm(delta,axis=1)[:,None]
    results=[[] for _ in starts]
    # Detect ties in columns before constructing objects. Those rows must use
    # the original CPU predicate, so building their discarded SurfaceHits is
    # wasted work. lexsort is stable: equal hits retain tile/face arrival order.
    _,_,ambiguous,skip=ordered_hits(hits)
    activation=source.index.get('activation','not_decoded')
    for batch in hits.tiles:
        keep=~skip[batch.owners]
        if not keep.any():continue
        tile=source.index['tiles'][batch.tile];mesh=source._tile(tile)
        face_ends,tables=source._source_table(tile)
        owners,faces,distances=(a[keep] for a in (batch.owners,batch.faces,batch.distances))
        positions=(starts[owners]+directions[owners]*distances[:,None]).tolist()
        unique,inverse=np.unique(faces,return_inverse=True)
        pieces=np.searchsorted(face_ends,unique,side='right')
        metadata=[]
        for face,piece,normal in zip(unique.tolist(),pieces.tolist(),mesh.face_normals[unique].tolist()):
            item=tile['pieces'][piece];local=face-(int(face_ends[piece-1]) if piece else 0)
            metadata.append((face,tuple(normal),item['name'],item.get('scene_group',''),tables[piece].at(local)))
        # Metadata is immutable and computed once per distinct source face,
        # rather than once per ray hit. Positions remain per-hit values.
        for owner,distance,position,index in zip(owners.tolist(),np.maximum(0.,distances).tolist(),positions,inverse.tolist()):
            face,normal,name,group,tag=metadata[index]
            results[owner].append(SurfaceHit(tuple(position),normal,distance,source.kind,tile['file'],face,name,group,activation,tag))
    results=[sorted(row,key=lambda hit:hit.distance) for row in results]
    for i,row in zip(ambiguous,refine(source,starts,ends,ambiguous,metrics)):results[i]=row
    for i,row in hits.resolved.items():results[i]=row
    return results
