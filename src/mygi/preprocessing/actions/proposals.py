"""Pack explicit generated phases into numeric, shared geometry records."""
import numpy as np
from pathlib import Path
from itertools import chain
from tempfile import TemporaryDirectory
from ..storage import row_table

# Working-set budget in edges, not a candidate or motion limit. Every batch is
# retained and the final shared-span table is deduplicated across all batches.
BATCH_EDGES = 65536


def pack(edges, paths, modes, constraints, metrics, resources=None, normal_y=None, missing=None):
    """Inputs have edge/phase leading axes; zero-length phases are omitted."""
    # Generators reuse their bounded input buffers after yielding. A packed
    # record owns its edge table, just as it owns its derived phase arrays.
    edges=np.array(edges,dtype=np.int64,copy=True).reshape(-1,2)
    paths=np.asarray(paths,dtype=float)
    if not len(edges):
        paths=paths.reshape(0,len(modes),2,3)
    count,width=paths.shape[:2]
    lengths=np.linalg.norm(paths[:,:,1]-paths[:,:,0],axis=2)
    keep=lengths>1e-10;keep[~keep.any(axis=1),0]=True
    row,phase=np.nonzero(keep);p=paths[row,phase]
    reverse=np.zeros(len(p),bool)
    for axis in range(2,-1,-1):
        unequal=p[:,0,axis]!=p[:,1,axis]
        reverse[unequal]=p[unequal,0,axis]>p[unequal,1,axis]
    canonical=p.copy();canonical[reverse]=canonical[reverse,::-1]
    flags=np.broadcast_to(constraints,(count,width))[row,phase]
    unique,inverse=row_table(np.column_stack([canonical.reshape(-1,6),flags]))
    def values(a,last=()):return np.broadcast_to(a,(count,width)+last)[row,phase]
    return dict(edges=edges,edge_offsets=np.r_[0,np.cumsum(np.bincount(row,minlength=count))],
        paths=unique[:,:6].reshape(-1,2,3),constraints=unique[:,6].astype(np.uint8),
        segment_ids=inverse.astype(np.int32),reverse=reverse,
        phase_modes=values(modes).astype(np.uint8),metrics=values(metrics,(5,)),
        resource_metrics=np.zeros((len(row),3)) if resources is None else values(resources,(3,)),
        normal_y=np.zeros(len(row)) if normal_y is None else values(normal_y),
        missing=np.zeros(len(row),np.uint8) if missing is None else values(missing).astype(np.uint8),
        source_edges=np.full(count,-1,dtype=np.int64))


def pack_batches(batches):
    """Spool bounded packs, then assemble the same globally shared geometry.

    Candidate/phase order is preserved. Only each batch's already unique spans
    enter the final sort, rather than every expanded phase of every candidate.
    Scratch files are private, unsealed and removed on success or exceptions.
    """
    iterator=iter(batches)
    try:first=next(iterator)
    except StopIteration:raise ValueError('At least one (possibly empty) phase pack required') from None
    try:second=next(iterator)
    except StopIteration:return first
    batches=chain((first,second),iterator)
    del first,second
    with TemporaryDirectory(prefix='mygi-proposals-') as scratch:
        files=[];counts=[];example=None;constants={};variable=set()
        for g in batches:
            if example is None:example={k:(v.shape[1:],v.dtype) for k,v in g.items()}
            counts.append((len(g['edges']),len(g['segment_ids']),len(g['paths'])))
            path=Path(scratch)/f'{len(files)}.npz'
            for key in ('resource_metrics','normal_y','source_edges'):
                a=g[key]
                if not len(a) or key in variable:continue
                if np.all(a==a[0]) and (key not in constants or np.array_equal(constants[key],a[0])):
                    constants[key]=np.array(a[0],copy=True)
                else:constants.pop(key,None);variable.add(key)
            np.savez(path,**g);files.append(path)
        if example is None:raise ValueError('At least one (possibly empty) phase pack required')
        totals=np.sum(counts,axis=0,dtype=np.int64);edges,phases,spans=map(int,totals)
        table=np.empty((spans,7),float);cursor=0
        for path,(_,_,n) in zip(files,counts):
            with np.load(path,allow_pickle=False) as g:
                table[cursor:cursor+n,:6]=g['paths'].reshape(-1,6)
                table[cursor:cursor+n,6]=g['constraints']
            cursor+=n
        unique,inverse=row_table(table)
        del table
        if len(unique)>np.iinfo(np.int32).max:raise ValueError('Shared span index exceeds int32 protocol')
        result=dict(paths=unique[:,:6].reshape(-1,2,3),constraints=unique[:,6].astype(np.uint8),
                    edge_offsets=np.empty(edges+1,np.int64),segment_ids=np.empty(phases,np.int32))
        result['edge_offsets'][0]=0
        edge_fields={'edges','source_edges'}
        for key,(tail,dtype) in example.items():
            if key not in result:
                shape=((edges if key in edge_fields else phases),)+tail
                result[key]=(np.broadcast_to(constants[key],shape) if key in constants else np.empty(shape,dtype=dtype))
        e=p=s=0
        for path,(ne,np_,ns) in zip(files,counts):
            with np.load(path,allow_pickle=False) as g:
                result['edge_offsets'][e+1:e+ne+1]=g['edge_offsets'][1:]+p
                result['segment_ids'][p:p+np_]=inverse[s:s+ns][g['segment_ids']]
                for key in example:
                    if key in {'paths','constraints','edge_offsets','segment_ids'} or key in constants:continue
                    at,n=(e,ne) if key in edge_fields else (p,np_)
                    result[key][at:at+n]=g[key]
            e+=ne;p+=np_;s+=ns
        return result
