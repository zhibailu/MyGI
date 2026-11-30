"""Compile preparation artifacts into the single installed graph format."""
from collections import Counter
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from mygi.navigation.surface.contracts import NAMES, RETIRED_CODES
from mygi.navigation.surface import array_codec
from .store import digest, file_digest, write_json
from .skeleton import contract


def phase_arrays(graph):
    if not graph.layers:
        # Historical inputs retain their original readiness and phase meaning.
        return (graph.paths, graph.kinds, graph.seconds, graph.unknown,
                np.arange(len(graph.edges)+1))
    paths=[]; modes=[]; times=[]; missing=[]; offsets=[]
    base=0
    for g,c in graph.layers:
        p=g['paths'][g['segment_ids']].copy();p[g['reverse']]=p[g['reverse'],::-1]
        paths.append(p);modes.append(g['phase_modes']);times.append(c['phase_seconds']);missing.append(g['missing'])
        offsets.append(g['edge_offsets']+base);base+=len(p)
    counts=np.empty(len(graph.edges),np.int64);starts=np.empty(len(graph.edges),np.int64)
    for layer,o in enumerate(offsets):
        mask=graph.layer_ids==layer;local=graph.layer_edges[mask]
        starts[mask]=o[local];counts[mask]=np.diff(o)[local]
    edge_offsets=np.r_[0,np.cumsum(counts)]
    refs=np.repeat(starts-edge_offsets[:-1],counts)+np.arange(edge_offsets[-1])
    return (np.concatenate(paths),np.concatenate(modes),np.concatenate(times),
            np.concatenate(missing),(edge_offsets,refs))


def project_phases(paths,modes,times,missing,references,offsets,merge):
    """Store one polyline per contiguous movement, not per collision-test span."""
    ids=np.asarray(references);count=len(ids);width=paths.shape[1]
    if not count:
        return (np.empty((0,3)),np.zeros(1,np.uint32),np.zeros(len(offsets),np.uint32),
                np.empty(0,np.uint8),np.empty(0),np.empty(0,np.uint32))
    owners=np.repeat(np.arange(len(offsets)-1),np.diff(offsets))
    start=np.ones(count,bool)
    if merge:
        start[1:]=(owners[1:]!=owners[:-1]) | (modes[ids[1:]]!=modes[ids[:-1]]) | ((missing[ids[1:]]>0)!=(missing[ids[:-1]]>0))
    groups=np.flatnonzero(start);sizes=np.diff(np.r_[groups,count]);edge=owners[groups]
    group_counts=np.bincount(edge,minlength=len(offsets)-1)
    # Each source span contributes its tail; only a group's first span also
    # contributes its first point. Preserve every original vertex and order.
    columns=np.tile(np.arange(width),count)
    retain=(columns!=0)|np.repeat(start,width)
    refs=(np.repeat(ids*width,width)+columns)[retain]
    points=paths.reshape(-1,3)[refs]
    seconds=np.empty(len(groups))
    # NumPy's contiguous sum has a defined reduction order. Group by span count
    # to retain the previous per-group sum, instead of a different reduceat sum.
    for size in np.unique(sizes):
        selected=np.flatnonzero(sizes==size)
        source=ids[groups[selected,None]+np.arange(size)]
        seconds[selected]=times[source].sum(axis=1)
    if merge:seconds[group_counts[edge]==1]=np.nan
    return (points,np.r_[0,np.cumsum(sizes*(width-1)+1)].astype(np.uint32),
            np.r_[0,np.cumsum(group_counts)].astype(np.uint32),modes[ids[groups]].astype(np.uint8),
            seconds,np.add.reduceat(missing[ids],groups).astype(np.uint32))


def compile_graph(graph, destination, *, cell_metres=None, guidance_step=None, aliases=(), progress=print):
    if np.isin(graph.kinds,list(RETIRED_CODES)).any():
        raise ValueError('Retired motion capabilities must be removed before compilation')
    inputs=dict(source=graph.meta['identity'],cell_metres=cell_metres,guidance_step=guidance_step,aliases=sorted(aliases),
                compiler=file_digest(Path(__file__)),skeleton=file_digest(Path(__file__).with_name('skeleton.py')),
                array_codec=file_digest(Path(array_codec.__file__)))
    identity=digest(inputs);destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    output=destination/identity
    if output.exists():
        record=json.loads((output/'manifest.json').read_text(encoding='utf-8'))
        for name,expected in record['files'].items():
            if file_digest(output/name)!=expected:raise ValueError('Damaged compiled graph: '+name)
        return output
    skeleton=contract(graph,cell_metres,progress=progress) if cell_metres is not None and graph.geometry_ready else None
    if skeleton is None:
        representatives=np.arange(len(graph.points))
        selected=np.flatnonzero(graph.air_status==1) if hasattr(graph,'air_status') else np.arange(len(graph.edges))
        edges=graph.edges[selected]
    else:
        representatives=skeleton.representatives;selected=skeleton.source_edges;edges=skeleton.edges
    seconds=graph.seconds[selected];stamina=getattr(graph,'stamina',np.zeros(len(graph.edges)))[selected]
    order=np.lexsort((seconds,edges[:,1],edges[:,0]))
    edges=edges[order].astype(np.int32);seconds=seconds[order];stamina=stamina[order];selected=selected[order]
    progress('packing certified action chains',flush=True)
    paths,modes,times,missing,source_offsets=phase_arrays(graph)
    if isinstance(source_offsets,tuple):source_offsets,source_refs=source_offsets
    else:source_refs=np.arange(len(paths))
    counts=np.diff(source_offsets)[selected]
    phase_offsets=np.r_[0,np.cumsum(counts)]
    expanded=np.repeat(source_offsets[selected]-phase_offsets[:-1],counts)+np.arange(phase_offsets[-1])
    phase_ids=source_refs[expanded]
    paths,point_offsets,phase_offsets,modes,times,missing=project_phases(paths,modes,times,missing,phase_ids,phase_offsets,guidance_step is not None)
    coordinates,inverse=np.unique(np.concatenate([graph.points[representatives],paths]),axis=0,return_inverse=True)
    n=len(representatives)
    state_points=inverse[:n];phase_points=inverse[n:]
    coordinate_data=dict(coordinates=coordinates)
    if guidance_step is not None:
        if not np.isfinite(guidance_step) or guidance_step<=0 or np.sqrt(3)*guidance_step/2>.01:
            raise ValueError('Guidance coordinate error must stay within one centimetre')
        # Ground contacts used by endpoint collision checks remain exact.
        # Intermediate guidance geometry is not a new collision certificate.
        exact=np.unique(state_points[np.isin(graph.modes[representatives],[0,2])])
        loose=np.ones(len(coordinates),bool);loose[exact]=False
        origin=np.rint(coordinates.mean(axis=0)/guidance_step)*guidance_step
        grid=np.rint((coordinates[loose]-origin)/guidance_step).astype(np.int64)
        grid,inverse=np.unique(grid,axis=0,return_inverse=True)
        mapping=np.empty(len(coordinates),np.int32)
        mapping[loose]=inverse;mapping[exact]=len(grid)+np.arange(len(exact))
        small=np.int16 if not len(grid) or max(abs(grid.min()),abs(grid.max()))<=np.iinfo(np.int16).max else np.int32
        coordinate_data=dict(coordinate_origin=origin,coordinate_grid=grid.astype(small),precise_points=coordinates[exact])
        state_points=mapping[state_points];phase_points=mapping[phase_points]
    first=np.r_[True,np.any(edges[1:]!=edges[:-1],axis=1)] if len(edges) else np.empty(0,bool)
    winners=np.flatnonzero(first)
    payload=dict(**coordinate_data,state_points=state_points.astype(np.int32),modes=graph.modes[representatives],
        ground_areas=graph.ground_areas,
        edges=edges,kinds=graph.kinds[selected],seconds=seconds.astype(np.float32) if guidance_step else seconds,
        stamina=stamina,unknown=graph.unknown[selected],
        phase_offsets=phase_offsets,phase_point_offsets=point_offsets,
        phase_points=phase_points.astype(np.int32),phase_modes=modes,
        phase_seconds=times.astype(np.float32) if guidance_step else times,phase_missing=missing,
        winners=winners.astype(np.int32),
        matrix_indptr=np.r_[0,np.cumsum(np.bincount(edges[winners,0],minlength=n))].astype(np.int32),
        out_offsets=np.r_[0,np.cumsum(np.bincount(edges[:,0],minlength=n))].astype(np.int32))
    with TemporaryDirectory(prefix='.pending-',dir=destination) as temporary:
        staging=Path(temporary);array_codec.save(staging/'runtime.npz',payload)
        for name in ('world.npz','world-index.json'):
            shutil.copyfile(graph.world_directory/name,staging/name)
        for name,path in getattr(graph,'fact_files',{}).items():
            if Path(name).name!=name:raise ValueError('Invalid capability fact name')
            shutil.copyfile(path,staging/name)
        for name in ('air-demo.json','audit.json'):
            if (graph.directory/name).is_file():shutil.copyfile(graph.directory/name,staging/name)
        pending=0 if graph.geometry_ready else int(np.count_nonzero(graph.air_status!=1))
        meta=dict(graph.meta,identity=identity,format='surface-runtime-v2',source_identity=graph.meta['identity'],
            geometry_ready=graph.geometry_ready,pending=pending,states=n,edges=len(edges),
            actions=dict(Counter(NAMES[int(i)] for i in payload['kinds'])),
            storage=dict(exact_coordinates=guidance_step is None,guidance_step=guidance_step,
                         exact_ground_contacts=True,seconds_dtype=str(payload['seconds'].dtype),phases=len(modes)),
            approximation=None if skeleton is None else skeleton.stats,aliases=sorted(aliases),compile_inputs=inputs)
        if getattr(graph,'fact_files',{}):meta['fact_names']=sorted(graph.fact_files)
        for key in ('states_ref','world_ref','layers','source_candidates','candidate_inputs','files','inputs','fact_refs',
                    'timing','resources','swimming','fact_identities','build_inputs','pricing_rules'):
            meta.pop(key,None)
        meta['files']={p.name:file_digest(p) for p in staging.iterdir() if p.name!='manifest.json'}
        write_json(staging/'manifest.json',meta);staging.rename(output)
    return output
