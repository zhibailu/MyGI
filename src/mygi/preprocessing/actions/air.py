"""Forward flight from surface boundaries, sharing departure probes per state."""
import json
import time
from collections import Counter
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from ..source import SurfaceGraph
from mygi.navigation.surface.contracts import NAMES
from mygi.world.path_checks import swept_clear
from mygi.preprocessing.storage import load, save
from mygi.world.holding import HoldingBody, surface_pose


def extend(directory, world, resources, identity):
    graph=SurfaceGraph(directory);began=time.perf_counter()
    body=HoldingBody(**graph.meta['body'])
    scene,mesh,_,bounds,_,_=world
    arrays=load(graph.directory/'graph.npz')
    # One departure strip per boundary state and angular cell. Ground interior
    # has no direct cliff departure; it reaches these states through shared walk.
    degree=np.bincount(graph.edges[graph.kinds==0,0],minlength=len(graph.points))
    boundary=np.flatnonzero((graph.modes==0)&(degree<3))
    angles=np.arange(8)*np.pi/4
    headings=np.column_stack([np.cos(angles),np.sin(angles)])
    probes=departures(dict(points=graph.points,modes=graph.modes),graph.edges[graph.kinds==0],
                      scene,bounds,graph.meta['spacing'],body)
    launched,owners,approaches,directions=(probes[k] for k in ('starts','owners','approaches','directions'))
    tree=cKDTree(graph.points[graph.ground_ids]);candidates=[];paths=[];kinds=[];seconds=[];arcs=[];attacks=[];stamina=[]
    duration=resources.usable_stamina/resources.glide.stamina_per_second
    velocity=resources.glide.velocity(directions)
    slope=np.cos(np.radians(body.stand_slope));total=0
    for kind in (4,5):
        if kind==4:
            ends=launched.copy();ends[:,1]=bounds[0,1]
        else:
            ends=launched+velocity*duration
        arrivals=[];landings=[]
        for at,hits in enumerate(scene.segments(launched,ends)):
            if not hits or hits[0].normal[1]<slope:continue
            _,landing=surface_pose(hits[0].position,hits[0].normal,body,climbable=False)
            if landing is None or not np.all((landing>=bounds[0])&(landing<=bounds[1])):continue
            arrivals.append(at);landings.append(landing)
        arrivals=np.asarray(arrivals,np.int64);landings=np.asarray(landings,float).reshape(-1,3)
        # Preserve each ray's neighbor traversal and candidate order. Assemble
        # native arrays once, instead of constructing seven points and computing
        # the same approach lengths separately for every neighboring state.
        near=tree.query_ball_point(landings,graph.meta['spacing'],return_sorted=False)
        sizes=np.fromiter(map(len,near),dtype=np.int64,count=len(near))
        row=np.repeat(np.arange(len(near)),sizes)
        targets=graph.ground_ids[np.concatenate(near).astype(np.int64)] if len(row) else np.empty(0,np.int64)
        keep=np.abs(graph.points[targets,1]-landings[row,1])<=body.height/2
        row,targets=row[keep],targets[keep];at=arrivals[row];landing=landings[row]
        bend=landing if kind==5 else launched[at]
        flight=(np.linalg.norm((bend-launched[at])[:,[0,2]],axis=1)/resources.glide.horizontal_speed if kind==5 else np.zeros(len(at)))
        candidates.append(np.column_stack([owners[at],targets]))
        paths.append(np.stack([graph.points[owners[at]],approaches[at],launched[at],bend,landing,graph.points[targets],graph.points[targets]],axis=1))
        known=(np.linalg.norm(approaches[at]-graph.points[owners[at]],axis=1)+
               np.linalg.norm(launched[at]-approaches[at],axis=1)+
               np.linalg.norm(graph.points[targets]-landing,axis=1))/graph.meta['run_mps']+flight
        seconds.append(known);stamina.append(flight*resources.glide.stamina_per_second)
        kinds.append(np.full(len(at),kind,np.uint8));arcs.append((kind-4)*len(launched)+at);attacks.append(np.full(len(at),kind==4,bool))
        total+=len(at);print(NAMES[kind],'candidates total',total,flush=True)
    natural_count=total
    # Cancellation branches have their own generator and immutable layer.
    paths,candidates,kinds,seconds,arcs,attacks,stamina=(np.concatenate(parts) for parts in (paths,candidates,kinds,seconds,arcs,attacks,stamina))
    # Unpublished candidates: the layer pipeline certifies their geometry
    # offline before any queryable index can be published.
    arrays['air_status']=np.r_[np.ones(len(arrays['edges']),dtype=np.uint8),np.zeros(len(candidates),dtype=np.uint8)]
    arrays['air_arc']=np.r_[np.full(len(arrays['edges']),-1,dtype=np.int64),np.asarray(arcs,dtype=np.int64)]
    # Short switches are intentionally ignored by user policy. Attack descent
    # itself remains explicitly uncalibrated, never claimed as a total time.
    arrays['air_attack']=np.r_[np.zeros(len(arrays['edges']),dtype=bool),np.asarray(attacks,dtype=bool)]
    arrays['paths']=np.concatenate([np.concatenate([arrays['paths'],np.repeat(arrays['paths'][:,-1:, :],3,axis=1)],axis=1),paths])
    arrays['edges']=np.concatenate([arrays['edges'],candidates]);arrays['kinds']=np.r_[arrays['kinds'],kinds]
    arrays['seconds']=np.r_[arrays['seconds'],np.maximum(seconds,1e-9)];arrays['unknown']=np.r_[arrays['unknown'],np.asarray(attacks,dtype=np.uint8)]
    if 'stamina' in arrays:
        arrays['stamina']=np.r_[arrays['stamina'],stamina]
    # Keep alternate action types between the same states. CSR duplicates must
    # not sum their times; select the least current estimate for graph search.
    ids=np.arange(len(arrays['edges']))
    output=graph.directory.parent/identity;output.mkdir(parents=True,exist_ok=True)
    save(output/'graph.npz',arrays)
    np.savez_compressed(output/'world.npz',vertices=mesh.vertices,faces=mesh.faces)
    (output/'world-index.json').write_text(json.dumps(scene.index),encoding='utf-8')
    matrix=csr_matrix((np.ones(len(ids)),(arrays['edges'][:,0],arrays['edges'][:,1])),shape=(len(graph.points),)*2)
    count,labels=connected_components(matrix,directed=True,connection='strong');sizes=np.bincount(labels)
    meta=dict(graph.meta,identity=identity,parent=graph.meta['identity'],edges=len(ids),
        actions=dict(Counter(NAMES[int(k)] for k in arrays['kinds'])),strong_components=count,
        largest_component=int(sizes.max()) if len(sizes) else 0,largest_ground=int(np.bincount(labels[graph.ground_ids],minlength=count).max(initial=0)),
        air_seconds=time.perf_counter()-began,air_direction_cells=8,air_boundary_states=len(boundary),
        air_path_schema=2,glide_mps=resources.glide.horizontal_speed,glide_attack_spacing=graph.meta['spacing'],
        glide_attack_candidates=len(candidates)-natural_count)
    meta.pop('inputs',None);meta.pop('files',None)
    meta['build_seconds']+=meta['air_seconds'];meta['limits']=[x for x in meta['limits'] if x!='air primitives pending']+['eight heading discretization','glide attack bends sampled at surface spacing','attack descent travel time uncalibrated','unpublished candidates; offline certification required']
    (output/'manifest.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print('SAVED',output,json.dumps(meta),flush=True)
    return output


def departures(states, walk_edges, scene, bounds, spacing, body, progress=print):
    """Shared launch probes, independent of flight or attack parameters."""
    degree=np.bincount(walk_edges[:,0],minlength=len(states['points']))
    boundary=np.flatnonzero((states['modes']==0)&(degree<3))
    angles=np.arange(8)*np.pi/4;headings=np.column_stack([np.cos(angles),np.sin(angles)])
    starts=np.repeat(states['points'][boundary],8,axis=0)
    owners=np.repeat(boundary,8);directions=np.tile(headings,(len(boundary),1))
    feet=starts.copy();active=np.ones(len(starts),bool);launched=[];out_owners=[];approaches=[];out_dirs=[]
    step=.2;slope=np.cos(np.radians(body.stand_slope));total=0
    for offset in np.arange(step,spacing*1.5+step,step):
        ids=np.flatnonzero(active)
        if not len(ids):break
        probes=feet[ids].copy();probes[:,[0,2]]=starts[ids][:,[0,2]]+directions[ids]*offset
        rows=scene.segments(probes+[0,.55,0],probes-[0,.55,0])
        supported=np.fromiter((bool(row) and row[0].normal[1]>=slope for row in rows),bool,count=len(ids))
        if supported.any():feet[ids[supported]]=[row[0].position for row,keep in zip(rows,supported) if keep]
        failed=ids[~supported];active[failed]=False
        launch=probes[~supported].copy();launch[:,[0,2]]+=directions[failed]*body.radius
        keep=np.all((launch>=bounds[0])&(launch<=bounds[1]),axis=1)
        selected=failed[keep]
        launched.append(launch[keep]);out_owners.append(owners[selected]);approaches.append(feet[selected].copy());out_dirs.append(directions[selected])
        total+=len(selected)
        progress(f'departure {offset:.1f}, launches {total}',flush=True)
    def joined(parts,width):return np.concatenate(parts).reshape(-1,width) if parts else np.empty((0,width))
    launched=joined(launched,3);owners=np.concatenate(out_owners) if out_owners else np.empty(0,np.int64)
    approaches=joined(approaches,3);directions=joined(out_dirs,2)
    valid=scene.ground_support_mask(states['points'][owners],approaches,body.height/2,body.stand_slope)
    return dict(starts=launched[valid],owners=owners[valid],approaches=approaches[valid],directions=directions[valid])


def flight_limits(launches, scene, resources):
    """First point collision limits branch proposals; certification remains separate."""
    starts=launches['starts'];velocity=resources.glide.velocity(launches['directions'])
    duration=resources.usable_stamina/resources.glide.stamina_per_second
    travel=np.full(len(starts),duration*resources.glide.horizontal_speed)
    for at,hits in enumerate(scene.segments(starts,starts+velocity*duration)):
        if hits:travel[at]=np.linalg.norm((np.asarray(hits[0].position)-starts[at])[[0,2]])
    return dict(travel=travel)
