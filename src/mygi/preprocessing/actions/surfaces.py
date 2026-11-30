"""Source-adjacent stationary states, surface moves and local handoffs."""
from collections import Counter
from dataclasses import asdict
import hashlib
import json
import time
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from mygi.world.holding import surface_pose
from ..states import canonical, poses, sample
from mygi.navigation.surface.contracts import NAMES
from mygi.world.path_checks import swept_clear
from mygi.preprocessing.storage import save, DESCRIPTION
from .surface_connections import connections



def build(settings, selection, world, model, timing, identity, provenance, spacing=2., progress=print, state_arrays=None):
    began=time.perf_counter();body=model.body
    scene,mesh,tags,bounds,water,ref=world
    def report(stage,done,total):
        if done==total or done%4096<512:progress(f'{stage} {done}/{total}',flush=True)
    progress(f'source {len(mesh.faces)} triangles',flush=True)
    states=canonical(sample(world,model,spacing,progress) if state_arrays is None else state_arrays)
    triangles,normals,modes,contacts,points=(states[k] for k in ('triangles','normals','modes','contacts','points'))
    # Group collinear source edges, then intersect intervals. This handles
    # unequal subdivisions/T junctions instead of requiring identical edges.
    pairs,portals=connections(triangles,modes,bounds[0])
    pa=poses(portals,normals[pairs[:,0]],body);pb=poses(portals,normals[pairs[:,1]],body)
    # Ground contact rolls across a ridge. Interpolating the two normal-offset
    # contact poses cuts the capsule into every convex terrain edge, even on
    # gently triangulated slopes. Intersect both offset planes instead.
    ground_pair=modes[pairs[:,0]]==0
    na=normals[pairs[ground_pair,0]];nb=normals[pairs[ground_pair,1]]
    join=portals[ground_pair]+(na+nb)*body.radius/(1+np.einsum('ij,ij->i',na,nb))[:,None]-[0,body.radius,0]
    pa[ground_pair]=join;pb[ground_pair]=join
    # The same offset-plane constraint applies to the wall capsule's axis.
    # Its support height depends on the sign of each face's vertical normal.
    wall_pair=~ground_pair
    na=normals[pairs[wall_pair,0]];nb=normals[pairs[wall_pair,1]]
    cosine=np.einsum('ij,ij->i',na,nb)
    center=(pa[wall_pair]+pb[wall_pair])/2+[0,body.height/2,0]
    delta=center-portals[wall_pair];half=body.height/2-body.radius
    da=body.radius+half*np.abs(na[:,1])-np.einsum('ij,ij->i',na,delta)
    db=body.radius+half*np.abs(nb[:,1])-np.einsum('ij,ij->i',nb,delta)
    determinant=1-cosine*cosine
    ca=np.divide(da-cosine*db,determinant,out=da.copy(),where=determinant>1e-10)
    cb=np.divide(db-cosine*da,determinant,out=np.zeros_like(db),where=determinant>1e-10)
    join=center+ca[:,None]*na+cb[:,None]*nb-[0,body.height/2,0]
    pa[wall_pair]=join;pb[wall_pair]=join
    paths=np.stack([points[pairs[:,0]],pa,pb,points[pairs[:,1]]],axis=1)
    progress(f'local surface connections {len(pairs)}',flush=True)
    good=swept_clear(scene,paths,body,report)
    pairs,paths=pairs[good],paths[good]
    speeds=timing.speeds
    edge_rows=np.stack([pairs,pairs[:,::-1]],axis=1).reshape(-1,2)
    path_rows=np.stack([paths,paths[:,::-1]],axis=1).reshape(-1,4,3)
    kind_rows=modes[edge_rows[:,0]].copy()
    length=np.linalg.norm(np.diff(paths,axis=1),axis=2).sum(axis=1)
    time_rows=np.repeat(length/speeds['run'],2)
    wall_move=kind_rows==1
    u,v=edge_rows[wall_move].T;n=normals[u]
    delta=contacts[v]-contacts[u];up=np.array([0.,1.,0.])-n[:,1,None]*n
    up/=np.sqrt(np.vecdot(up,up))[:,None]
    rise=np.vecdot(delta,up);side=delta-rise[:,None]*up
    time_rows[wall_move]=timing.climb(rise,np.sqrt(np.vecdot(side,side)))
    unknown_rows=np.zeros(len(edge_rows),np.uint8)
    # Attach and mantle are local state handoffs, not whole-wall searches.
    ground=np.flatnonzero(modes==0);wall=np.flatnonzero(modes==1)
    tree=cKDTree(points[ground]);near=tree.query_ball_point(points[wall],body.height)
    sizes=np.fromiter(map(len,near),np.int64,count=len(near))
    w=np.repeat(wall,sizes)
    g=ground[np.concatenate(near).astype(np.int64)] if len(w) else np.empty(0,np.int64)
    n=normals[w][:,[0,2]];horizontal=np.sqrt(np.vecdot(n,n))
    outward=np.divide(n,horizontal[:,None],out=np.zeros_like(n),where=horizontal[:,None]>=1e-6)
    d=points[g]-points[w];offset=points[g][:,[0,2]]-contacts[w][:,[0,2]]
    lateral=np.abs(np.vecdot(offset,np.column_stack([-outward[:,1],outward[:,0]])))
    depth=np.vecdot(offset,outward);planar=d[:,[0,2]]
    attach=(np.abs(d[:,1])<=.35)&(depth>=0)&(np.sqrt(np.vecdot(planar,planar))<=body.radius*2+.4)
    mantle=(d[:,1]>0)&(d[:,1]<=body.height-body.radius)&(depth>=-.8)&(depth<0)
    keep=(horizontal>=1e-6)&(lateral<=spacing/2)&(attach|mantle)
    g,w,attach=g[keep],w[keep],attach[keep]
    candidates=np.column_stack([np.where(attach,g,w),np.where(attach,w,g)])
    candidate_paths=np.stack([points[g],points[g],points[w],points[w]],axis=1)
    lifted=points[w].copy();lifted[:,1]=points[g,1]+.12
    candidate_paths[~attach]=np.stack([points[w],lifted,points[g],points[g]],axis=1)[~attach]
    candidate_kinds=np.where(attach,2,3).astype(np.uint8)
    if len(candidates):
        progress(f'local handoffs {len(candidates)}',flush=True)
        good=swept_clear(scene,candidate_paths,body,report)
        edge_rows=np.concatenate([edge_rows,candidates[good]])
        path_rows=np.concatenate([path_rows,candidate_paths[good]])
        kind_rows=np.r_[kind_rows,candidate_kinds[good]]
        time_rows=np.r_[time_rows,np.zeros(good.sum())]
        unknown_rows=np.r_[unknown_rows,np.ones(good.sum(),np.uint8)]
    # Collapse duplicate pairs by the lowest current time estimate; modes on
    # a pair are fixed by its surface states, so this loses no action category.
    time_rows=np.maximum(time_rows,1e-9)
    _,first,groups=np.unique(edge_rows,axis=0,return_index=True,return_inverse=True)
    order=np.lexsort((np.arange(len(edge_rows)),time_rows,groups))
    ordered=groups[order]
    winners=order[np.r_[True,ordered[1:]!=ordered[:-1]]] if len(order) else np.empty(0,int)
    ids=winners[np.argsort(first)]
    arrays=dict(points=points,contacts=contacts,normals=normals,modes=modes,
                triangles=triangles,edges=np.asarray(edge_rows,dtype=int).reshape(-1,2)[ids],paths=np.asarray(path_rows,dtype=float).reshape(-1,4,3)[ids],
                kinds=np.asarray(kind_rows,dtype=np.uint8)[ids],seconds=np.asarray(time_rows)[ids],unknown=np.asarray(unknown_rows,dtype=np.uint8)[ids])
    payload=hashlib.sha256(mesh.vertices.tobytes()+mesh.faces.tobytes()).hexdigest()
    directory=settings.surface_graphs/selection/identity
    directory.mkdir(parents=True,exist_ok=True)
    save(directory/'graph.npz',arrays)
    matrix=csr_matrix((np.ones(len(ids)),(arrays['edges'][:,0],arrays['edges'][:,1])),shape=(len(points),)*2)
    count,labels=connected_components(matrix,directed=True,connection='strong')
    sizes=np.bincount(labels);largest=int(sizes.argmax()) if len(sizes) else -1
    meta=dict(schema=1,selection=selection,identity=identity,build_inputs=provenance,storage=DESCRIPTION,source_sha256=payload,spacing=spacing,
              bounds=bounds.tolist(),body=asdict(body),states=len(points),edges=len(ids),
              actions=dict(Counter(NAMES[int(k)] for k in arrays['kinds'])),
              strong_components=count,largest_component=int(sizes.max()) if len(sizes) else 0,largest_ground=int(sum((labels==largest)&(modes==0))),
              ground_states=int(sum(modes==0)),run_mps=speeds['run'],build_seconds=time.perf_counter()-began,
              limits=['finite source-surface discretization','axis climb time approximation',
                      'attach/mantle timing unknown','air primitives pending','no game execution validation'])
    (directory/'manifest.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    progress(json.dumps(meta),flush=True)
    return directory
