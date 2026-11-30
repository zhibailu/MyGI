"""Join separate source tessellations only over continuously supported ground."""
from collections import Counter
import json
import time
import numpy as np
from scipy.sparse.csgraph import connected_components
from ..source import SurfaceGraph
from mygi.navigation.surface.contracts import NAMES
from mygi.world.path_checks import swept_clear
from mygi.preprocessing.storage import load, save
from mygi.world.holding import HoldingBody


def _representatives(scene,pa,pb,groups,body,progress=print):
    """First clear proposal per group, preserving round/group selection order."""
    pending=[(group,0) for group in groups if len(group)]
    accepted=[];checked=0
    while pending:
        depth=max(1,scene.query_batch_size(1024)//len(pending))
        sizes=np.asarray([min(depth,len(group)-at) for group,at in pending])
        batch=np.concatenate([group[at:at+n] for (group,at),n in zip(pending,sizes)])
        owner=np.repeat(np.arange(len(pending)),sizes)
        rank=np.arange(len(batch))-np.repeat(np.cumsum(sizes)-sizes,sizes)
        a,b=pa[batch],pb[batch]
        valid=scene.ground_support_mask(a,b,body.height/2,body.stand_slope)
        ids=np.flatnonzero(valid)
        if len(ids):valid[ids]&=swept_clear(scene,np.stack([a[ids],b[ids]],axis=1),body)
        ids=np.flatnonzero(valid)
        _,first=np.unique(owner[ids],return_index=True);wins=ids[first]
        wins=wins[np.lexsort((owner[wins],rank[wins]))]
        accepted.extend(batch[wins].tolist());checked+=len(batch)
        done=np.zeros(len(pending),bool);done[owner[wins]]=True
        pending=[(group,at+n) for (group,at),n,ok in zip(pending,sizes,done) if not ok and at+n<len(group)]
        progress('ground cells',len(accepted),'checked',checked,'remaining',len(pending),flush=True)
    return np.asarray(accepted,dtype=int),checked


def connect(directory, world, resources, timing, identity):
    began=time.perf_counter();g=SurfaceGraph(directory)
    scene,mesh,_,_,_,_=world;body=HoldingBody(**g.meta['body'])
    spacing=g.meta['spacing'];ground=g.ground_ids
    _,labels=connected_components(g.matrix[ground][:,ground],directed=False)
    pairs=g.tree.query_pairs(spacing*1.5,output_type='ndarray')
    pairs=pairs[labels[pairs[:,0]]!=labels[pairs[:,1]]]
    pa,pb=g.points[ground[pairs[:,0]]],g.points[ground[pairs[:,1]]]
    length=np.linalg.norm(pb-pa,axis=1)
    # One closest proposal for each pair of components in each spatial cell.
    # Failed proposals do not prove the cell blocked: all proposals below are
    # tested for support before selecting a representative clear connection.
    cell=np.floor(((pa+pb)/2-np.asarray(g.meta['bounds'])[0])/spacing).astype(int)
    component=np.sort(labels[pairs],axis=1)
    keys=np.column_stack([component,cell])
    _,inverse=np.unique(keys,axis=0,return_inverse=True)
    order=np.lexsort((length,inverse));groups=np.split(order,np.flatnonzero(np.diff(inverse[order]))+1)
    accepted,checked=_representatives(scene,pa,pb,groups,body)
    edges=ground[pairs[accepted]];paths=np.stack([pa[accepted],pb[accepted]],axis=1)
    paths=np.concatenate([paths,np.repeat(paths[:,-1:,:],g.paths.shape[1]-2,axis=1)],axis=1)
    arrays=load(g.directory/'graph.npz')
    arrays['edges']=np.concatenate([g.edges,edges,edges[:,::-1]])
    arrays['paths']=np.concatenate([g.paths,paths,paths[:,::-1]])
    arrays['kinds']=np.r_[g.kinds,np.zeros(len(edges)*2,dtype=np.uint8)]
    arrays['seconds']=np.r_[g.seconds,np.tile(length[accepted]/g.meta['run_mps'],2)]
    arrays['unknown']=np.r_[g.unknown,np.zeros(len(edges)*2,dtype=np.uint8)]
    # Attachment is reversible at the same low contact; down-climbing must be
    # able to return to support instead of ending in a one-way dead state.
    ids=np.flatnonzero(g.kinds==2)
    arrays['edges']=np.r_[arrays['edges'],g.edges[ids,::-1]]
    arrays['paths']=np.r_[arrays['paths'],g.paths[ids,::-1]]
    arrays['kinds']=np.r_[arrays['kinds'],g.kinds[ids]]
    arrays['seconds']=np.r_[arrays['seconds'],g.seconds[ids]]
    arrays['unknown']=np.r_[arrays['unknown'],g.unknown[ids]]
    # Keep the elapsed movement part of a handoff. Unknown entry/exit time is
    # separate; it must not make all of its geometric travel free as well.
    handoff=np.flatnonzero(np.isin(arrays['kinds'],[2,3]))
    delta=np.diff(arrays['paths'][handoff],axis=1)
    arrays['seconds'][handoff]=timing.handoff(delta)
    stamina=np.zeros(len(arrays['edges']))
    climb=np.flatnonzero(arrays['kinds']==1)
    normal=g.normals[arrays['edges'][climb,0]]
    delta=np.diff(arrays['paths'][climb],axis=1)
    up=np.tile([0.,1.,0.],(len(normal),1))-normal[:,1,None]*normal
    up/=np.linalg.norm(up,axis=1)[:,None]
    rise=np.einsum('ijk,ik->ij',delta,up)
    side=np.linalg.norm(delta-rise[:,:,None]*up[:,None,:],axis=2)
    stamina[climb]=(np.abs(rise).sum(1)*resources.climb.rates(normal)+
                    side.sum(1)*resources.climb.rates(normal,True))
    stamina[handoff]=np.linalg.norm(np.diff(arrays['paths'][handoff],axis=1),axis=2).sum(1)*resources.climb.events_per_cycle*resources.climb.maximum_charge/min(resources.climb.vertical_cycle_metres,resources.climb.lateral_cycle_metres)
    arrays['stamina']=stamina
    output=g.directory.parent/identity;output.mkdir(parents=True,exist_ok=True)
    save(output/'graph.npz',arrays)
    np.savez_compressed(output/'world.npz',vertices=mesh.vertices,faces=mesh.faces)
    (output/'world-index.json').write_text(json.dumps(scene.index),encoding='utf-8')
    meta=dict(g.meta,identity=identity,parent=g.meta['identity'],edges=len(arrays['edges']),ground_cells_checked=checked,
        ground_bridge_pairs=len(accepted),ground_connection_seconds=time.perf_counter()-began,
        actions=dict(Counter(NAMES[int(k)] for k in arrays['kinds'])))
    meta.pop('inputs',None);meta.pop('files',None)
    meta['usable_stamina']=resources.usable_stamina
    meta['build_seconds']+=meta['ground_connection_seconds']
    (output/'manifest.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    result=SurfaceGraph(output);count,labels=connected_components(result.matrix,directed=True,connection='strong')
    sizes=np.bincount(labels);ground_sizes=np.bincount(labels[ground],minlength=count)
    meta.update(strong_components=count,largest_component=int(sizes.max()) if len(sizes) else 0,largest_ground=int(ground_sizes.max()) if len(ground_sizes) else 0)
    (output/'manifest.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print('SAVED',output,json.dumps(meta),flush=True)
    return output
