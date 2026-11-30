"""Arbitrary-point access to a frozen surface graph, checked on source geometry."""
import time
from heapq import heappush,heappop
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from mygi.world.holding import HoldingBody,surface_pose
from mygi.world.path_checks import swept_clear


def remaining_cost(graph, costs, terminals, terminal_costs, mask):
    """Exact optimistic cost to any terminal on the permitted directed graph."""
    n=len(graph.modes);ids=np.flatnonzero(mask)
    edges=graph.edges[ids]
    order=np.lexsort((costs[ids],edges[:,1],edges[:,0]));ids=ids[order];edges=edges[order]
    if len(ids):ids=ids[np.r_[True,(edges[1:]!=edges[:-1]).any(axis=1)]]
    # Reverse every connection and add one virtual source for nonzero terminal
    # access costs. Parallel connections contribute their minimum, never a sum.
    matrix=csr_matrix((np.r_[costs[ids],terminal_costs],
        (np.r_[graph.edges[ids,1],np.full(len(terminals),n)],
         np.r_[graph.edges[ids,0],terminals])),shape=(n+1,n+1))
    return dijkstra(matrix,directed=True,indices=n)[:n]


def resource_path(graph,starts,start_costs,goals,goal_costs,allowed,start_stamina=None,goal_stamina=None,view=None):
    """Nondominated time/stamina labels; support restores the offline budget.

    No per-action quota or label cap. Every stored parallel action remains a
    candidate, even if its time is worse but its resource demand is lower.
    """
    from .graph import NAMES
    kinds=set(range(len(NAMES))) if allowed is None else {NAMES.index(m) for m in allowed}
    limit=graph.meta['usable_stamina'];front={};labels=[];heap=[]
    mask=np.isin(graph.kinds,list(kinds))
    if hasattr(graph,'air_status'):mask &= graph.air_status==1
    if view is not None:mask &= view.enabled
    costs=graph.seconds if view is None else view.seconds
    time_left=remaining_cost(graph,costs,goals,goal_costs,mask)
    # A continuous resource segment ends at supported ground or at the goal.
    # This lower bound ignores later segments, so it cannot discard a feasible
    # route and immediately rejects water/wall arrivals that cannot reach rest.
    rests=np.flatnonzero(graph.modes==0)
    terminals=np.unique(np.r_[rests,goals])
    end_cost=dict(zip(map(int,goals),np.zeros(len(goals)) if goal_stamina is None else goal_stamina))
    end_cost.update(dict.fromkeys(map(int,rests),0.))
    resource_left=remaining_cost(graph,graph.stamina,terminals,[end_cost[int(i)] for i in terminals],mask)
    goals=dict(zip(map(int,goals),map(float,goal_costs)));best=np.inf;winner=None
    extra={} if goal_stamina is None else dict(zip(goals,map(float,goal_stamina)))
    def add(node,seconds,stamina,parent,edge):
        if not np.isfinite(time_left[node]) or stamina+resource_left[node]>limit+1e-7:return
        old=front.setdefault(node,[])
        if any(labels[i][1]<=seconds and labels[i][2]<=stamina for i in old):return
        old[:]=[i for i in old if not (seconds<=labels[i][1] and stamina<=labels[i][2])]
        index=len(labels);labels.append((node,seconds,stamina,parent,edge));old.append(index)
        heappush(heap,(seconds+time_left[node],index))
    initial=np.zeros(len(starts)) if start_stamina is None else start_stamina
    for node,cost,used in zip(starts,start_costs,initial):
        if used<=limit:add(int(node),float(cost),float(used),None,None)
    while heap:
        estimate,index=heappop(heap)
        if estimate>=best:break
        node,seconds,used,parent,edge=labels[index]
        if index not in front[node]:continue
        if node in goals and used+extra.get(node,0.)<=limit and seconds+goals[node]<best:best=seconds+goals[node];winner=index
        for at in graph.out_order[graph.out_offsets[node]:graph.out_offsets[node+1]]:
            if not mask[at]:continue
            required=used+float(graph.stamina[at])
            if required>limit+1e-7:continue
            target=int(graph.edges[at,1])
            add(target,seconds+float(costs[at]),0. if graph.modes[target]==0 else required,index,int(at))
    if winner is None:return None
    nodes=[];edges=[];index=winner
    while index is not None:
        node,seconds,used,parent,edge=labels[index];nodes.append(node)
        if edge is not None:edges.append(edge)
        index=parent
    return nodes[::-1],edges[::-1]


def peak_stamina(graph,edge_ids,initial=0.,final=0.):
    used=peak=initial
    for i in edge_ids:
        used+=float(graph.stamina[i]);peak=max(peak,used)
        if graph.modes[graph.edges[i,1]]==0:used=0.
    return max(peak,used+final)


def ground_access(graph, scene, point):
    point=np.asarray(point,dtype=float)
    body=HoldingBody(**graph.meta['body'])
    candidates=graph.tree.query_ball_point(point,graph.meta['spacing']*2)
    ids=graph.ground_ids[candidates]
    ids=ids[np.abs(graph.points[ids,1]-point[1])<=body.height/2]
    if not len(ids):return ids,np.empty(0)
    starts=np.repeat(point[None,:],len(ids),axis=0)
    valid=scene.ground_support_mask(starts,graph.points[ids],body.height/2,body.stand_slope)
    if graph.water is not None:
        valid &= graph.water.permits(np.stack([starts,graph.points[ids]],axis=1),body.height*body.stop_swim_height_ratio)
    ids=ids[valid]
    if len(ids):
        paths=np.stack([np.repeat(point[None,:],len(ids),axis=0),graph.points[ids]],axis=1)
        ids=ids[swept_clear(scene,paths,body)]
    return ids,np.linalg.norm(graph.points[ids]-point,axis=1)/graph.meta['run_mps']


def access(graph,scene,point,allowed=None):
    height=None if graph.water is None else graph.water.height(point)
    body=HoldingBody(**graph.meta['body'])
    floating=height is not None and abs(point[1]-(height-body.height*body.swim_height_ratio))<1e-6
    if not floating:return ground_access(graph,scene,point)
    # An aquatic endpoint must enter through its own domain, not bypass the
    # certified shoreline by using a nearby submerged ground association.
    if not len(graph.float_ids) or (allowed is not None and 'swim' not in allowed):
        return np.empty(0,np.int64),np.empty(0)
    near=graph.float_ids[graph.float_tree.query_ball_point(point,graph.meta['spacing']*2)]
    near=near[np.abs(graph.points[near,1]-point[1])<1e-6]
    if len(near):
        paths=np.stack([np.repeat(np.asarray(point)[None],len(near),axis=0),graph.points[near]],axis=1)
        good=np.array([graph.water.supported(a,b,body) for a,b in paths],bool)&swept_clear(scene,paths,body)
        near=near[good]
    return near,np.linalg.norm(graph.points[near]-point,axis=1)/graph.meta['swim_mps']


def standing_point(graph,scene,point):
    """Interpret a picked source surface as its capsule root when necessary."""
    p=np.asarray(point,float);body=HoldingBody(**graph.meta['body'])
    if graph.water is not None:
        h=graph.water.height(p)
        if h is not None:
            root=p.copy();root[1]=h-body.height*body.swim_height_ratio
            # Display guidance may be centimetre-quantized. Normalize the pick
            # to the exact water fact before any physical clearance checks.
            step=graph.meta.get('storage',{}).get('guidance_step') or 0.
            tolerance=max(1e-6,np.sqrt(3)*step/2)
            floating=abs(p[1]-root[1])<=tolerance
            surface=abs(p[1]-h)<=tolerance
            if floating or (surface and not scene.ground_support_mask([p],[p],body.height/2,body.stand_slope)[0]):
                if scene.capsules_clear_mask([root+[0,body.radius,0]],[root+[0,body.height-body.radius,0]],body.radius,tolerance=1e-6)[0]:return root
    if scene.capsules_clear_mask([p+[0,body.radius,0]],[p+[0,body.height-body.radius,0]],body.radius,tolerance=1e-6)[0]:return p
    hits=scene.segments([p+[0,body.height/2,0]],[p-[0,body.height/2,0]])[0]
    candidates=[]
    for hit in hits:
        mode,root=surface_pose(hit.position,hit.normal,body,climbable=False)
        if mode=='stand' and scene.capsules_clear_mask([root+[0,body.radius,0]],[root+[0,body.height-body.radius,0]],body.radius,tolerance=1e-6)[0]:candidates.append(root)
    return min(candidates,key=lambda root:np.linalg.norm(root-p)) if candidates else p


def route(graph,scene,start,goal,allowed=None,*,view=None):
    graph.require_query_ready()
    if view is not None and view.graph_identity!=graph.meta['identity']:raise ValueError('Cost view belongs to another graph')
    began=time.perf_counter()
    result=_route(graph,scene,start,goal,allowed,view)
    result['edge_ids']=result.pop('_edge_ids',[])
    result.update(validation_retries=0,stored_edge_checks=0,artifact_writes=0,
                  total_ms=(time.perf_counter()-began)*1000)
    return result


def _route(graph,scene,start,goal,allowed=None,view=None):
    began=time.perf_counter();start=standing_point(graph,scene,start);goal=standing_point(graph,scene,goal)
    a,ac=access(graph,scene,start,allowed);b,bc=access(graph,scene,goal,allowed)
    rate=graph.meta.get('swim_stamina_per_second',0.)
    ast=ac*np.where(graph.modes[a]==2,rate,0.);bst=bc*np.where(graph.modes[b]==2,rate,0.)
    asc,bsc=ac,bc
    if view is not None:
        asc,am=view.endpoint(start,graph.points[a],np.where(graph.modes[a]==2,8,0),ac)
        bsc,bm=view.endpoint(goal,graph.points[b],np.where(graph.modes[b]==2,8,0),bc)
        a,ac,ast,asc=a[am],ac[am],ast[am],asc[am]
        b,bc,bst,bsc=b[bm],bc[bm],bst[bm],bsc[bm]
    attached=time.perf_counter()
    if not len(a) or not len(b):
        return dict(status='endpoint_unattached',start_connections=len(a),goal_connections=len(b),
                    attachment_ms=(attached-began)*1000)
    n=len(graph.points)
    base,lookup=(graph.matrix,graph.edge_lookup) if allowed is None and view is None else graph.search_matrix(allowed,view)
    order=np.argsort(a)
    matrix=csr_matrix((np.r_[base.data,asc[order]],np.r_[base.indices,a[order]],
                       np.r_[base.indptr,len(base.data)+len(a)]),shape=(n+1,n+1))
    distance,previous=dijkstra(matrix,directed=True,indices=n,return_predecessors=True)
    at=int(np.argmin(distance[b]+bsc));end=int(b[at])
    if not np.isfinite(distance[end]):return dict(status='graph_disconnected',query_ms=(time.perf_counter()-attached)*1000,attachment_ms=(attached-began)*1000)
    nodes=[end]
    while previous[nodes[-1]]!=n:nodes.append(int(previous[nodes[-1]]))
    nodes.reverse();first=nodes[0]
    edge_ids=[lookup[x,y] for x,y in zip(nodes,nodes[1:])]
    start_at=int(np.flatnonzero(a==first)[0])
    if hasattr(graph,'stamina') and peak_stamina(graph,edge_ids,ast[start_at],bst[at])>graph.meta['usable_stamina']+1e-7:
        constrained=resource_path(graph,a,asc,b,bsc,allowed,ast,bst,view)
        if constrained is None:return dict(status='resource_disconnected',query_ms=(time.perf_counter()-attached)*1000,attachment_ms=(attached-began)*1000)
        nodes,edge_ids=constrained;first=nodes[0];end=nodes[-1];at=int(np.flatnonzero(b==end)[0])
        start_at=int(np.flatnonzero(a==first)[0])
    searched=time.perf_counter()
    result=graph.describe(nodes,lookup,edge_ids=edge_ids)
    result['_edge_ids']=edge_ids
    if hasattr(graph,'stamina'):result.update(peak_stamina=peak_stamina(graph,edge_ids,ast[start_at],bst[at]),usable_stamina=graph.meta['usable_stamina'])
    before=float(ac[np.flatnonzero(a==first)[0]]);after=float(bc[at])
    def endpoint(p,q,node,seconds):
        action=dict(mode='swim' if graph.modes[node]==2 else 'walk',points=[list(p),list(q)],seconds=seconds)
        if graph.modes[node]==2:action['display_points']=(np.asarray(action['points'])+[0,graph.meta['body']['height']*graph.meta['body']['swim_height_ratio'],0]).tolist()
        return action
    result['actions'].insert(0,endpoint(start,graph.points[first],first,before))
    result['actions'].append(endpoint(graph.points[end],goal,end,after))
    result['known_seconds']+=before+after
    result['equivalent_metres']=result['known_seconds']*graph.meta['run_mps']
    if view is not None:
        result.update(policy_id=view.policy.identity,
            selection_cost_metres=float(view.seconds[edge_ids].sum()+asc[start_at]+bsc[at])*graph.meta['run_mps'],
            optimality='minimum policy cost on the stored graph; subject to stamina')
    result['attachment_ms']=(attached-began)*1000
    result['search_ms']=(searched-attached)*1000
    result['expansion_ms']=(time.perf_counter()-searched)*1000
    result['query_ms']=(time.perf_counter()-attached)*1000
    return result


def route_nodes(graph, start, goal, allowed=None,*,view=None):
    graph.require_query_ready()
    if view is not None and view.graph_identity!=graph.meta['identity']:raise ValueError('Cost view belongs to another graph')
    began=time.perf_counter()
    if allowed is None and view is None:
        matrix=graph.matrix;lookup=graph.edge_lookup
    else:
        matrix,lookup=graph.search_matrix(allowed,view)
    distance,previous=dijkstra(matrix,directed=True,indices=int(start),return_predecessors=True)
    if not np.isfinite(distance[goal]):return dict(status='graph_disconnected',query_ms=(time.perf_counter()-began)*1000)
    nodes=[int(goal)]
    while nodes[-1]!=start:nodes.append(int(previous[nodes[-1]]))
    nodes.reverse()
    edge_ids=[lookup[x,y] for x,y in zip(nodes,nodes[1:])]
    if hasattr(graph,'stamina') and 'usable_stamina' in graph.meta:
        if peak_stamina(graph,edge_ids)>graph.meta['usable_stamina']+1e-7:
            constrained=resource_path(graph,[start],[0.],[goal],[0.],allowed,view=view)
            if constrained is None:return dict(status='resource_disconnected',query_ms=(time.perf_counter()-began)*1000)
            nodes,edge_ids=constrained
    result=graph.describe(nodes,lookup,time.perf_counter()-began,edge_ids=edge_ids)
    if view is not None:
        result.update(policy_id=view.policy.identity,edge_ids=edge_ids,selection_cost_metres=float(view.seconds[edge_ids].sum())*graph.meta['run_mps'],
            optimality='minimum policy cost on the stored graph; subject to stamina')
    if hasattr(graph,'stamina') and 'usable_stamina' in graph.meta:
        result.update(peak_stamina=peak_stamina(graph,edge_ids),usable_stamina=graph.meta['usable_stamina'])
    return result
