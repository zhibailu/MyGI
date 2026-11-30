"""Area-weighted source-world endpoints, without connectivity-conditioned sampling."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time
import numpy as np
from mygi.config import load_settings
from mygi.preprocessing.source import SurfaceGraph
from mygi.preprocessing.actions.surfaces import poses
from mygi.navigation.surface.query import route, access
from mygi.world.holding import HoldingBody
from mygi.world.surface_world import load_surface_world


def audit(directory, count=128, seed=20261127):
    settings=load_settings();graph=SurfaceGraph(directory)
    scene,mesh,_,bounds,water,_=load_surface_world(settings,graph.meta['selection'])
    body=HoldingBody(**graph.meta['body']);rng=np.random.default_rng(seed)
    normals=np.asarray(mesh.face_normals);triangles=np.asarray(mesh.triangles)
    ids=np.flatnonzero(normals[:,1]>=np.cos(np.radians(body.stand_slope)))
    weights=mesh.area_faces[ids];weights=weights/weights.sum()
    points=[];attempted=0;invalid=0
    while len(points)<count*2 and attempted<count*100:
        faces=rng.choice(ids,size=count*2,p=weights)
        bary=rng.dirichlet([1,1,1],size=len(faces))
        contact=np.einsum('ij,ijk->ik',bary,triangles[faces])
        p=poses(contact,normals[faces],body)
        valid=np.all((contact>=bounds[0])&(contact<=bounds[1]),axis=1)
        valid &=scene.capsules_clear_mask(p+[0,body.radius,0],p+[0,body.height-body.radius,0],body.radius,tolerance=1e-6)
        for index,point in enumerate(p):
            for tile in water:
                h=tile.height_at(point[0],point[2])
                if h is not None and h-point[1]>body.height*body.stop_swim_height_ratio:valid[index]=False
        attempted+=len(p);invalid+=int((~valid).sum());points.extend(p[valid].tolist())
    points=np.asarray(points[:count*2]);rows=[];began=time.perf_counter()
    for index,(a,b) in enumerate(zip(points[::2],points[1::2])):
        t=time.perf_counter();result=route(graph,scene,a,b);elapsed=(time.perf_counter()-t)*1000
        row=dict(start=a.tolist(),goal=b.tolist(),wall_ms=elapsed,**result)
        # Baseline uses the same endpoints. It is a comparison of actual stored
        # alternatives, not a test preselecting points that we know connect.
        if result['status']=='complete':
            walk=route(graph,scene,a,b,allowed=['walk'])
            row['walk_status']=walk['status'];row['walk_seconds']=walk.get('known_seconds')
        rows.append(row)
        if index%16==15:print('queries',index+1,'complete',sum(r['status']=='complete' for r in rows),flush=True)
    times=[r['wall_ms'] for r in rows]
    complete=[r for r in rows if r['status']=='complete']
    improved=[r for r in complete if r['walk_seconds'] is not None and r['known_seconds']<r['walk_seconds']-1e-6]
    opened=[r for r in complete if r['walk_status']!='complete']
    summary=dict(identity=graph.meta['identity'],seed=seed,endpoint_sampling='source walkable triangle area; random barycentric position; body/water filtering; no component filter',
        attempted_source_samples=attempted,invalid_source_samples=invalid,pairs=len(rows),statuses=dict(Counter(r['status'] for r in rows)),
        query_ms=dict(p50=float(np.percentile(times,50)),p95=float(np.percentile(times,95)),maximum=float(max(times))),
        multimodal_improved_pairs=len(improved),multimodal_new_reachable_pairs=len(opened),
        chosen_actions=dict(Counter(a['mode'] for r in complete for a in r['actions'])),
        timing_incomplete_routes=sum(not r['timing_complete'] for r in complete),audit_seconds=time.perf_counter()-began)
    (graph.directory/'audit.json').write_text(json.dumps(dict(summary=summary,queries=rows),ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary),flush=True)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('directory',type=Path);parser.add_argument('--count',type=int,default=128)
    args=parser.parse_args();audit(args.directory,args.count)
