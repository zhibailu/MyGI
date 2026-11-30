"""Offline stationary-pose surface patches consumed by the application viewer.

Patches retain original triangle provenance; a center check is a display
approximation, not a continuous-surface or route-connectivity proof.
"""
from collections import Counter
from dataclasses import asdict
import json
import math
from pathlib import Path
import struct

import numpy as np
import trimesh

from .collision_policy import physical_collider
from .geometry import TriangleScene
from .holding import HoldingModel, surface_pose,pose_roots
from .holding_batches import checked
from .holding_cache import identity, current_compute, read_record, write_record
from .prepared import PreparedWorld
from .surface_tags import ColliderTagTable
from .water import load_water_exports


MODES = ('stand', 'climb', 'float', 'shallow')


def clip_polygon(polygon, axis, limit, above):
    """Clip in source coordinates, retaining the actual shoreline boundary."""
    out=[]
    for a,b in zip(polygon,np.roll(polygon,-1,axis=0)):
        da,db=a[axis]-limit,b[axis]-limit
        inside_a=da>=0 if above else da<=0
        inside_b=db>=0 if above else db<=0
        if inside_a:out.append(a)
        if inside_a!=inside_b:out.append(a+(b-a)*da/(da-db))
    return np.asarray(out).reshape(-1,3)


def standing_patches(patch, water, max_depth):
    """Separate dry support from wading support; display wading at water height.

    max_depth retains the previous approximate standing-water policy. Body
    clearance is still checked at the supporting ground, never at the display
    projection. Native water cells supply shoreline and elevation.
    """
    low,high=patch.min(axis=0),patch.max(axis=0)
    # A fully covered AABB below the swimming-depth boundary cannot emit
    # shallow or dry support. Check native cells (including holes) before
    # splitting a triangle against every water cell. Equality retains the
    # original clipping path, including surfaces exactly on the depth limit.
    for tile in water:
        origin=np.asarray(tile.origin)
        if np.any(low[[0,2]]<origin) or np.any(high[[0,2]]>origin+128):continue
        c0,r0=np.maximum(np.floor(low[[0,2]]-origin).astype(int),0)
        c1,r1=np.minimum(np.floor(high[[0,2]]-origin).astype(int),127)
        if c0>c1 or r0>r1:continue
        deep_bits=sum(1<<bit for bit,height in enumerate(tile.levels) if float(height)-max_depth>high[1])
        if deep_bits and np.all((tile.masks[r0:r1+1,c0:c1+1]&deep_bits)!=0):return
    cells=[]
    for tile in water:
        x0,z0=tile.origin
        c0,r0=np.maximum(np.floor(low[[0,2]]-[x0,z0]).astype(int),0)
        c1,r1=np.minimum(np.floor(high[[0,2]]-[x0,z0]).astype(int),127)
        if c0>c1 or r0>r1:continue
        for row,col in zip(*np.nonzero(tile.masks[r0:r1+1,c0:c1+1])):
            x,z=x0+c0+col,z0+r0+row
            h=tile.height_at(x,z)
            if h>low[1]:cells.append((h,x,z))
    remaining=[patch]
    for h,x,z in sorted(set(cells),reverse=True):
        next_remaining=[]
        for polygon in remaining:
            inside=polygon
            for axis,limit,above in ((0,x,True),(0,x+1,False),(2,z,True),(2,z+1,False),(1,h,False)):
                if len(inside)<3:break
                outside=clip_polygon(inside,axis,limit,not above)
                if len(outside)>=3:next_remaining.append(outside)
                inside=clip_polygon(inside,axis,limit,above)
            if len(inside)>=3:
                shallow=clip_polygon(inside,1,h-max_depth,True)
                if len(shallow)>=3:
                    shallow=shallow.copy();shallow[:,1]=h
                    for i in range(1,len(shallow)-1):
                        triangle=shallow[[0,i,i+1]]
                        if np.linalg.norm(np.cross(triangle[1]-triangle[0],triangle[2]-triangle[0]))>1e-12:
                            yield 'shallow',triangle
        remaining=next_remaining
    for polygon in remaining:
        for i in range(1,len(polygon)-1):
            triangle=polygon[[0,i,i+1]]
            if np.linalg.norm(np.cross(triangle[1]-triangle[0],triangle[2]-triangle[0]))>1e-12:
                yield 'stand',triangle


def patches(triangle, spacing):
    a,b,c=triangle
    steps=max(1,math.ceil(max(np.linalg.norm(b-a),np.linalg.norm(c-a),np.linalg.norm(c-b))/spacing))
    u,v=(b-a)/steps,(c-a)/steps
    for i in range(steps):
        for j in range(steps-i):
            p=a+i*u+j*v
            yield np.array([p,p+u,p+v])
            if i+j<steps-1:yield np.array([p+u,p+u+v,p+v])


def patch_batches(triangles, spacing, batch):
    """Original barycentric patches in source order, with bounded native arrays.

    A triangle with s subdivisions emits s**2 patches. Its row i starts at
    i*(2*s-i); invert that prefix to construct an arbitrary output slice without
    a Python loop per patch or allocating the entire subdivided mesh.
    """
    triangles=np.asarray(triangles,float).reshape(-1,3,3)
    if not np.isfinite(spacing) or spacing<=0 or batch<1:
        raise ValueError('Positive patch spacing and batch required')
    delta=np.stack([triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0],
                    triangles[:,2]-triangles[:,1]],axis=1)
    lengths=np.sqrt(np.vecdot(delta,delta))
    steps=np.maximum(1,np.ceil(lengths.max(axis=1)/spacing)).astype(np.int64)
    offsets=np.r_[0,np.cumsum(steps*steps)]
    for begin in range(0,int(offsets[-1]),batch):
        position=np.arange(begin,min(begin+batch,offsets[-1]))
        owners=np.searchsorted(offsets[1:],position,side='right')
        s=steps[owners];local=position-offsets[owners]
        i=np.floor(s-np.sqrt(s*s-local)).astype(np.int64)
        # Correct floating inversion at integral row boundaries.
        i-=i*(2*s-i)>local
        i+=(i+1)*(2*s-i-1)<=local
        remainder=local-i*(2*s-i);j=remainder//2;flipped=remainder%2!=0
        a=triangles[owners,0];u=delta[owners,0]/s[:,None];v=delta[owners,1]/s[:,None]
        p=a+i[:,None]*u+j[:,None]*v
        result=np.stack([p,p+u,p+v],axis=1)
        result[flipped,0]=p[flipped]+u[flipped]
        result[flipped,1]=p[flipped]+u[flipped]+v[flipped]
        yield owners,result


def patch_water_overlap(patches, water):
    """Conservative wet-cell overlap; dry patches need no polygon clipping."""
    low=patches.min(axis=1)[:,[0,2]];high=patches.max(axis=1)[:,[0,2]]
    result=np.zeros(len(patches),bool)
    for tile in water:
        first=np.floor(low-tile.origin).astype(np.int64)
        last=np.floor(high-tile.origin).astype(np.int64)
        inside=np.all((last>=0)&(first<128),axis=1)
        a=np.clip(first,0,127);b=np.clip(last,0,127)+1
        prefix=np.pad((tile.masks!=0).cumsum(0).cumsum(1),((1,0),(1,0)))
        count=prefix[b[:,1],b[:,0]]-prefix[a[:,1],b[:,0]]-prefix[b[:,1],a[:,0]]+prefix[a[:,1],a[:,0]]
        result |= inside&(count>0)
    return result


def build(doc, objects, assets, physics, water_paths, spacing=2., progress=None, *, model, execution=None):
    bounds=np.asarray(doc['bounds']);vertices=[];faces=[];sources=[];offset=0
    for obj in objects:
        if not physical_collider(obj) or 'WaterPlane' in obj['name']:continue
        points,triangles=PreparedWorld.mesh(*assets[obj['mesh']])
        matrix=np.asarray(obj['matrix']);points=points@matrix[:3,:3].T+matrix[:3,3]
        if np.linalg.det(matrix[:3,:3])<0:triangles=triangles[:,::-1]
        t=points[triangles]
        ids=np.flatnonzero(np.all((t.max(axis=1)>=bounds[0]-2)&(t.min(axis=1)<=bounds[1]+2),axis=1))
        used,inverse=np.unique(triangles[ids],return_inverse=True)
        vertices.append(points[used]);faces.append(inverse.reshape(-1,3)+offset);offset+=len(used)
        component=obj.get('source',{}).get('component',['',''])
        fact=physics.get((component[0].lower(),str(component[1])))
        collider=fact['collider'] if fact else (obj.get('collider') or {})
        tag=fact['hierarchy'][0]['state']['tag'] if fact else None
        ranges=collider.get('range_infos',[])
        tags=ColliderTagTable(tag,collider.get('use_range_infos',False),
            tuple(r['range_end'] for r in ranges),tuple(r['tag'] for r in ranges))
        sources.extend((obj['id'],int(i),tags.at(int(i))) for i in ids)
    mesh=trimesh.Trimesh(np.concatenate(vertices),np.concatenate(faces),process=False)
    scene=TriangleScene.__new__(TriangleScene);scene.kind='holding_surface';scene.directory=Path('.')
    scene.index=dict(activation='explicit_candidate_snapshot',tiles=[dict(file='local',bounds=mesh.bounds.tolist(),
        pieces=[dict(name='source collision',triangles=len(mesh.faces))])]);scene.loaded={'local':mesh}
    water,_=load_water_exports(water_paths,bounds) if water_paths else ([],[])
    if execution is not None:scene=execution.scene(scene)
    body=model.body;groups={mode:[] for mode in MODES};provenance={mode:[] for mode in MODES};counts=Counter()
    rejected={};clearance_samples=0

    def candidates():
        nonlocal clearance_samples
        face_ids=[];face_modes=[];unit_normals=[]
        for index in range(len(mesh.faces)):
            normal=mesh.face_normals[index]
            if np.linalg.norm(normal)<.5:continue
            object_id,source_triangle,tag=sources[index]
            mode,_=surface_pose(np.zeros(3),normal,body,climbable=model.permissions.climbable(tag))
            face_ids.append(index);face_modes.append(mode);unit_normals.append(normal/np.linalg.norm(normal))
        face_ids=np.asarray(face_ids,np.int64);face_modes=np.asarray(face_modes,object)
        unit_normals=np.asarray(unit_normals).reshape(-1,3)
        for ids,patch in patch_batches(mesh.triangles[face_ids],spacing,scene.query_batch_size(4096)):
            point=patch.mean(axis=1);keep=np.all((point>=bounds[0])&(point<=bounds[1]),axis=1)
            ids=ids[keep];patch=patch[keep];point=point[keep]
            modes=face_modes[ids].copy();valid=np.isin(modes,['stand','climb'])
            roots=pose_roots(point,unit_normals[ids],body,modes=='stand')
            for tile in water:
                height=tile.heights_at(roots[:,[0,2]])
                submerged=valid&(modes!='stand')&np.isfinite(height)&(height-roots[:,1]>body.height*body.stop_swim_height_ratio)
                modes[submerged]='unknown_water_state';valid[submerged]=False
            clearance_samples+=int(valid.sum())
            wet=patch_water_overlap(patch,water)
            areas=np.linalg.norm(np.cross(patch[:,1]-patch[:,0],patch[:,2]-patch[:,0]),axis=1)/2
            for row,(owner,mode) in enumerate(zip(face_ids[ids],modes)):
                object_id,source_triangle,tag=sources[owner]
                yield (roots[row] if valid[row] else None),(mode,patch[row],object_id,source_triangle,tag.value,bool(wet[row]),float(areas[row]))
            if progress:progress(int(face_ids[ids[-1]]) if len(ids) else 0,len(mesh.faces))
        for tile in water:
            region=tile.region(bounds)
            for triangle in region.vertices[region.faces]:
                for patch in patches(triangle,spacing):
                    root=patch.mean(axis=0)-[0,body.height*body.swim_height_ratio,0]
                    yield root,('float',patch,'water',-1,None,False,0.)

    for (mode,patch,object_id,source_triangle,tag,wet,area),clear in checked(scene,candidates(),body):
        if mode=='float':
            if clear:
                groups['float'].append(patch.tolist());provenance['float'].append(['water',-1,None]);counts['float']+=1
            continue
        if not clear:mode='blocked'
        emitted=(standing_patches(patch,water,body.height*body.stop_swim_height_ratio) if wet else
                 ([('stand',patch)] if area*2>1e-12 else [])) if mode=='stand' else [(mode,patch)]
        for display_mode,display_patch in emitted:
            counts[display_mode]+=1
            if display_mode in groups:
                groups[display_mode].append(display_patch.tolist())
                provenance[display_mode].append([object_id,source_triangle,tag])
            else:
                record=rejected.setdefault(object_id,{}).setdefault(display_mode,
                    dict(patches=0,area=0.,sample=display_patch.mean(axis=0).tolist(),triangle=source_triangle))
                record['patches']+=1
                record['area']+=area
    result=dict(schema=1,body=asdict(body),spacing=spacing,
                clearance_samples=clearance_samples,rejected=rejected,
                counts=dict(counts),surfaces=groups,provenance=provenance)
    if execution is not None and execution.index is not None:result['compute']=execution.identity
    return result


def load_physics(paths):
    facts={}
    for path in paths:
        for prefab in json.loads(path.read_text(encoding='utf-8'))['prefabs']:
            for fact in prefab['physics']:
                facts[(fact['component'][0].lower(),str(fact['component'][1]))]=fact
    return facts


def artifact_directory(settings,region,key):
    return settings.state/'holding-surfaces'/region/key


def publish(settings,region,key,result,source,*,model):
    directory=artifact_directory(settings,region,key);directory.mkdir(parents=True,exist_ok=True)
    result=dict(result,source=source,identity=identity(source,model))
    write_record(directory,result)


def read(settings,region,key,source):
    result=read_record(artifact_directory(settings,region,key))
    if result is None:return None
    return result if (result.get('identity')==identity(source,HoldingModel.load(settings.project))
                      and current_compute(result)) else None
