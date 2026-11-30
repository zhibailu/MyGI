"""Offline ground layer over spatial world facts; no task endpoints or game state."""
from dataclasses import asdict
import hashlib
import json
import struct
from pathlib import Path
import tomllib
from uuid import uuid4

import numpy as np

from mygi.files import write_json, publish_directory
from mygi.world.prepared import PreparedWorld, digest
from mygi.world.water import load_water_exports
from mygi.world.provenance import source_path
from .ground import AgentShape, GroundNavigator, build_region


def block_cells(sector_cells, size):
    if size <= 0 or 1024 % size:
        raise ValueError('Block size must divide a source sector')
    count = int(1024/size)
    return sorted({(x*count+i,z*count+j) for x,z in sector_cells
                   for i in range(count) for j in range(count)})


def crossings(polygons, axis, value):
    """Intersect convex ground polygons with a vertical block boundary, preserving Y."""
    other = 2-axis
    result = []
    for polygon in polygons:
        points = np.asarray(polygon)
        hits = []
        for a,b in zip(points,np.roll(points,-1,axis=0)):
            if abs(a[axis]-value)<1e-5:
                hits.append([float(a[other]),float(a[1])])
            if (a[axis]-value)*(b[axis]-value)<0:
                t=(value-a[axis])/(b[axis]-a[axis])
                p=a+t*(b-a)
                hits.append([float(p[other]),float(p[1])])
        if len(hits)>=2:
            hits.sort()
            if hits[-1][0]-hits[0][0]>1e-5:
                result.append([hits[0],hits[-1]])
    return result


def build_ground(settings, geometry, progress, check):
    config = tomllib.loads((settings.project/'config/preprocessing.toml').read_text(encoding='utf-8'))
    root = settings.preparation_resources/config['sources']['facts']
    scope = config['mondstadt']
    size, overlap = scope['block_size'],scope['block_overlap']
    profiles = dict(ground=AgentShape(cellSize=.2,cellHeight=.05),
                    body=AgentShape(cellSize=.2,cellHeight=.05,radius=.15))
    if overlap < max(p.radius+p.maxClimb for p in profiles.values()):
        raise ValueError('Block overlap cannot provide body clearance')
    world = PreparedWorld(settings.preparation_resources,[dict(p,directory=str(source_path(p['directory'],settings))) for p in geometry['packages']])
    inventory = geometry['source_inventory']
    cells = block_cells(inventory['anchor_cells'],size)
    water, rejected = load_water_exports([source_path(p,settings) for p in geometry['water_exports']],
                                         [[-1e6,-10000,-1e6],[1e6,10000,1e6]])
    source_identity = dict(packages=[(p['name'],p['identity']) for p in geometry['packages']],
        height_index=digest(settings.preparation_resources/'world-heightfields/index.json'),
        height_data=digest(settings.preparation_resources/'world-heightfields/heightfields.npz'),
        terrain_collision_index=digest(settings.preparation_resources/'geometry/terrain-collision/index.json'),
        water=[(t.name,t.source) for t in water],rejected_water=rejected,
        builder=digest(Path(__file__)),native_builder=digest(settings.nav_probe),
        ground_builder=digest(settings.project/'src/mygi/navigation/ground.py'),
        world_reader=digest(settings.project/'src/mygi/world/prepared.py'))
    fingerprint = hashlib.sha256(json.dumps(source_identity,sort_keys=True).encode()).hexdigest()
    blocks=[]
    missing = {tuple(p) for p in inventory['missing_anchor_terrain']}
    missing_sectors = {tuple(p) for p in inventory['missing_anchor_sectors']}
    for x,z in cells:
        check()
        key=f'{x}_{z}'
        progress(stage='build-ground',completed=len(blocks),total=len(cells),block=key)
        core=[[x*size,-10000,z*size],[(x+1)*size,10000,(z+1)*size]]
        bounds=np.asarray(core,dtype=float)
        bounds[0,[0,2]]-=overlap;bounds[1,[0,2]]+=overlap
        row=dict(key=key,cell=[x,z],core=core,bounds=bounds.tolist(),layers={})
        unsupported_water=[r for r in rejected
            if np.all((np.asarray(r['bounds'])[1]>=bounds[0])&(np.asarray(r['bounds'])[0]<=bounds[1]))]
        sector_cell=(int(x*size//1024),int(z*size//1024))
        if sector_cell in missing_sectors:
            row.update(status='blocked',reason='missing_source_sector')
        elif sector_cell in missing:
            row.update(status='blocked',reason='missing_native_terrain')
        elif unsupported_water:
            row.update(status='blocked',reason='unsupported_water_source',sources=unsupported_water)
        else:
            region=world.region(bounds)
            row['bounds']=region.bounds.tolist()
            local_water=[t for t in water if t.origin[0]+128>=bounds[0,0] and t.origin[0]<=bounds[1,0]
                         and t.origin[1]+128>=bounds[0,2] and t.origin[1]<=bounds[1,2]]
            exclusions=[e for t in local_water for e in t.exclusions(bounds)]
            geometry_hash=hashlib.sha256(struct.pack('<iii',0x314e4947,len(region.vertices),len(region.faces)))
            geometry_hash.update(np.asarray(region.vertices,dtype='<f4').tobytes())
            geometry_hash.update(np.asarray(region.faces,dtype='<i4').tobytes())
            local_source=dict(geometry=geometry_hash.hexdigest(),bounds=region.bounds.tolist(),
                exclusions=[asdict(e) for e in exclusions],water=[(t.name,t.source) for t in local_water],
                builder=source_identity['builder'],native_builder=source_identity['native_builder'],
                ground_builder=source_identity['ground_builder'])
            for name,shape in profiles.items():
                check()
                identity=hashlib.sha256(json.dumps(dict(source=local_source,core=core,overlap=overlap,
                    profile=asdict(shape)),sort_keys=True).encode()).hexdigest()
                output=root/'ground'/f'{key}-{name}-{identity[:16]}'
                if not (output/'build.json').is_file():
                    temporary=output.with_name(output.name+'.building-'+uuid4().hex[:8])
                    report=build_region(region,temporary,shape,exclusions=exclusions,
                                        water_tiles=local_water,allow_snapshot=True,settings=settings)
                    publish_directory(temporary,output)
                report=json.loads((output/'build.json').read_text(encoding='utf-8'))
                if report['polygons'] and digest(output/'navmesh.bin')!=report['navmesh_sha256']:
                    raise ValueError('Prepared ground layer changed')
                row['layers'][name]=dict(directory=str(output),sha256=report['navmesh_sha256'],
                    polygons=report['polygons'],input_triangles=report['inputTriangles'],
                    profile=asdict(shape))
            row['status']='built_candidate'
        blocks.append(row)
        report=dict(schema=1,source_fingerprint=fingerprint,source_identity=source_identity,
            scope=scope,coverage_kind=inventory['coverage_kind'],completed=len(blocks),total=len(cells),
            blocks=blocks,navigation_coverage_complete=False,
            limitations=['Native terrain holes and conditional activation require independent verification.',
                         'Ground layer is separate from climb, drop and glide connections.'],
            missing_source_sectors=inventory['missing_anchor_sectors'])
        write_json(root/'ground.json',report)
    report['seams']=build_seams(settings,blocks,size,progress,check)
    report['ground_build_complete']=all(b['status']=='built_candidate' for b in blocks)
    write_json(root/'ground.json',report)
    return report


def build_seams(settings, blocks, size, progress, check):
    """Verify shared walking portals on both overlapping local navigation meshes."""
    by_cell={tuple(b['cell']):b for b in blocks if b['status']=='built_candidate' and b['layers']['ground']['polygons']}
    seams=[]
    total=sum((cell[0]+dx,cell[1]+dz) in by_cell for cell in by_cell for dx,dz in ((1,0),(0,1)))
    for cell,a in by_cell.items():
        for axis,delta in ((0,(1,0)),(2,(0,1))):
            neighbor=(cell[0]+delta[0],cell[1]+delta[1])
            if neighbor not in by_cell:continue
            check()
            b=by_cell[neighbor]
            value=(cell[axis//2]+1)*size
            dirs=[Path(v['layers']['ground']['directory']) for v in (a,b)]
            lines=[crossings(json.loads((d/'polygons.json').read_text(encoding='utf-8')),axis,value) for d in dirs]
            portals=[]
            with GroundNavigator(dirs[0],settings=settings) as nav_a, GroundNavigator(dirs[1],settings=settings) as nav_b:
                for first in lines[0]:
                    for second in lines[1]:
                        low=max(first[0][0],second[0][0],a['core'][0][2-axis])
                        high=min(first[1][0],second[1][0],a['core'][1][2-axis])
                        if high-low<.05:continue
                        mid=(low+high)/2
                        heights=[np.interp(mid,[p[0][0],p[1][0]],[p[0][1],p[1][1]]) for p in (first,second)]
                        if abs(heights[0]-heights[1])>.2:continue
                        center=np.zeros(3);center[axis]=value;center[2-axis]=mid;center[1]=sum(heights)/2
                        start,end=center.copy(),center.copy();start[axis]-=.25;end[axis]+=.25
                        routes=[nav.route(start,end,horizontal_tolerance=.1,vertical_tolerance=.3) for nav in (nav_a,nav_b)]
                        if all(r.status=='complete' and r.direct_walk for r in routes):
                            portals.append(dict(interval=[low,high],xyz=center.tolist()))
            seams.append(dict(blocks=[a['key'],b['key']],axis=axis,value=value,portals=portals,
                              status='connected' if portals else 'no_ground_portal'))
            progress(stage='verify-seams',completed=len(seams),total=total,block=a['key'])
    return seams
