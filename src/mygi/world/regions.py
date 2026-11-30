"""Read-only regional scene inputs shared by browsing, planning and execution.

No new geometry, navigation build, or game session is created by browsing.
The regional inventory and finite sample-scene registry remain separate.
"""
from collections import Counter
from dataclasses import replace
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import struct
import tomllib
import re
import numpy as np

from .landmarks import load_teleports
from .heightfield import HeightAtlas
from .geometry import TriangleScene
from .collision_policy import physical_collider
from .display import DisplayResources
from .provenance import source_path
from .windows import DisplayWindows
from .files import contained, verified


@lru_cache(maxsize=16)
def read_document(path, modified, size):
    return json.loads(path.read_text(encoding='utf-8'))


def document(path):
    stat=path.stat()
    return read_document(path,stat.st_mtime_ns,stat.st_size)


@lru_cache(maxsize=2)
def object_table(path, expected):
    return json.loads(verified(path,expected).read_text(encoding='utf-8'))['objects']


def intersects(a,b):
    return all(a[1][i]>=b[0][i] and a[0][i]<=b[1][i] for i in range(3))


class RegionalScenes(DisplayWindows):
    def __init__(self,settings):
        self.settings=settings

    @staticmethod
    def scene_key(scene_id):
        match=re.fullmatch(r'mondstadt-block-(-?\d+_-?\d+)',scene_id)
        return match[1] if match else None

    def scene_ref(self,key):
        block=self.block('mondstadt',key)
        directory,build=self.layer_directory('mondstadt',key)
        return dict(id=f'mondstadt-block-{key}',title=f'蒙德 · 分块 {key} · 局部寻路与实机',
            metadata_sha256=hashlib.sha256((directory/'build.json').read_bytes()).hexdigest(),
            geometry_sha256=build['geometry_sha256'],navmesh_sha256=build['navmesh_sha256'],
            bounds=block['bounds'],kind='prepared_world_window',sources=['regional_ground:'+key],
            execution_blockers=['区域局部模型与角色通行参数需实机核验；只覆盖当前分块'],
            profile=build['profile'],navigation_ready=True,
            summary=dict(objects=0,meshes=0,chunks=1,rendered_instances=0,
                         triangles=block['layers']['ground'].get('input_triangles',0)))

    def scene_refs(self):
        if not self.list():return []
        return [self.scene_ref(b['key']) for b in self.ground('mondstadt')['blocks']
                if b['status']=='built_candidate' and b['layers']['ground']['polygons']]

    def root(self,region):
        if region!='mondstadt':raise FileNotFoundError('Unknown prepared region')
        config=tomllib.loads((self.settings.project/'config/preprocessing.toml').read_text(encoding='utf-8'))
        # The configured facts directory may be a workspace-managed junction
        # on another disk. Client-selected assets are contained below it.
        return (self.settings.preparation_resources/config['sources']['facts']).resolve()

    def list(self):
        if not (self.settings.project/'config/preprocessing.toml').is_file():return []
        root=self.root('mondstadt')
        if not (root/'ground.json').is_file():return []
        return [dict(id='mondstadt',title='蒙德 · 区域预处理地图')]

    def ground(self,region):
        return document(self.root(region)/'ground.json')

    def traversal(self,region):
        path=self.root(region)/'traversal.json'
        if not path.is_file():return None
        row=document(path)
        if row.get('source_fingerprint')!=self.ground(region)['source_fingerprint']:return None
        return row

    def block(self,region,key):
        row=next((b for b in self.ground(region)['blocks'] if b['key']==key),None)
        if row is None:raise FileNotFoundError('Unknown prepared block')
        return row

    def index(self,region):
        ground=self.ground(region)
        geometry=document(self.root(region)/'geometry.json')
        blocks=[dict(key=b['key'],cell=b['cell'],core=b['core'],bounds=b['bounds'],
                     status=b['status'],reason=b.get('reason'),
                     polygons=b.get('layers',{}).get('ground',{}).get('polygons',0)) for b in ground['blocks']]
        keys={b['key'] for b in blocks}
        ids={a['id'] for a in geometry['source_inventory']['anchors']}
        size=ground['scope']['block_size']
        portals=[]
        for p in load_teleports(self.settings.data/'teleports.json'):
            if p.id not in ids:continue
            key=f'{int(p.arrival_x//size)}_{int(p.arrival_z//size)}'
            portals.append(dict(id=p.id,name=p.name,areas=p.areas,xyz=[p.arrival_x,p.arrival_y,p.arrival_z],
                                block=key if key in keys else None))
        seams=[dict(blocks=s['blocks'],status=s['status'],portals=len(s['portals'])) for s in ground['seams']]
        traversal=self.traversal(region)
        state='not_built' if traversal is None else ('built_candidate' if traversal['completed'] else 'partial')
        return dict(id=region,title='蒙德 · 区域预处理地图',scope=ground['scope'],
                    fingerprint=ground['source_fingerprint'],blocks=blocks,portals=portals,seams=seams,
                    counts=dict(Counter(b['status'] for b in blocks)),packages=len(geometry['packages']),
                    limitations=ground['limitations'],coverage_complete=ground['navigation_coverage_complete'],
                    capabilities=dict(ground='partial',climb=state,drop=state,glide=state),
                    traversal=traversal,routing_ready=traversal is not None)

    def layer_directory(self,region,key):
        block=self.block(region,key)
        layer=block['layers'].get('ground')
        if layer is None:raise ValueError('Selected block has no ground artifact: '+block.get('reason',block['status']))
        directory=contained(self.root(region),source_path(layer['directory'],self.settings))
        build=document(directory/'build.json')
        if build['navmesh_sha256']!=layer['sha256']:raise ValueError('Ground layer identity mismatch')
        return directory,build

    def polygons(self,region,key):
        directory,build=self.layer_directory(region,key)
        # Regional builds predate the sample package's polygons_sha256 field;
        # validate their sealed native layer rather than requiring a new bake.
        if build['navmesh_sha256'] is not None:
            verified(directory/'navmesh.bin',build['navmesh_sha256'])
        elif (build.get('polygons') != 0 or
              json.loads((directory/'polygons.json').read_text(encoding='utf-8')) != []):
            raise ValueError('Ground layer without a native mesh must have an empty polygon result')
        return directory/'polygons.json'

    def navigation_polygons(self,region,key):
        return json.loads(self.polygons(region,key).read_text(encoding='utf-8'))

    def navigation_surface(self,region,selection):
        return [poly for key in selection.split('~')
                for poly in self.navigation_polygons(region,key)]

    def holding_surfaces(self,region,selection):
        from .holding_surfaces import read, MODES
        source=self.display_fingerprint(region)
        surfaces={mode:[] for mode in MODES};missing=[];counts=Counter()
        for key in selection.split('~'):
            self.block(region,key)
            result=read(replace(self.settings,state=self.settings.preparation_state),region,key,source)
            if result is None:missing.append(key);continue
            for mode in MODES:surfaces[mode].extend(result['surfaces'][mode])
            counts.update(result['counts'])
        return dict(surfaces=surfaces,missing=missing,counts=dict(counts),
                    approximation='2m_patch_center_contact_body_clearance')

    @lru_cache(maxsize=4)
    def window(self,region,key,fingerprint):
        root=self.root(region);block=self.block(region,key)
        directory,build=self.layer_directory(region,key)
        bounds=block['bounds'];meshes={};objects=[];assets={};issues=[]
        packages=document(root/'geometry.json')['packages']
        for i,package in enumerate(packages):
            source=contained(root,source_path(package['directory'],self.settings));doc=document(source/'scene.json')
            if doc['geometry_sha256']!=package['geometry_sha256']:raise ValueError('Original package identity mismatch')
            if not intersects(doc['bounds'],bounds):continue
            table=doc['object_table']
            for obj in object_table(contained(source,source/table['file']),table['sha256']):
                if not intersects(obj['bounds'],bounds):continue
                mesh_id=f'p{i}-{obj["mesh"]}'
                entry=doc['meshes'][obj['mesh']]
                meshes[mesh_id]=entry
                assets[mesh_id]=(contained(source,source/entry['file']),entry['sha256'])
                objects.append(dict(obj,id=f'p{i}-{obj["id"]}',mesh=mesh_id))
            issues.extend(dict(issue,in_window=bool(issue.get('position') and all(
                bounds[0][a]<=issue['position'][a]<=bounds[1][a] for a in (0,2)))) for issue in doc['issues'])
        # Old ground input is a baked mixture of colliders and terrain. Display
        # current source components instead, so disabled geometry cannot re-enter
        # through that opaque mixture. Terrain remains an independent source.
        for name,terrain in [('native-heightfield',HeightAtlas.load(self.settings.preparation_resources/'world-heightfields').region(bounds)),
                             ('terrain-collision',TriangleScene(self.settings.preparation_resources/'geometry/terrain-collision').region(bounds))]:
            if not len(terrain.faces):continue
            raw=(struct.pack('<iii',0x314e4947,len(terrain.vertices),len(terrain.faces))
                 +np.asarray(terrain.vertices,'<f4').tobytes()+np.asarray(terrain.faces,'<u4').tobytes())
            identity=hashlib.sha256(raw).hexdigest()
            path=self.settings.preparation_state/'world-display'/f'{identity}.meshbin'
            path.parent.mkdir(parents=True,exist_ok=True)
            if not path.exists():path.write_bytes(raw)
            meshes[name]=dict(triangles=len(terrain.faces),vertices=len(terrain.vertices),sha256=identity,
                              source=dict(kind=name,sources=terrain.sources))
            assets[name]=(path,identity)
            objects.append(dict(id=name,instance_id=name,name=name,layer='terrain',mesh=name,
                matrix=np.eye(4).tolist(),bounds=bounds,activation='base_world_terrain',
                placement_uncertainty=[],source=meshes[name]['source']))
        for obj in objects:
            obj['physical']=physical_collider(obj)
        summary=dict(objects=len(objects),meshes=len(meshes),chunks=1,
            rendered_instances=sum(o['layer']=='render' for o in objects),
            triangles=sum(meshes[o['mesh']]['triangles'] for o in objects))
        focus=[(bounds[0][a]+bounds[1][a])/2 for a in range(3)]
        doc=dict(schema=1,id=key,title=f'蒙德 · 分块 {key}',bounds=bounds,focus=focus,meshes=meshes,
                 chunks=dict(window=dict(bounds=bounds,objects=len(objects))),issues=issues,summary=summary)
        ref=dict(id=key,title=doc['title'],bounds=bounds,kind='prepared_world_window',
                 metadata_sha256=fingerprint,geometry_sha256=build['geometry_sha256'],navmesh_sha256=build['navmesh_sha256'],
                 sources=[],execution_blockers=['区域动作覆盖与实机运动参数须核验'],navigation_ready=True,
                 summary=summary,profile=build['profile'])
        return doc,objects,assets,ref

    def prepared_window(self,region,key):
        return self.window(region,key,self.display_fingerprint(region))

    def display_fingerprint(self,region):
        return hashlib.sha256((self.root(region)/'geometry.json').read_bytes()).hexdigest()

    def display_support(self,region,selection):
        doc,objects,_,_=self.display_window(region,selection)
        return DisplayResources(self.settings.preparation_resources).for_scene(doc,objects)

    def display_texture(self,digest):
        return DisplayResources(self.settings.preparation_resources).texture(digest)

    def detail(self,region,key):
        block=self.block(region,key)
        result=dict(block=block,seams=[s for s in self.ground(region)['seams'] if key in s['blocks']],ref=None)
        if block['layers'].get('ground'):result['ref']=self.prepared_window(region,key)[3]
        # Browser data does not expose machine-specific directories as selectors.
        result['block']={k:v for k,v in block.items() if k!='layers'}
        return result

    def mesh(self,region,key,mesh_id):
        entry=self.prepared_window(region,key)[2].get(mesh_id)
        if entry is None:raise FileNotFoundError('Unknown window mesh')
        return verified(*entry)
