"""Recover world-space client geometry with explicit references and transforms.

TerrainMesh placement has independent anchor checks. Generic prop placement and
runtime activation are not inferred. Render proxies remain separate from collision.
"""
from dataclasses import dataclass
from functools import cached_property
import json
import math
from pathlib import Path
import re
import struct

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh
from .surface_tags import ColliderTagTable, SurfaceTag


@dataclass(frozen=True)
class GeometryPiece:
    name: str
    tile: tuple[int,int]
    mesh_cab: str
    mesh_id: int
    component_cab: str
    component_id: int
    reference_offset: int
    vertices: np.ndarray
    faces: np.ndarray
    kind: str = 'collision'
    scene_group: str = ''


@dataclass(frozen=True)
class SurfaceHit:
    position: tuple[float, float, float]
    normal: tuple[float, float, float]  # Original triangle winding, not a floor label.
    distance: float
    kind: str
    geometry_file: str
    face: int
    geometry_name: str = ''
    scene_group: str = ''
    activation: str = 'not_decoded'
    surface_tag: SurfaceTag = SurfaceTag(None, 'unknown')


@dataclass(frozen=True)
class SurfaceContacts:
    """First ordered contact per segment; a missing contact has NaN columns."""
    positions: np.ndarray
    normals: np.ndarray

    @classmethod
    def from_rows(cls, rows):
        positions=np.full((len(rows),3),np.nan);normals=np.full_like(positions,np.nan)
        for i,hits in enumerate(rows):
            if hits:positions[i]=hits[0].position;normals[i]=hits[0].normal
        return cls(positions,normals)


@dataclass(frozen=True)
class GeometryRegion:
    vertices: np.ndarray
    faces: np.ndarray
    bounds: np.ndarray
    kind: str
    sources: tuple[str, ...]
    activation: str


@dataclass(frozen=True)
class SurfaceExclusion:
    bounds: tuple[tuple[float,float,float],tuple[float,float,float]]
    kind: str
    source: str


def combine_regions(*regions: GeometryRegion, allow_snapshot=False) -> GeometryRegion:
    """Rasterize co-located static layers together, retaining their provenance."""
    if not regions:
        raise ValueError('At least one geometry region is required')
    bounds = regions[0].bounds
    vertices, faces, sources, offset = [], [], [], 0
    for region in regions:
        if not np.array_equal(region.bounds, bounds):
            raise ValueError('Combined geometry must use identical build bounds')
        accepted=('constant_group', 'base_world_terrain', 'test_fixture')
        if region.activation not in accepted and not (
                allow_snapshot and region.activation=='explicit_candidate_snapshot'):
            raise ValueError('Unresolved scene activation cannot enter static navigation')
        if not len(region.faces):
            continue
        vertices.append(region.vertices)
        faces.append(region.faces+offset)
        offset += len(region.vertices)
        sources.extend(region.kind+':'+source for source in region.sources)
    return GeometryRegion(np.concatenate(vertices) if vertices else np.empty((0,3)),
        np.concatenate(faces) if faces else np.empty((0,3),dtype=int),bounds.copy(),
        'combined_static',tuple(sources),('explicit_candidate_snapshot' if any(
            r.activation=='explicit_candidate_snapshot' for r in regions) else 'assembled_static_world'))


class ClientGeometryAssets:
    def __init__(self,directories: list[Path],world_areas=frozenset(),variants_only=False):
        self.world_areas = sorted(world_areas,key=len,reverse=True)
        self.cabs = {}
        self.directories = {}
        for directory in directories:
            index = json.loads((directory/'index.json').read_text(encoding='utf-8-sig'))
            for cab in index['files']:
                key = cab['fileName'].lower()
                if key in self.cabs and self.cabs[key]['objects'] != cab['objects']:
                    raise ValueError(f'Conflicting CAB {key}')
                self.cabs[key] = cab
                self.directories[key] = directory
        self.meshes = {(key,o['id']):o for key,cab in self.cabs.items()
                       for o in cab['objects'] if o['type']=='Mesh'}
        # Layer proxies use a generic GO name; Constant/quest membership belongs
        # to the actually referenced mesh, not the GO suffix alone.
        self.layer_groups = {}
        for key,cab in self.cabs.items():
            objects = {o['id']:o for o in cab['objects']}
            for component in cab['objects']:
                if component['type']!='MeshFilter':
                    continue
                data=json.loads((self.directories[key]/cab['fileName']/
                    f"{component['id']}.filter.json").read_text(encoding='utf-8'))
                go=objects.get(data['gameObject']['m_PathID'])
                if (data['gameObject']['m_FileID']!=0 or not go or not re.fullmatch(
                        r'Layer_BigWorld_-?\d+_-?\d+_.+_HLOD',go['name'])):
                    continue
                fid=data['mesh']['m_FileID']
                if not 0<=fid<=len(cab['externals']):
                    raise ValueError('Invalid layer mesh reference')
                target=cab['externals'][fid-1].rsplit('/',1)[-1].lower() if fid else key
                mesh=self.meshes.get((target,data['mesh']['m_PathID']))
                if mesh and mesh['name']=='Stages_'+go['name'].removesuffix('_HLOD')+'_Constant_HLOD_Lod0':
                    self.layer_groups[(key,go['name'])]='Constant'
        self._transforms = {}
        self.prefabs = {'collision':{},'render_proxy':{}}
        for key,cab in self.cabs.items():
            names = {o['name'] for o in cab['objects'] if o['type']=='GameObject'}
            for name in names:
                layer=re.fullmatch(r'Layer_BigWorld_(-?\d+)_(-?\d+)_.+_HLOD',name)
                if layer and (key,name) in self.layer_groups and not variants_only:
                    self.prefabs['render_proxy'].setdefault(tuple(map(int,layer.groups())),[]).append((key,name))
                for kind,pattern in (
                    ('collision',r'BigWorld_(-?\d+)_(-?\d+)_TerrainMesh_.*_Col'),
                    ('render_proxy',r'BigWorld_(-?\d+)_(-?\d+)_.+_HLOD_Lod0')):
                    match = re.fullmatch(pattern,name)
                    if match:
                        if kind=='render_proxy' and ((self.render_group(name)!='Constant')!=variants_only):
                            continue
                        tile = tuple(map(int,match.groups()))
                        self.prefabs[kind].setdefault(tile,[]).append((key,name))
            area_names = {name for name in names if self.render_group(name) is not None
                          and not name.startswith(('BigWorld_','Layer_BigWorld_'))
                          and ((self.render_group(name)!='Constant')==variants_only)}
            if area_names:
                objects = {o['id']:o for o in cab['objects']}
                for component in cab['objects']:
                    if component['type']!='MeshFilter':
                        continue
                    path = self.directories[key]/cab['fileName']/f"{component['id']}.filter.json"
                    data = json.loads(path.read_text(encoding='utf-8'))
                    go = objects.get(data['gameObject']['m_PathID'])
                    if go and go['name'] in area_names and data['gameObject']['m_FileID']==0:
                        transform = self.transform_for_go(key,go['id'])
                        pivot = self.world_matrix(key,transform['id'])[:3,3]
                        tile = (math.floor(pivot[0]/1024),math.floor(pivot[2]/1024))
                        self.prefabs['render_proxy'].setdefault(tile,[]).append((key,go['name']))

    def render_group(self,name: str) -> str | None:
        suffix = '_HLOD_Lod0'
        if not name.endswith(suffix):
            return None
        body = name.removesuffix(suffix)
        match = re.fullmatch(r'BigWorld_-?\d+_-?\d+_(.+)',body)
        if match:
            return match[1]
        for area in self.world_areas:
            if body==area:
                return ''
            if body.startswith(area+'_'):
                return body[len(area)+1:]
        return None

    def transforms(self,key):
        if key not in self._transforms:
            folder = self.directories[key]/self.cabs[key]['fileName']
            entries = [json.loads(p.read_text(encoding='utf-8')) for p in folder.glob('*.transform.json')]
            self._transforms[key] = {t['id']:t for t in entries}
        return self._transforms[key]

    def transform_for_go(self,key,go_id):
        entries = [t for t in self.transforms(key).values() if
            t['gameObject']['m_FileID']==0 and t['gameObject']['m_PathID']==go_id]
        if len(entries)!=1:
            raise ValueError('Ambiguous GameObject transform')
        return entries[0]

    def world_matrix(self,key,transform_id,active=frozenset()):
        ref = (key,transform_id)
        if ref in active:
            raise ValueError('Transform cycle')
        t = self.transforms(key)[transform_id]
        xyz = lambda field: np.array([t[field][axis] for axis in ('X','Y','Z')])
        position,scale = xyz('m_LocalPosition'),xyz('m_LocalScale')
        q = np.array([t['m_LocalRotation'][axis] for axis in ('X','Y','Z','W')])
        if not all(np.isfinite(a).all() for a in (position,scale,q)) or np.linalg.norm(q)<1e-8:
            raise ValueError('Invalid transform')
        matrix = np.eye(4)
        matrix[:3,:3] = Rotation.from_quat(q).as_matrix()@np.diag(scale)
        matrix[:3,3] = position
        parent = t['parent']
        if parent['m_PathID']:
            fid = parent['m_FileID']
            if not 0<=fid<=len(self.cabs[key]['externals']):
                raise ValueError('Invalid parent reference')
            target = self.cabs[key]['externals'][fid-1].rsplit('/',1)[-1].lower() if fid else key
            matrix = self.world_matrix(target,parent['m_PathID'],active|{ref})@matrix
        return matrix

    def piece(self,key: str,name: str,tile: tuple[int,int],kind='collision',*,placement='world_tile') -> GeometryPiece:
        if placement not in ('world_tile','prefab_local'):
            raise ValueError('Unknown geometry placement')
        if kind not in self.prefabs:
            raise ValueError(f'Unsupported geometry kind: {kind}')
        cab = self.cabs[key]
        directory = self.directories[key]
        meshes = self.meshes
        objects = {o['id']:o for o in cab['objects']}
        matches = []
        component_type = 'MeshCollider' if kind=='collision' else 'MeshFilter'
        for component in cab['objects']:
            if component['type']!=component_type:
                continue
            if kind=='collision':
                raw = (directory/cab['fileName']/f"{component['id']}.raw").read_bytes()
                file_id,go_id = struct.unpack_from('<iq',raw)
            else:
                filter_data = json.loads((directory/cab['fileName']/f"{component['id']}.filter.json").read_text(encoding='utf-8'))
                file_id,go_id = (filter_data['gameObject'][k] for k in ('m_FileID','m_PathID'))
            go = objects.get(go_id)
            if file_id!=0 or go is None or go['type']!='GameObject':
                raise ValueError(f'Unresolved {component_type} GameObject')
            if go['name']!=name:
                continue
            refs = []
            offsets = range(12,len(raw)-11,4) if kind=='collision' else [12]
            for offset in offsets:
                file_id,path_id = (struct.unpack_from('<iq',raw,offset) if kind=='collision'
                    else (filter_data['mesh'][k] for k in ('m_FileID','m_PathID')))
                if not 0 <= file_id <= len(cab['externals']):
                    continue
                target = (cab['externals'][file_id-1].rsplit('/',1)[-1]
                          if file_id else cab['fileName']).lower()
                if (target,path_id) in meshes:
                    refs.append((target,path_id,offset))
            if len(refs)!=1:
                raise ValueError(f'{name}: expected one actual mesh PPtr, got {refs}')
            mesh_cab,mesh_id,offset = refs[0]
            if kind=='collision' and placement=='world_tile' and meshes[(mesh_cab,mesh_id)]['name']!=name:
                raise ValueError(f'{name}: mesh name does not match reference')
            transform = self.transform_for_go(key,go_id)
            matrix = self.world_matrix(key,transform['id'])
            blob = (self.directories[mesh_cab]/self.cabs[mesh_cab]['fileName']/f'{mesh_id}.meshbin').read_bytes()
            count,floats,indices = struct.unpack_from('<iii',blob)
            if count<=0 or floats not in (count*3,count*4) or indices%3 or len(blob)!=12+4*(floats+indices):
                raise ValueError(f'{name}: malformed mesh')
            v = np.frombuffer(blob,'<f4',floats,12).reshape(count,-1)[:,:3].astype(float)
            faces = np.frombuffer(blob,'<u4',indices,12+floats*4).reshape(-1,3).copy()
            if np.max(faces)>=count:
                raise ValueError(f'{name}: mesh index out of bounds')
            v = v@matrix[:3,:3].T+matrix[:3,3]
            if kind=='collision' and placement=='world_tile':
                v += [tile[0]*1024,0,tile[1]*1024]
            matches.append(GeometryPiece(name,tile,mesh_cab,mesh_id,cab['fileName'],
                component['id'],offset,v,faces,kind,
                self.layer_groups.get((key,name),self.render_group(name) or '')))
        if len(matches)!=1:
            raise ValueError(f'{name}: expected one {component_type}, got {len(matches)}')
        return matches[0]


class TriangleScene:
    """Lazy world-space triangle queries; all levels retained, no floor guessing."""
    def query_batch_size(self, default):
        """Temporary submission budget; never a bound on query coverage."""
        return default

    def __init__(self,directory: Path):
        self.directory = directory
        self.index = json.loads((directory/'index.json').read_text(encoding='utf-8'))
        self.kind = self.index['kind']
        self.loaded = {}

    @classmethod
    def from_navigation(cls, directory: Path):
        """Query exactly the source triangles used by this navigation build.

        This includes native terrain as well as placed colliders. No second
        scene assembled from a different subset can silently own wall checks.
        """
        import hashlib
        metadata=json.loads((directory/'build.json').read_text(encoding='utf-8'))
        payload=(directory/'input.meshbin').read_bytes()
        if hashlib.sha256(payload).hexdigest()!=metadata['geometry_sha256']:
            raise ValueError('Navigation source geometry hash mismatch')
        magic,nv,nf=struct.unpack_from('<iii',payload)
        if magic!=0x314e4947 or nv<=0 or nf<=0 or len(payload)!=12+12*(nv+nf):
            raise ValueError('Malformed navigation source triangles')
        vertices=np.frombuffer(payload,'<f4',nv*3,12).reshape(-1,3)
        faces=np.frombuffer(payload,'<i4',nf*3,12+nv*12).reshape(-1,3)
        mesh=trimesh.Trimesh(vertices,faces,process=False)
        scene=cls.__new__(cls)
        scene.directory=directory
        scene.kind=metadata['kind']
        scene.index=dict(kind=scene.kind,activation=metadata['activation'],tiles=[dict(
            file='input.meshbin',bounds=mesh.bounds.tolist(),pieces=[dict(
                name='navigation source: native terrain and placed geometry',triangles=nf)])])
        scene.loaded={'input.meshbin':mesh}
        return scene

    def _tile(self,tile) -> trimesh.Trimesh:
        key = tile['file']
        if key not in self.loaded:
            with np.load(self.directory/key,allow_pickle=False) as arrays:
                mesh = trimesh.Trimesh(arrays['vertices'],arrays['faces'],process=False)
            if sum(piece['triangles'] for piece in tile['pieces'])!=len(mesh.faces):
                raise ValueError(f'Geometry provenance does not match triangle count: {key}')
            self.loaded[key] = mesh
        return self.loaded[key]

    @cached_property
    def _source_tables(self):
        # The scene owns an immutable source index, just as it owns its meshes.
        # Build only queried tiles, retaining lazy validation of source tags.
        return {}

    def _source_table(self, tile):
        key=tile['file']
        if key not in self._source_tables:
            ends=np.cumsum([piece['triangles'] for piece in tile['pieces']])
            tables=tuple(ColliderTagTable(**piece.get('surface_tags',dict(object_tag=None)))
                         for piece in tile['pieces'])
            self._source_tables[key]=(ends,tables)
        return self._source_tables[key]

    def columns(self,xz) -> list[list[float]]:
        return [sorted({hit.position[1] for hit in column}) for column in self.surface_columns(xz)]

    def region(self, bounds) -> GeometryRegion:
        """Actual triangles overlapping an XYZ box, retaining source identity.

        Triangles are selected by bounds, not clipped or filled. Consumers must
        use the returned query bounds to restrict their build volume.
        """
        bounds = np.asarray(bounds,dtype=float)
        if bounds.shape!=(2,3) or not np.isfinite(bounds).all() or np.any(bounds[1]<=bounds[0]):
            raise ValueError('Expected finite, increasing XYZ region bounds')
        vertices,faces,sources = [],[],set()
        count = 0
        for tile in self.index['tiles']:
            low,high = np.asarray(tile['bounds'])
            if not np.all((bounds[1]>=low)&(bounds[0]<=high)):
                continue
            mesh = self._tile(tile)
            triangles = mesh.triangles
            selected = np.flatnonzero(np.all((triangles.max(axis=1)>=bounds[0])&
                                             (triangles.min(axis=1)<=bounds[1]),axis=1))
            if not len(selected):
                continue
            used,inverse = np.unique(mesh.faces[selected],return_inverse=True)
            vertices.append(mesh.vertices[used])
            faces.append(inverse.reshape(-1,3)+count)
            count += len(used)
            face_ends = np.cumsum([p['triangles'] for p in tile['pieces']])
            sources.update(tile['pieces'][i]['name'] for i in
                           np.unique(np.searchsorted(face_ends,selected,side='right')))
        return GeometryRegion(np.concatenate(vertices) if vertices else np.empty((0,3)),
            np.concatenate(faces) if faces else np.empty((0,3),dtype=int),bounds.copy(),
            self.kind,tuple(sorted(sources)),self.index.get('activation','not_decoded'))

    def surface_columns(self,xz) -> list[list[SurfaceHit]]:
        """Vertical candidates with original source/group; never chooses a floor."""
        points = np.asarray(xz,dtype=float).reshape(-1,2)
        if not np.isfinite(points).all():
            raise ValueError('Nonfinite coordinates')
        if not self.index['tiles']:
            return [[] for _ in points]
        top = max(tile['bounds'][1][1] for tile in self.index['tiles'])+1.
        bottom = min(tile['bounds'][0][1] for tile in self.index['tiles'])-1.
        starts = np.column_stack([points[:,0],np.full(len(points),top),points[:,1]])
        ends = np.column_stack([points[:,0],np.full(len(points),bottom),points[:,1]])
        return self.segments(starts,ends)

    def capsules_clear(self, starts, ends, radius, *, tolerance=.005):
        return bool(self.capsules_clear_mask(starts,ends,radius,tolerance=tolerance).all())

    @cached_property
    def _solids(self):
        """Closed source colliders, separate so overlapping solids form a union.

        Open terrain/walls remain surface geometry. Exact vertex welding only
        restores seam topology; no hole filling or geometric tolerance is used.
        """
        solids=[]
        for tile in self.index['tiles']:
            whole=self._tile(tile)
            offset=0
            for piece in tile['pieces']:
                faces=whole.faces[offset:offset+piece['triangles']]
                offset+=piece['triangles']
                if not len(faces):continue
                vertices,inverse=np.unique(whole.vertices[faces].reshape(-1,3),axis=0,return_inverse=True)
                mesh=trimesh.Trimesh(vertices,inverse.reshape(-1,3),process=False)
                if mesh.is_watertight and mesh.is_winding_consistent:
                    solids.append(mesh)
        bounds=np.asarray([mesh.bounds for mesh in solids]).reshape(-1,2,3)
        tree=trimesh.util.bounds_tree(bounds) if len(solids) else None
        return solids,tree

    def solid_mask(self, points):
        """Known closed-collider interiors; open surfaces do not invent volumes."""
        points=np.asarray(points,dtype=float).reshape(-1,3)
        if not np.isfinite(points).all():raise ValueError('Expected finite XYZ points')
        inside=np.zeros(len(points),dtype=bool)
        solids,tree=self._solids
        if tree is None or not len(points):return inside
        ids,counts=tree.intersection_v(points,points)
        if not len(ids):return inside
        owners=np.repeat(np.arange(len(points)),counts.astype(np.intp))
        for index in np.unique(ids):
            candidates=np.unique(owners[ids==index])
            candidates=candidates[~inside[candidates]]
            if len(candidates):inside[candidates]=self._inside_solid(solids[int(index)],points[candidates])
        return inside

    @staticmethod
    def _ray_bounds(origins,directions,bounds,buffer_dist=1e-5):
        """Trimesh ray bounds in native arrays, including per-ray source boxes."""
        origins=np.asarray(origins,np.float64);directions=np.asarray(directions,np.float64)
        boxes=np.broadcast_to(np.asarray(bounds).reshape(-1,2,3),(len(origins),2,3))
        rows=np.arange(len(origins));axis=np.abs(directions).argmax(axis=1)
        selected=boxes[rows,:,axis];start=origins[rows,axis,None];vector=directions[rows,axis,None]
        nonzero=vector[:,0]!=0.;t=np.zeros_like(selected)
        t[nonzero]=(selected[nonzero]-start[nonzero])/vector[nonzero]
        t[t<buffer_dist]=buffer_dist
        on_a=directions*t[:,0,None]+origins;on_b=directions*t[:,1,None]+origins
        return np.hstack((np.minimum(on_a,on_b),np.maximum(on_a,on_b)))+np.array([-1,-1,-1,1,1,1])*buffer_dist

    @staticmethod
    def _solid_ray_owners(mesh,origins,directions):
        """Batch Trimesh's exact broad/narrow phases, retaining unique hits.

        The ray bounds, plane, barycentric, forward and deduplication rules
        match its ray_triangle intersector. Only R-tree dispatch is batched.
        """
        tree=mesh.triangles_tree;triangles=mesh.triangles;normals=mesh.face_normals
        results=[]
        for offset in range(0,len(origins),256):
            starts=origins[offset:offset+256];vectors=directions[offset:offset+256]
            bounds=TriangleScene._ray_bounds(starts,vectors,tree.bounds)
            ids,counts=tree.intersection_v(bounds[:,:3],bounds[:,3:])
            if not len(ids):continue
            owners=np.repeat(np.arange(len(starts)),counts.astype(np.intp))
            results.append(TriangleScene._solid_ray_hits(mesh,starts,vectors,ids,owners)+offset)
        return np.concatenate(results) if results else np.empty(0,dtype=int)

    @staticmethod
    def _solid_ray_hits(mesh,origins,directions,ids,owners):
        """Shared exact plane, barycentric, forward and duplicate-hit rules."""
        candidate=mesh.triangles[ids]
        location,valid=trimesh.intersections.planes_lines(candidate[:,0],mesh.face_normals[ids],origins[owners],directions[owners])
        if not valid.any():return np.empty(0,dtype=int)
        barycentric=trimesh.triangles.points_to_barycentric(candidate[valid],location)
        hit=((barycentric>-trimesh.constants.tol.zero).all(axis=1)&
             (barycentric<1+trimesh.constants.tol.zero).all(axis=1))
        owners=owners[valid][hit];location=location[hit]
        forward=trimesh.util.diagonal_dot(location-origins[owners],directions[owners])>-1e-6
        owners=owners[forward];location=location[forward]
        if not len(owners):return np.empty(0,dtype=int)
        unique=trimesh.grouping.unique_rows(np.column_stack((location,owners)))[0]
        return owners[unique]

    @staticmethod
    def _inside_solid(mesh, points, ray_owners=None):
        # Opposite deterministic rays certify ordinary parity cases. Trimesh's
        # convenience contains() randomly retries disagreements; use the closed
        # oriented surface's solid angle for those numerical edge cases instead.
        direction=np.array([1.,np.sqrt(2.),np.sqrt(3.)])
        directions=np.tile(direction,(len(points),1))
        ray_owners=ray_owners or TriangleScene._solid_ray_owners
        owners=ray_owners(mesh,np.vstack((points,points)),np.vstack((directions,-directions)))
        counts=np.bincount(owners,minlength=2*len(points)).reshape(2,-1)
        parity=(counts%2)==1
        result=parity[0].copy()
        for index in np.flatnonzero(parity[0]!=parity[1]):
            a,b,c=np.moveaxis(mesh.triangles-points[index],1,0)
            an,bn,cn=(np.linalg.norm(v,axis=1) for v in (a,b,c))
            numerator=np.einsum('ij,ij->i',a,np.cross(b,c))
            denominator=(an*bn*cn+np.einsum('ij,ij->i',a,b)*cn
                         +np.einsum('ij,ij->i',b,c)*an+np.einsum('ij,ij->i',c,a)*bn)
            angle=2*np.arctan2(numerator,denominator).sum()
            result[index]=abs(angle)>2*np.pi
        return result

    def capsules_clear_mask(self, starts, ends, radius, *, tolerance=.005):
        """Check finite capsule axes against imported triangle surfaces.

        Surface overlap and closed source-collider containment are both tested.
        Open geometry retains surface semantics; scene completeness is separate.
        """
        starts=np.asarray(starts,dtype=float).reshape(-1,3)
        ends=np.asarray(ends,dtype=float).reshape(-1,3)
        if (starts.shape!=ends.shape or not np.isfinite(starts).all() or
                not np.isfinite(ends).all() or not math.isfinite(radius) or radius<=0):
            raise ValueError('Expected finite capsule axes and positive radius')
        if not math.isfinite(tolerance) or not 0 <= tolerance < radius:
            raise ValueError('Expected numerical tolerance below capsule radius')
        clear=np.asarray([not row for row in self.segments(starts,ends)],dtype=bool)
        clear &= ~self.solid_mask((starts+ends)/2)
        for tile in self.index['tiles']:
            low,high=np.asarray(tile['bounds'])
            lower=np.minimum(starts,ends)-radius
            upper=np.maximum(starts,ends)+radius
            selected=np.flatnonzero(clear & np.all((upper>=low)&(lower<=high),axis=1))
            if not len(selected):continue
            mesh=self._tile(tile)
            tree=mesh.triangles_tree
            # Batch the same axis/triangle pairs, without changing the broad
            # phase bounds or distance tests. Limit working arrays, not checks.
            for offset in range(0,len(selected),256):
                batch=selected[offset:offset+256]
                ids,counts=tree.intersection_v(lower[batch],upper[batch])
                if not len(ids):continue
                owners=np.repeat(batch,counts.astype(np.intp))
                start=starts[owners];end=ends[owners]
                tri=mesh.triangles[ids]
                for point in (start,end):
                    nearest=trimesh.triangles.closest_point(tri,point)
                    np.logical_and.at(clear,owners,~(np.linalg.norm(nearest-point,axis=1)<radius-tolerance))
                # Interior/interior closest points of two finite segments;
                # constrained boundary cases are their endpoint projections.
                a=tri.reshape(-1,3);b=np.roll(tri,-1,axis=1).reshape(-1,3)
                start=np.repeat(start,3,axis=0);end=np.repeat(end,3,axis=0)
                u=end-start;v=b-a;w=start-a
                aa=np.einsum('ij,ij->i',u,u);bb=np.einsum('ij,ij->i',v,u);cc=np.einsum('ij,ij->i',v,v)
                dd=np.einsum('ij,ij->i',w,u);ee=np.einsum('ij,ij->i',v,w)
                denom=aa*cc-bb*bb
                s=np.divide(bb*ee-cc*dd,denom,out=np.zeros_like(denom),where=denom>1e-12)
                t=np.divide(aa*ee-bb*dd,denom,out=np.zeros_like(denom),where=denom>1e-12)
                interior=(denom>1e-12)&(s>=0)&(s<=1)&(t>=0)&(t<=1)
                distance=np.linalg.norm(w+s[:,None]*u-t[:,None]*v,axis=1)
                edge_owners=np.repeat(owners,3)
                np.logical_and.at(clear,edge_owners,~(interior&(distance<radius-tolerance)))
                for point in (a,b):
                    along=np.clip(np.einsum('ij,ij->i',point-start,u)/aa,0,1)
                    np.logical_and.at(clear,edge_owners,~(np.linalg.norm(point-start-along[:,None]*u,axis=1)<radius-tolerance))
        return clear

    def swept_capsules_clear_mask(self, starts, ends, radius, height, *, tolerance=1e-6):
        """Exact continuous linear translations of upright body capsules.

        The axis sweeps a planar rectangle; source triangles must stay at least
        radius away. No sample spacing or artificial foot lift is involved.
        Closed-collider containment is checked at the initial pose as well.
        """
        from .sweep import triangle_distance_squared
        starts=np.asarray(starts,dtype=float).reshape(-1,3)
        ends=np.asarray(ends,dtype=float).reshape(-1,3)
        if starts.shape!=ends.shape or not np.isfinite([starts,ends]).all() or not 0<radius<height/2:
            raise ValueError('Expected finite body translations and capsule dimensions')
        if not 0<=tolerance<radius:raise ValueError('Invalid geometric tolerance')
        clear=~self.solid_mask(starts+[0,height/2,0])
        vertical=np.linalg.norm((ends-starts)[:,[0,2]],axis=1)<1e-9
        ids=np.flatnonzero(vertical)
        if len(ids):
            bottom=starts[ids].copy();top=ends[ids].copy()
            bottom[:,1]=np.minimum(starts[ids,1],ends[ids,1])+radius
            top[:,1]=np.maximum(starts[ids,1],ends[ids,1])+height-radius
            clear[ids]&=self.capsules_clear_mask(bottom,top,radius,tolerance=tolerance)
        lower=np.minimum(starts,ends)-[radius,0,radius]
        upper=np.maximum(starts,ends)+[radius,height,radius]
        for tile in self.index['tiles']:
            low,high=np.asarray(tile['bounds'])
            selected=np.flatnonzero(clear&~vertical&np.all((upper>=low)&(lower<=high),axis=1))
            if not len(selected):continue
            mesh=self._tile(tile);triangles=mesh.triangles;tree=mesh.triangles_tree
            for offset in range(0,len(selected),256):
                batch=selected[offset:offset+256]
                faces,counts=tree.intersection_v(lower[batch],upper[batch])
                if not len(faces):continue
                owners=np.repeat(batch,counts.astype(np.intp))
                a=starts[owners]+[0,radius,0];b=ends[owners]+[0,radius,0]
                c=ends[owners]+[0,height-radius,0];d=starts[owners]+[0,height-radius,0]
                for swept in (np.stack([a,b,c],axis=1),np.stack([a,c,d],axis=1)):
                    distance=triangle_distance_squared(swept,triangles[faces])
                    np.logical_and.at(clear,owners,distance>=(radius-tolerance)**2)
        return clear

    def ground_support_mask(self, starts, ends, extent, max_slope):
        """Continuous first-surface support for independent linear foot spans.

        Combine source tiles before selecting the highest face. A fixed-distance
        sequence of vertical rays cannot certify subcell gaps or steep slivers.
        This establishes support only; callers own body and exclusion checks.
        """
        from .support import supported_span
        starts=np.asarray(starts,dtype=float).reshape(-1,3)
        ends=np.asarray(ends,dtype=float).reshape(-1,3)
        if (starts.shape!=ends.shape or not np.isfinite(starts).all() or not np.isfinite(ends).all()
                or not math.isfinite(extent) or extent<=0 or not math.isfinite(max_slope)
                or not 0<=max_slope<90):
            raise ValueError('Expected finite foot spans, positive association extent and ground slope')
        lower=np.minimum(starts,ends)-[0,extent,0]
        upper=np.maximum(starts,ends)+[0,extent,0]
        minimum=math.cos(math.radians(max_slope))
        result=np.zeros(len(starts),dtype=bool)
        for offset in range(0,len(starts),256):
            stop=min(offset+256,len(starts))
            candidates=[[] for _ in range(stop-offset)]
            for tile in self.index['tiles']:
                low,high=np.asarray(tile['bounds'])
                batch=np.flatnonzero(np.all((upper[offset:stop]>=low)&(lower[offset:stop]<=high),axis=1))+offset
                if not len(batch):continue
                mesh=self._tile(tile)
                ids,counts=mesh.triangles_tree.intersection_v(lower[batch],upper[batch])
                cursor=0
                for index,count in zip(batch,counts):
                    count=int(count)
                    if count:candidates[index-offset].append(mesh.triangles[ids[cursor:cursor+count]])
                    cursor+=count
            for index,parts in enumerate(candidates,offset):
                if parts:
                    result[index]=supported_span(starts[index],ends[index],np.concatenate(parts),extent,minimum)
        return result

    def first_contacts(self,starts,ends):
        starts=np.asarray(starts,float).reshape(-1,3)
        positions=np.full_like(starts,np.nan);normals=np.full_like(starts,np.nan)
        nearest=np.full(len(starts),np.inf)
        for tile,mesh,owners,faces,distances,points in self._segment_candidates(starts,ends):
            clamped=np.maximum(0.,distances);order=np.lexsort((clamped,owners))
            chosen=order[np.r_[True,np.diff(owners[order])!=0]]
            chosen=chosen[clamped[chosen]<nearest[owners[chosen]]]
            ids=owners[chosen];nearest[ids]=clamped[chosen]
            positions[ids]=points[chosen];normals[ids]=mesh.face_normals[faces[chosen]]
        return SurfaceContacts(positions,normals)

    def segments(self,starts,ends) -> list[list[SurfaceHit]]:
        """All surface crossings on finite XYZ segments, ordered by distance.

        These are point rays, not capsule sweeps. Empty means no hit in the
        imported subset; it never proves the segment is traversable in game.
        """
        starts=np.asarray(starts,float).reshape(-1,3)
        results=[[] for _ in starts]
        for tile,mesh,owners,faces,distances,positions in self._segment_candidates(starts,ends):
            face_ends,tables=self._source_table(tile)
            for index,face,d,position in zip(owners,faces,distances,positions):
                index=int(index);face=int(face);d=float(d)
                piece_index=int(np.searchsorted(face_ends,face,side='right'))
                source=tile['pieces'][piece_index]
                local_face=face-(int(face_ends[piece_index-1]) if piece_index else 0)
                results[index].append(SurfaceHit(tuple(map(float,position)),
                    tuple(map(float,mesh.face_normals[face])),max(0.,d),
                    self.kind,tile['file'],face,source['name'],
                    source.get('scene_group',''),self.index.get('activation','not_decoded'),tables[piece_index].at(local_face)))
        return [sorted(hits,key=lambda hit:hit.distance) for hits in results]

    def _segment_candidates(self,starts,ends):
        """Native finite-ray predicates shared by rich hits and first contacts."""
        starts = np.asarray(starts,dtype=float).reshape(-1,3)
        ends = np.asarray(ends,dtype=float).reshape(-1,3)
        if starts.shape!=ends.shape or not np.isfinite(starts).all() or not np.isfinite(ends).all():
            raise ValueError('Expected matching finite XYZ segments')
        delta = ends-starts
        lengths = np.linalg.norm(delta,axis=1)
        if np.any(lengths<=1e-9) or not np.isfinite(lengths).all():
            raise ValueError('Segment length must be positive and finite')
        directions = delta/lengths[:,None]
        lower,upper = np.minimum(starts,ends),np.maximum(starts,ends)
        for tile in self.index['tiles']:
            low,high = np.asarray(tile['bounds'])
            selected = np.flatnonzero(np.all((upper>=low)&(lower<=high),axis=1))
            if not len(selected):
                continue
            mesh = self._tile(tile)
            tree=mesh.triangles_tree
            # Reuse the source R-tree. Finite AABBs avoid both infinite-ray
            # tails and rebuilding a cropped mesh/R-tree for every direction.
            # Keep the exact finite-ray broad phase, then evaluate its pairs
            # together. The batch size bounds temporary arrays, not coverage.
            for offset_index in range(0,len(selected),256):
                batch=selected[offset_index:offset_index+256]
                ids,counts=tree.intersection_v(lower[batch]-1e-8,upper[batch]+1e-8)
                if not len(ids):continue
                owners=np.repeat(batch,counts.astype(np.intp))
                triangles=mesh.triangles[ids]
                edge1=triangles[:,1]-triangles[:,0]
                edge2=triangles[:,2]-triangles[:,0]
                cross=np.cross(directions[owners],edge2)
                determinant=np.einsum('ij,ij->i',edge1,cross)
                # Double-sided Moller-Trumbore. Tolerances are numerical,
                # not a movement clearance or a traversability allowance.
                valid=np.abs(determinant)>1e-12
                inv=np.divide(1.,determinant,out=np.zeros_like(determinant),where=valid)
                offset=starts[owners]-triangles[:,0]
                u=np.einsum('ij,ij->i',offset,cross)*inv
                q=np.cross(offset,edge1)
                v=np.einsum('ij,ij->i',q,directions[owners])*inv
                distance=np.einsum('ij,ij->i',edge2,q)*inv
                valid &= (u>=-1e-9)&(v>=-1e-9)&(u+v<=1+1e-9)
                valid &= (distance>=-1e-8)&(distance<=lengths[owners]+1e-8)
                # Shared triangle edges can yield identical geometric hits.
                # Keep original face identity and order; consumers already
                # handle coincident source surfaces.
                rows=np.flatnonzero(valid)
                if len(rows):
                    row_owners=owners[rows];row_distances=distance[rows]
                    positions=starts[row_owners]+directions[row_owners]*row_distances[:,None]
                    yield tile,mesh,row_owners,ids[rows],row_distances,positions
