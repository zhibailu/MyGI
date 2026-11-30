"""Original scene packages own display; navigation is an optional derived binding."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import struct
import tomllib

import numpy as np

from mygi.config import Settings
from .regions import RegionalScenes
from .landmarks import load_teleports


@dataclass(frozen=True)
class SceneRef:
    id: str
    title: str
    metadata_sha256: str
    geometry_sha256: str
    navmesh_sha256: str
    bounds: tuple[tuple[float, ...], ...]
    kind: str
    sources: tuple[str, ...]
    execution_blockers: tuple[str, ...]
    profile: dict[str, float]
    navigation_ready: bool
    summary: dict


class SceneRepository:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.root = settings.resources/'scenes'
        self._documents = {}
        self.regions = RegionalScenes(settings)

    @staticmethod
    def _contained(root: Path, relative: str) -> Path:
        path = (root/relative).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError('Scene path escaped its resource root')
        return path

    def _registry(self):
        return tomllib.loads((self.settings.project/'config/scenes.toml').read_text(encoding='utf-8'))['scenes']

    def package_directory(self, scene_id: str):
        if not re.fullmatch(r'[A-Za-z0-9_-]+', scene_id):
            raise ValueError('Invalid scene identifier')
        registry = self._registry()
        if scene_id not in registry:
            raise FileNotFoundError(f'Scene not registered: {scene_id}')
        return self._contained(self.root, registry[scene_id]['package'])

    def document(self, scene_id: str):
        key=self.regions.scene_key(scene_id)
        if key is not None:
            return dict(self.regions.prepared_window('mondstadt',key)[0],id=scene_id)
        path = self.package_directory(scene_id)/'scene.json'
        stat = path.stat()
        signature = (stat.st_mtime_ns, stat.st_size)
        saved = self._documents.get(path)
        if saved is None or saved[0] != signature:
            raw = path.read_bytes()
            document = json.loads(raw.decode('utf-8'))
            if document['schema'] != 1 or document['id'] != scene_id:
                raise ValueError('Scene package identity mismatch')
            saved = signature, document, hashlib.sha256(raw).hexdigest()
            self._documents[path] = saved
        return saved[1]

    def get(self, scene_id: str) -> SceneRef:
        if re.fullmatch(r'mondstadt-model-[0-9a-f]{64}',scene_id):
            from mygi.navigation.neighborhood import window_description
            model=json.loads((self.settings.state/'cache/world-models'/(scene_id+'.json')).read_text(encoding='utf-8'))
            builds,metadata=window_description(self.regions,'mondstadt',None,model['keys'])
            return SceneRef(scene_id,'蒙德 · 连续世界模型',
                hashlib.sha256(json.dumps(metadata,sort_keys=True).encode()).hexdigest(),
                metadata['geometry_sha256'],metadata['navmesh_sha256'],tuple(map(tuple,metadata['bounds'])),
                'continuous_world_model',tuple(builds),('运动参数与通行能力需核验',),metadata['profile'],True,dict(blocks=list(builds)))
        match=re.fullmatch(r'mondstadt-neighborhood-(-?\d+_-?\d+)',scene_id)
        if match:
            from mygi.navigation.neighborhood import window_description
            builds,metadata=window_description(self.regions,'mondstadt',match[1])
            return SceneRef(scene_id,'蒙德 · 跨块运动窗口 '+match[1],
                hashlib.sha256(json.dumps(metadata,sort_keys=True).encode()).hexdigest(),
                metadata['geometry_sha256'],metadata['navmesh_sha256'],
                tuple(map(tuple,metadata['bounds'])),'regional_movement_window',tuple(builds),
                ('跨块组合运动需实机核验',),metadata['profile'],True,dict(blocks=list(builds)))
        key=self.regions.scene_key(scene_id)
        if key is not None:
            return SceneRef(**self.regions.scene_ref(key))
        data = self.document(scene_id)
        blockers = list(data['execution_blockers'])
        if not data['scene_complete']:
            blockers.append('场景完整性尚未验收')
        navigation = data.get('navigation')
        profile, navsha = {}, ''
        if navigation:
            if navigation['scene_geometry_sha256'] != data['geometry_sha256']:
                raise ValueError('Navigation was derived from another scene package')
            raw = (self.directory(scene_id)/'build.json').read_bytes()
            if hashlib.sha256(raw).hexdigest() != navigation['metadata_sha256']:
                raise ValueError('Navigation binding changed')
            build = json.loads(raw.decode('utf-8'))
            if build.get('scene_geometry_sha256') != data['geometry_sha256']:
                raise ValueError('Navigation build does not identify its source scene package')
            if build['geometry_sha256'] != navigation['geometry_sha256']:
                raise ValueError('Navigation input binding mismatch')
            profile, navsha = build['profile'], build['navmesh_sha256']
            if not build.get('scene_complete'):
                blockers.append('导航输入完整性尚未验收')
            if not build.get('shape_calibrated_in_game'):
                blockers.append('角色通行参数尚未校准')
        elif '尚未生成导航产物' not in blockers:
            blockers.append('尚未生成导航产物')
        path = self.package_directory(scene_id)/'scene.json'
        return SceneRef(scene_id, data['title'], self._documents[path][2], data['geometry_sha256'], navsha,
            tuple(tuple(p) for p in data['bounds']), data['kind'], tuple(data['sources']),
            tuple(dict.fromkeys(blockers)), profile, bool(navigation), data['summary'])

    def list(self):
        return [self.get(key) for key in sorted(self._registry())]+[
            SceneRef(**ref) for ref in self.regions.scene_refs()]

    def origins(self,scene_id):
        bounds=self.get(scene_id).bounds
        return [dict(id=p.id,name=p.name,areas=p.areas,xyz=[p.arrival_x,p.arrival_y,p.arrival_z])
                for p in load_teleports(self.settings.data/'teleports.json')
                if p.arrival_y is not None and all(bounds[0][i]<=v<=bounds[1][i]
                    for i,v in enumerate((p.arrival_x,p.arrival_y,p.arrival_z)))]

    def chunk_document(self,scene_id,chunk_id):
        key=self.regions.scene_key(scene_id)
        if key is not None:
            if chunk_id!='window':raise FileNotFoundError('Unknown regional window chunk')
            return dict(objects=self.regions.prepared_window('mondstadt',key)[1])
        return json.loads(self.chunk(scene_id,chunk_id).read_text(encoding='utf-8'))

    def _asset(self, scene_id, category, asset_id):
        data = self.document(scene_id)
        entry = data[category].get(asset_id)
        if entry is None:
            raise FileNotFoundError('Scene asset not registered')
        path = self._contained(self.package_directory(scene_id), entry['file'])
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if digest != entry['sha256']:
            raise ValueError('Scene asset fingerprint mismatch')
        return path

    def chunk(self, scene_id, chunk_id):
        return self._asset(scene_id, 'chunks', chunk_id)

    def render_mesh(self, scene_id, mesh_id):
        key=self.regions.scene_key(scene_id)
        if key is not None:return self.regions.mesh('mondstadt',key,mesh_id)
        return self._asset(scene_id, 'meshes', mesh_id)

    def directory(self, scene_id):
        key=self.regions.scene_key(scene_id)
        if key is not None:return self.regions.layer_directory('mondstadt',key)[0]
        navigation = self.document(scene_id).get('navigation')
        if not navigation:
            raise ValueError('场景尚未生成导航产物')
        return self._contained(self.settings.resources/'navigation', navigation['directory'])

    def navigation_surface(self, scene_id):
        key=self.regions.scene_key(scene_id)
        if key is not None:return self.regions.polygons('mondstadt',key)
        self.get(scene_id)
        directory = self.directory(scene_id)
        build = json.loads((directory/'build.json').read_text(encoding='utf-8'))
        path = directory/'polygons.json'
        if hashlib.sha256(path.read_bytes()).hexdigest() != build['polygons_sha256']:
            raise ValueError('Navigation surface fingerprint mismatch')
        return path

    def mesh(self, scene_id):
        """The optional navigation input, explicitly separate from display meshes."""
        key=self.regions.scene_key(scene_id)
        if key is not None:
            directory,build=self.regions.layer_directory('mondstadt',key)
            from .regions import verified
            return verified(directory/'input.meshbin',build['geometry_sha256'])
        navigation = self.document(scene_id).get('navigation')
        if not navigation:
            raise ValueError('场景尚未生成导航产物')
        self.get(scene_id)
        path = self.directory(scene_id)/'input.meshbin'
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if digest != navigation['geometry_sha256']:
            raise ValueError('Navigation input fingerprint mismatch')
        return path

    def verify_navigation(self,scene_id):
        scene=self.get(scene_id)
        if scene.kind in ('regional_movement_window','continuous_world_model'):
            for key in scene.sources:self.mesh('mondstadt-block-'+key)
        else:self.mesh(scene_id)

    def navigator(self,scene_id):
        scene=self.get(scene_id)
        if scene.kind=='continuous_world_model':
            from mygi.navigation.neighborhood import NeighborhoodNavigator
            return NeighborhoodNavigator(self.regions,'mondstadt',None,self.settings,keys=scene.sources)
        if scene.kind=='regional_movement_window':
            from mygi.navigation.neighborhood import NeighborhoodNavigator
            return NeighborhoodNavigator(self.regions,'mondstadt',scene_id.removeprefix('mondstadt-neighborhood-'),self.settings)
        from mygi.navigation.ground import GroundNavigator
        return GroundNavigator(self.directory(scene_id),settings=self.settings)

    def geometry(self, scene_id):
        raw = self.mesh(scene_id).read_bytes()
        magic, nv, nf = struct.unpack_from('<iii', raw)
        if magic != 0x314E4947 or nv <= 0 or nf <= 0 or len(raw) != 12+12*(nv+nf):
            raise ValueError('Invalid scene geometry layout')
        vertices = np.frombuffer(raw, '<f4', nv*3, 12).reshape(-1, 3)
        faces = np.frombuffer(raw, '<i4', nf*3, 12+nv*12).reshape(-1, 3)
        if not np.isfinite(vertices).all() or (faces < 0).any() or (faces >= nv).any():
            raise ValueError('Invalid scene geometry values')
        return vertices, faces
