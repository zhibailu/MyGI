"""Optional source display facts; independent of geometry and navigation identity."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re


@lru_cache(maxsize=2)
def _read(path, modified, size):
    data=json.loads(path.read_text(encoding='utf-8'))
    if data['schema']!=1:raise ValueError('Unsupported display resource schema')
    return data


class DisplayResources:
    def __init__(self, resources: Path):
        self.root=resources/'world-display/mondstadt-01'

    def manifest(self):
        path=self.root/'manifest.json'
        if not path.exists():return dict(components={},meshes={},textures={})
        stat=path.stat()
        return _read(path,stat.st_mtime_ns,stat.st_size)

    def for_scene(self, doc, objects):
        manifest=self.manifest();rows={};meshes={}
        for obj in objects:
            ref=obj.get('source',{}).get('component')
            if obj['layer']!='render' or not ref:continue
            facts=manifest['components'].get(f'{ref[0].lower()}:{ref[1]}')
            if facts is None:continue
            rows[obj['id']]=facts
            mesh=obj['mesh'];entry=manifest['meshes'].get(doc['meshes'][mesh]['sha256'])
            if entry is not None:
                if len(entry['submeshes'])==1:meshes[mesh]=dict(uv=entry['uv'])
                else:rows[obj['id']]=dict(facts,unsupported='multiple_submeshes',preview=None)
            else:rows[obj['id']]=dict(facts,unsupported='missing_matching_source_uv',preview=None)
        return dict(objects=rows,meshes=meshes,
                    coverage=dict(render_objects=sum(o['layer']=='render' for o in objects),
                                  source_facts=len(rows),textured=sum(bool(o.get('preview')) for o in rows.values())))

    def texture(self, digest):
        if not re.fullmatch('[0-9a-f]{64}',digest):raise FileNotFoundError('Unknown display texture')
        if not any(t['sha256']==digest for t in self.manifest()['textures'].values()):
            raise FileNotFoundError('Unregistered display texture')
        path=self.root/'textures'/f'{digest}.png'
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError('Display texture identity mismatch')
        return path
