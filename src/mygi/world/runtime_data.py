"""Sealed display data, shared meshes and colors; no preparation inputs needed."""
from collections import Counter
from functools import lru_cache
import gzip
import json

from .files import contained, verified
from .windows import DisplayWindows
from .holding_data import read_surfaces


@lru_cache(maxsize=8)
def read_payload(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        return json.load(stream)


class RuntimeRegions(DisplayWindows):
    """Use the same window assembly contract with precompiled block inputs."""
    def __init__(self, directory, manifest):
        self.directory = directory
        self.manifest = manifest

    def _region(self, region):
        if region != self.manifest['region']:
            raise FileNotFoundError('Unknown runtime region')

    def _block(self, region, key):
        self._region(region)
        reference = self.manifest['blocks'].get(key)
        if reference is None:
            raise FileNotFoundError('Block is not installed')
        return read_payload(contained(self.directory, self.directory/reference))

    def list(self):
        return self.manifest['regions']

    def index(self, region):
        self._region(region)
        return read_payload(self.directory/'region.json.gz')

    def display_fingerprint(self, region):
        self._region(region)
        return self.manifest['display_fingerprint']

    def prepared_window(self, region, key):
        block = self._block(region, key)
        assets = {name: (contained(self.directory, self.directory/row['file']), row['sha256'])
                  for name, row in block['assets'].items()}
        return block['document'], block['objects'], assets, block['ref']

    def detail(self, region, key):
        return self._block(region, key)['detail']

    def holding_surfaces(self, region, selection):
        surfaces = {}
        counts = Counter(); missing = []
        for key in selection.split('~'):
            row = self._block(region, key)['holding']
            decoded=read_surfaces(contained(self.directory,self.directory/row['file']))
            for mode,triangles in decoded.items():surfaces.setdefault(mode,[]).extend(triangles)
            counts.update(row['counts']); missing.extend(row['missing'])
        return dict(surfaces=surfaces, counts=dict(counts), missing=missing,
                    approximation='2m_patch_center_contact_body_clearance')

    def navigation_surface(self, region, selection):
        return [poly for key in selection.split('~')
                for poly in self.navigation_polygons(region, key)]

    def navigation_polygons(self, region, key):
        return self._block(region, key)['navigation_surface']

    def display_support(self, region, selection):
        # Assembly prefixes only terrain IDs. Source appearance belongs to render IDs.
        objects = {}; meshes = {}; coverage = Counter()
        for key in selection.split('~'):
            row = self._block(region, key)['display']
            objects.update(row['objects']); meshes.update(row['meshes'])
        _, rows, _, _ = self.display_window(region, selection)
        coverage.update(render_objects=sum(o['layer']=='render' for o in rows),
                        source_facts=len(objects), textured=sum(bool(o.get('preview')) for o in objects.values()))
        return dict(objects=objects, meshes=meshes, coverage=dict(coverage))

    def display_texture(self, digest):
        row = self.manifest['textures'].get(digest)
        if row is None:
            raise FileNotFoundError('Unknown runtime texture')
        return verified(contained(self.directory, self.directory/row), digest)

    def mesh(self, region, key, mesh_id):
        entry = self.prepared_window(region, key)[2].get(mesh_id)
        if entry is None:
            raise FileNotFoundError('Unknown runtime mesh')
        return verified(*entry)
