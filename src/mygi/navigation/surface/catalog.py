"""Discover complete graphs and own a read-only, serialized query context."""
from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
import threading

import numpy as np
import trimesh

from mygi.world.geometry import TriangleScene
from .runtime import RuntimeGraph
from mygi.world.files import contained


@dataclass(frozen=True)
class GraphEntry:
    directory: Path
    meta: dict


class SurfaceCatalog:
    def __init__(self, settings):
        current=json.loads((settings.project/'config/surface-demo.json').read_text(encoding='utf-8'))
        if 'package' not in current:raise ValueError('Compile a runtime package before starting the viewer')
        self.runtime_directory=(settings.project/current['package']).resolve()
        self.package=json.loads((self.runtime_directory/'manifest.json').read_text(encoding='utf-8'))
        if self.package.get('format')!='navigation-package-v1':raise ValueError('Unsupported navigation package')
        self.default_directory=next((self.runtime_directory/p for p in self.package['graphs']
                                     if Path(p).name==self.package['default']),None)
        if self.default_directory is None:raise ValueError('Runtime default graph is missing')
        self.lock = threading.RLock()
        self.loaded = None
        self.cost_snapshot = None

    def costs(self,graph,policy):
        """One bounded immutable snapshot, protected by the query context lock."""
        from .costs import cost_view
        with self.lock:
            identity=(graph.meta['identity'],policy.identity)
            if self.cost_snapshot is None or self.cost_snapshot[0]!=identity:
                self.cost_snapshot=(identity,cost_view(graph,policy))
            return self.cost_snapshot[1]

    def entries(self):
        entries=[]
        for relative in self.package['graphs']:
            directory=contained(self.runtime_directory,self.runtime_directory/relative)
            meta=json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
            if meta['identity']!=directory.name:raise ValueError('Runtime graph identity mismatch')
            entries.append(GraphEntry(directory,meta))
        return entries

    def entry(self, identity=None):
        for entry in self.entries():
            if ((identity is None and entry.directory == self.default_directory) or
                    (identity is not None and identity in (entry.meta['identity'],entry.meta.get('source_identity'),*entry.meta.get('aliases',())))):
                return entry
        raise FileNotFoundError('Unknown completed surface graph')

    @contextmanager
    def open(self, identity=None):
        # Queries never mutate map data or the selection of other tabs.
        with self.lock:
            entry = self.entry(identity)
            if self.loaded is None or self.loaded[0].directory != entry.directory:
                self.cost_snapshot=None
                graph = RuntimeGraph(entry.directory)
                world_directory=graph.world_directory
                with np.load(world_directory/'world.npz', allow_pickle=False) as world:
                    mesh = trimesh.Trimesh(world['vertices'], world['faces'], process=False)
                scene = TriangleScene.__new__(TriangleScene)
                scene.directory = world_directory
                scene.kind = 'current_physical_world'
                scene.index = json.loads((world_directory/'world-index.json').read_text(encoding='utf-8'))
                if len(scene.index['tiles'])!=1:raise ValueError('World snapshot must have one merged source tile')
                scene.loaded = {scene.index['tiles'][0]['file']:mesh,'source':mesh}
                scene.fact_files=graph.fact_files
                area = graph.ground_areas/graph.ground_areas.sum()
                self.loaded = (graph, scene, area)
            yield self.loaded
