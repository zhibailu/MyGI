"""Compact read-only action graph; no build dependencies or geometry mutation."""
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from .graph import NavigationGraph, EdgeLookup
from .array_codec import load as load_arrays
from mygi.world.files import contained, verified


class RuntimeGraph(NavigationGraph):
    def __init__(self, directory):
        self.directory = Path(directory)
        self.world_directory = self.directory
        self.meta = json.loads((self.directory/'manifest.json').read_text(encoding='utf-8'))
        if self.meta.get('format') != 'surface-runtime-v2':
            raise ValueError('Unsupported runtime graph; compile preparation inputs first')
        if self.meta.get('geometry_ready') and self.meta.get('pending') != 0:
            raise ValueError('Incomplete compact surface graph')
        for name, expected in self.meta['files'].items():
            verified(contained(self.directory, self.directory/name), expected)
        arrays = load_arrays(self.directory/'runtime.npz')
        step=self.meta['storage']['guidance_step']
        self.coordinates=(arrays['coordinates'] if step is None else
                          np.concatenate([arrays['coordinate_origin']+arrays['coordinate_grid']*step,arrays['precise_points']]))
        self.points = self.coordinates[arrays['state_points']]
        self.modes = arrays['modes']
        self.ground_areas = arrays['ground_areas']
        self.edges = arrays['edges']
        self.kinds = arrays['kinds']
        self.seconds = arrays['seconds']
        self.stamina = arrays['stamina']
        self.unknown = arrays['unknown']
        self.phase_offsets = arrays['phase_offsets']
        self.phase_point_offsets = arrays['phase_point_offsets']
        self.phase_points = arrays['phase_points']
        self.phase_modes = arrays['phase_modes']
        self.phase_seconds = arrays['phase_seconds']
        self.phase_missing = arrays['phase_missing']
        # The file already contains sorted, certified connections and winners.
        # Building array views is decoding, never discovery/validation of edges.
        winners = arrays['winners']
        self.matrix = csr_matrix((self.seconds[winners], self.edges[winners, 1],
                                  arrays['matrix_indptr']), shape=(len(self.points),)*2)
        self.edge_lookup = EdgeLookup(self.matrix, winners)
        self.out_order = np.arange(len(self.edges), dtype=np.int32)
        self.out_offsets = arrays['out_offsets']
        self.geometry_ready = self.meta['geometry_ready']
        self.fact_files={name:contained(self.directory,self.directory/name) for name in self.meta.get('fact_names',())}
        self._finish()

    def phases(self, edge):
        lo, hi = self.phase_offsets[edge:edge+2]
        for phase in range(int(lo),int(hi)):
            a,b=self.phase_point_offsets[phase:phase+2]
            seconds=self.phase_seconds[phase]
            yield (int(self.phase_modes[phase]), self.coordinates[self.phase_points[a:b]],
                   float(self.seconds[edge] if np.isnan(seconds) else seconds), int(self.phase_missing[phase]))
