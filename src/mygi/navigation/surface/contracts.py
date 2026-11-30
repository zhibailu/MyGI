"""Shared numeric graph contracts; no construction, search or execution imports."""
from dataclasses import dataclass
import numpy as np

# Stable on-disk codes. Removing a capability must not renumber these values.
NAMES = ('walk', 'climb', 'attach', 'mantle', 'drop', 'glide', 'jump', 'glide_attack', 'swim', 'enter_water', 'leave_water',
         'swim_dash', 'glide_water', 'drop_water', 'glide_attack_water', 'climb_water')
# Retain retired codes for historical decoding, never as active capabilities.
RETIRED_CODES = frozenset({NAMES.index('swim_dash')})
AIR, GROUND, CONTACT, HANDOFF = range(4)
WATER, SHORE = 4, 5
AIR_WATER = 6
RUN, UP, DOWN, SIDE, GLIDE = range(5)


@dataclass(frozen=True)
class ActionLayer:
    geometry: dict
    costs: dict

    def check(self, states):
        g, c = self.geometry, self.costs
        edges, offsets = g['edges'], g['edge_offsets']
        phases = len(g['segment_ids'])
        if edges.shape != (len(offsets)-1, 2) or offsets[0] != 0 or offsets[-1] != phases:
            raise ValueError('Invalid action phase offsets')
        if np.any(np.diff(offsets) < 0) or np.any(edges < 0) or np.any(edges >= states):
            raise ValueError('Invalid action state references')
        if np.any(g['segment_ids'] < 0) or np.any(g['segment_ids'] >= len(g['paths'])):
            raise ValueError('Invalid phase geometry references')
        for key in ('phase_modes', 'reverse', 'metrics', 'resource_metrics', 'normal_y', 'missing'):
            if len(g[key]) != phases:raise ValueError('Incomplete phases: '+key)
        for key in ('seconds', 'stamina', 'unknown'):
            if len(c[key]) != len(edges):raise ValueError('Incomplete action costs')
        for key in ('phase_seconds', 'phase_stamina'):
            if len(c[key]) != phases or not np.isfinite(c[key]).all() or np.any(c[key] < 0):
                raise ValueError('Invalid phase costs')
        if np.any(np.diff(g['edge_offsets']) == 0):raise ValueError('Empty action')
        return self


def describe_phases(geometry, costs, edge):
    g = geometry; lo, hi = g['edge_offsets'][edge:edge+2]
    for at in range(int(lo),int(hi)):
        path = g['paths'][g['segment_ids'][at]]
        if g['reverse'][at]:path = path[::-1]
        yield int(g['phase_modes'][at]),path,float(costs['phase_seconds'][at]),int(g['missing'][at])
