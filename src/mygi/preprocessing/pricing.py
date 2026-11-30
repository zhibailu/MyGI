"""Offline phase pricing from shared pure motion models."""
import numpy as np
from dataclasses import asdict, dataclass
from mygi.movement.planning import PlanningResources
from mygi.movement.swimming import SwimmingModel
from mygi.navigation.surface.contracts import GLIDE

TIMING_COLUMNS = ('run','climb_up','climb_down','climb_side')
SWIM = 5


@dataclass(frozen=True)
class PhaseModels:
    resources: PlanningResources
    swimming: SwimmingModel | None = None

    @classmethod
    def surface(cls, project):
        return cls(PlanningResources.load(project))

    @classmethod
    def water(cls, project):
        return cls(PlanningResources.load(project), SwimmingModel.load(project))


def dependencies(geometry, timing, models):
    """Only parameters actually read by nonzero phase metrics own a cost."""
    resources = models.resources
    active = np.any(geometry['metrics'] != 0, axis=0)
    result = dict(timing={key: timing.speeds[key] for i,key in enumerate(TIMING_COLUMNS) if active[i]})
    if active[GLIDE]:
        result['glide'] = dict(horizontal_speed=resources.glide.horizontal_speed,
                               stamina_per_second=resources.glide.stamina_per_second)
    if np.any(geometry['resource_metrics']):
        result['climb'] = asdict(resources.climb)
    if len(active)>SWIM and active[SWIM]:
        if models.swimming is None:raise ValueError('Swimming phases require a swimming model')
        result['swim'] = dict(speed=timing.speeds['swim'],
                              stamina_per_second=models.swimming.stamina_per_second,
                              evidence=models.swimming.evidence)
    return result


def price(geometry, timing, models):
    """Reweight phases without world access or geometric verification."""
    resources = models.resources
    g = geometry; m = g['metrics']; r = g['resource_metrics']
    inputs = dependencies(g,timing,models)
    terms = np.zeros_like(m)
    for i,key in enumerate(TIMING_COLUMNS):
        if key in inputs['timing']:terms[:,i] = m[:,i]/timing.speeds[key]
    phase_stamina = np.zeros(len(m))
    if 'climb' in inputs:
        normals = np.column_stack([np.sqrt(np.maximum(0.,1-g['normal_y']**2)),g['normal_y'],np.zeros(len(m))])
        handoff_rate = (resources.climb.events_per_cycle*resources.climb.maximum_charge/
                       min(resources.climb.vertical_cycle_metres,resources.climb.lateral_cycle_metres))
        phase_stamina = (r[:,0]*resources.climb.rates(normals)+
                         r[:,1]*resources.climb.rates(normals,True)+r[:,2]*handoff_rate)
    if 'glide' in inputs:
        terms[:,GLIDE] = m[:,GLIDE]/resources.glide.horizontal_speed
        phase_stamina += terms[:,GLIDE]*resources.glide.stamina_per_second
    if 'swim' in inputs:
        terms[:,SWIM] = m[:,SWIM]/timing.speeds['swim']
        phase_stamina += terms[:,SWIM]*models.swimming.stamina_per_second
    phase_seconds = terms.sum(axis=1)
    at = g['edge_offsets'][:-1]
    def total(a):return np.add.reduceat(a,at) if len(at) else np.empty(0,dtype=a.dtype)
    return dict(phase_seconds=phase_seconds,phase_stamina=phase_stamina,
                seconds=total(phase_seconds),stamina=total(phase_stamina),unknown=total(g['missing']))
