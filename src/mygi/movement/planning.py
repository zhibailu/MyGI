"""Fixed planning resources; no actor, telemetry, waiting or execution budgets.

Resolve full-stamina assumptions into geometric limits once. A movement action
extends from supported ground to supported ground; phase boundaries do not refill
its budget. Sources belong to the model, not to a particular game session.
"""
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
import tomllib
import numpy as np

from .flight import GlideDynamics
from .ledges import matches as is_ledge


@dataclass(frozen=True)
class ClimbDynamics:
    """Animation-event cost on traced wall normals, independent of live state.

    Axis cycles come from root motion. Diagonal blends use the slower sourced
    axis, an explicit conservative envelope rather than invented blend physics.
    """
    vertical_cycle_metres: float
    lateral_cycle_metres: float
    events_per_cycle: float
    slope_reference_degrees: float
    base_charge: float
    slope_linear: float
    slope_quadratic: float
    maximum_charge: float

    def __post_init__(self):
        values=tuple(vars(self).values())
        if not all(isfinite(v) for v in values) or min(self.vertical_cycle_metres,
                self.lateral_cycle_metres,self.events_per_cycle,self.base_charge)<=0:
            raise ValueError('Finite sourced climb dynamics required')
        if self.maximum_charge<self.base_charge:
            raise ValueError('Climb charge bounds reversed')

    @property
    def minimum_per_metre(self):
        return self.events_per_cycle*self.base_charge/max(self.vertical_cycle_metres,self.lateral_cycle_metres)

    def rates(self, normals, lateral=False):
        """Sourced stamina/metre, shared by traces and preprocessed steps."""
        normal=np.asarray(normals,float)
        angle=np.degrees(np.arccos(np.clip(normal[...,1]/np.linalg.norm(normal,axis=-1),-1.,1.)))
        offset=angle-self.slope_reference_degrees
        charge=np.clip(self.base_charge+self.slope_linear*offset+self.slope_quadratic*offset*offset,
                       self.base_charge,self.maximum_charge)
        cycle=np.where(lateral,self.lateral_cycle_metres,self.vertical_cycle_metres)
        return self.events_per_cycle*charge/cycle

    def required(self,action):
        total=0.;covered=0.;rates=[]
        for phase in action.phases:
            if phase.kind!='ascend':continue
            for i,(a,b) in enumerate(zip(phase.points,phase.points[1:])):
                keys=phase.inputs[i] if phase.inputs else phase.keys
                cycle=(self.vertical_cycle_metres if set(keys)<=set(('W','S')) else self.lateral_cycle_metres)
                charge=self.maximum_charge
                if len(phase.normals)==len(phase.points):
                    rate=float(self.rates(phase.normals[i:i+2],not set(keys)<=set(('W','S'))).max())
                else:rate=self.events_per_cycle*charge/cycle
                distance=float(np.linalg.norm(np.asarray(b)-a))
                total+=distance*rate;covered+=distance;rates.append(rate)
        # Attachment and mantle remain in the same budget. Without contact
        # evidence a stored geometry action receives the maximum sourced charge.
        rate=max(rates,default=self.events_per_cycle*self.maximum_charge/
                 min(self.vertical_cycle_metres,self.lateral_cycle_metres))
        return total+max(0.,action.length-covered)*rate


@dataclass(frozen=True)
class PlanningResources:
    full_stamina: float
    climb_stamina_per_metre: float
    evidence: tuple[str, ...]
    glide: GlideDynamics | None = None
    # User policy: preserve a quarter for unforeseen situations, across all
    # stamina-consuming movement. This is not a client physics constant.
    usable_fraction: float = .75
    climb: ClimbDynamics | None = None

    @classmethod
    def load(cls, project: Path):
        """One explicit offline model; never read a character or execution profile."""
        path=project/'config/planning-resources.toml'
        values=tomllib.loads(path.read_text(encoding='utf-8'))
        values['evidence']=tuple(values['evidence'])
        climb=values.pop('climb',None)
        climb=ClimbDynamics(**climb) if climb is not None else None
        glide=values.pop('glide',None)
        if glide is not None:
            glide['evidence']=tuple(glide['evidence'])
            glide=GlideDynamics(**glide)
        return cls(**values,glide=glide,climb=climb)

    def __post_init__(self):
        if not self.evidence or not all(self.evidence):
            raise ValueError('Planning resource model requires evidence')
        if not all(isfinite(v) and v > 0 for v in
                   (self.full_stamina, self.climb_stamina_per_metre, self.usable_fraction)):
            raise ValueError('Positive finite planning resource values required')
        if self.usable_fraction > 1:
            raise ValueError('Usable stamina cannot exceed full stamina')

    @property
    def usable_stamina(self):
        return self.full_stamina * self.usable_fraction

    @property
    def climb_path_limit(self):
        return self.usable_stamina / (self.climb.minimum_per_metre if self.climb else self.climb_stamina_per_metre)

    @property
    def glide_range_limit(self):
        if self.glide is None:
            return None
        return self.usable_stamina * self.glide.horizontal_speed / self.glide.stamina_per_second

    def accepts(self, action):
        if action.mode == 'climb' and not is_ledge(action):
            return (self.climb.required(action)<=self.usable_stamina if self.climb is not None else
                    action.length <= self.climb_path_limit)
        if action.mode == 'glide':
            if self.glide is None:
                return False
            # Duration is propagated by the motion model, including all airborne
            # phases that consume stamina. A geometry-only diagonal has no cost
            # evidence and cannot be promoted to a valid resource-bounded action.
            duration = action.requirements.get('duration')
            return (duration is not None and isfinite(duration) and duration >= 0 and
                    duration * self.glide.stamina_per_second <= self.usable_stamina)
        return True
