"""Execution budgets use explicit, evidenced motion bounds, never search limits."""
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
import tomllib

from .capabilities import resource_cost
from .jumping import JUMP_HEIGHT_METRES
from mygi.state.types import Stamina




@dataclass(frozen=True)
class MotionProfile:
    evidence: tuple[str, ...]
    climb_speed_lower: float
    glide_speed_lower: float
    safe_drop_height: float
    glide_ratio_lower: float
    stamina_capacity: float
    climb_stamina_per_meter_upper: float
    glide_stamina_per_second_upper: float
    stamina_recovery_per_second_lower: float
    transition_seconds_upper: float
    stamina_recovery_delay_upper: float
    calibrated: bool = True
    jump_rise_lower: float | None = JUMP_HEIGHT_METRES

    def __post_init__(self):
        from dataclasses import fields
        if not self.evidence or not all(self.evidence):
            raise ValueError('Motion profile needs evidence references')
        for field in fields(self):
            if field.name not in ('evidence', 'calibrated'):
                value = getattr(self, field.name)
                if field.name == 'jump_rise_lower' and value is None:
                    continue
                if (isinstance(value, bool) or not isfinite(value) or
                        (value < 0 if field.name == 'stamina_recovery_delay_upper' else value <= 0)):
                    raise ValueError('Invalid motion bound: '+field.name)

    @classmethod
    def load(cls, project: Path, *, field_trial=False):
        path = project/('config/traveler-motion-trial.toml' if field_trial else 'config/traveler-motion.toml')
        if not path.exists():
            return None
        values = tomllib.loads(path.read_text(encoding='utf-8'))
        if values.pop('actor_id') != 'traveler-slot-1' or (not field_trial and values.get('calibrated') is not True):
            raise ValueError('Motion profile is not calibrated for slot-1 Traveler')
        values['evidence'] = tuple(values['evidence'])
        for reference in values['evidence']:
            if not (project/reference).is_file():
                raise ValueError('Missing motion evidence: '+reference)
        return cls(**values)


@dataclass(frozen=True)
class ActionBudget:
    max_seconds: float
    stamina_required: float


@dataclass(frozen=True)
class StaminaCheckpoint:
    decision: str
    current_fraction: float | None
    required: float
    usable: float | None
    wait_seconds: float


def stamina_checkpoint(required: float, stamina: Stamina | None, profile: MotionProfile):
    """One pre-action snapshot; spend at most three quarters of that snapshot.

    Insufficient stamina causes one refill, not repeated decisions during
    recovery. Unavailable stamina requires another valid observation, never a blind refill.
    """
    if not isfinite(required) or required < 0:
        raise ValueError('Invalid checkpoint stamina requirement')
    fraction = None if stamina is None else stamina.fraction
    if fraction is None and required:
        return StaminaCheckpoint('unavailable',None,required,None,0.)
    if stamina is not None and required > .75*stamina.maximum:
        raise ValueError('Action exceeds three quarters of full stamina; choose another connection')
    usable = None if stamina is None else .75*stamina.current
    if required == 0 or usable is not None and required <= usable:
        return StaminaCheckpoint('ready', fraction, required, usable, 0.)
    missing = stamina.maximum-stamina.current
    seconds = profile.stamina_recovery_delay_upper+missing/profile.stamina_recovery_per_second_lower
    return StaminaCheckpoint('refill', fraction, required, usable, seconds)


def action_budget(segment, profile: MotionProfile):
    """One owner for exact action resource feasibility, during search and preview."""
    if segment.mode not in ('climb', 'glide', 'drop'):
        return None, ('Unsupported mode: '+segment.mode,)
    seconds, stamina, errors = resource_cost(segment, profile)
    blockers = list(errors)
    if stamina > .75*profile.stamina_capacity:
        blockers.append('exceeds three quarters of full stamina budget')
    return ActionBudget(seconds, stamina), tuple(blockers)


def route_budgets(route, profile: MotionProfile | None):
    budgets, blockers = [], []
    if route.status not in ('complete', 'conditional') or not route.segments:
        blockers.append('No complete itinerary: '+route.status)
    for index, segment in enumerate(route.segments):
        if segment.mode == 'walk':
            budgets.append(None)
            if 'ground_support_step' in segment.requirements:
                blockers.append(f'Segment {index+1}: original-surface ground bridge execution tracking unavailable')
            continue
        if profile is None:
            blockers.append(f'Segment {index+1} {segment.mode}: evidenced motion bounds unavailable')
            budgets.append(None)
            continue
        budget, errors = action_budget(segment, profile)
        budgets.append(budget)
        blockers.extend(f'Segment {index+1}: {error}' for error in errors)
    return tuple(budgets), tuple(blockers)
