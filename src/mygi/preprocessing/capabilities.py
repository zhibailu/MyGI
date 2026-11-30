"""Explicit maintenance targets and independently bound candidate producers."""
from dataclasses import dataclass, field
from typing import Callable
from .primitives import PRIMITIVES

BY_NAME = {p.name: p for p in PRIMITIVES}
SUPPORTED = tuple(p.name for p in PRIMITIVES if p.name != 'jump')
# Stable protocol numbers. New domains append codes; removal never renumbers.
STATE_MODES = {'stand': 0, 'climb': 1, 'float': 2}


@dataclass(frozen=True)
class Target:
    allowed: tuple[str, ...] = SUPPORTED

    def __post_init__(self):
        if not self.allowed or len(set(self.allowed)) != len(self.allowed):
            raise ValueError('A nonempty, unique maintenance target is required')
        missing = set(self.allowed)-set(SUPPORTED)
        if missing:
            raise ValueError('Unimplemented motion capabilities: '+', '.join(sorted(missing)))

    @property
    def actions(self):
        allowed = set(self.allowed)
        return tuple(p for p in PRIMITIVES if p.name in allowed and set(p.uses) <= allowed)

    @property
    def domains(self):
        used = {domain for p in self.actions for pair in p.pairs for domain in pair}
        return tuple(name for name in sorted(STATE_MODES,key=STATE_MODES.get) if name in used)

    def document(self):
        active = {p.name for p in self.actions}
        return dict(allowed=sorted(self.allowed), actions=[p.name for p in self.actions],
                    domains=list(self.domains), excluded={name: sorted(set(BY_NAME[name].uses)-set(self.allowed))
                        for name in self.allowed if name not in active})


@dataclass(frozen=True)
class CandidateSource:
    action: str
    pair: tuple[str, str]
    inputs: dict
    generate: Callable[[dict], dict]
    statistics: dict = field(default_factory=dict)
    facts: dict = field(default_factory=dict)
    stream: Callable | None = None

    def batches(self,states):
        """Optional bounded producer; the consumer owns validation and release."""
        if self.stream is None:yield self.generate(states)
        else:yield from self.stream(states)


@dataclass(frozen=True)
class StateSource:
    domain: str
    inputs: dict
    generate: Callable[[], dict]


@dataclass(frozen=True)
class CapabilitySources:
    actions: tuple[CandidateSource, ...]
    states: tuple[StateSource, ...] = ()


def preflight(target, generators, pricers):
    """Requirements come from the target, never from installed producer keys."""
    active = target.actions
    required = {p.generator for p in active if p.generator not in ('ground', 'air')}
    missing = required-set(generators)
    if missing:
        raise ValueError('Missing candidate producers: '+', '.join(sorted(missing)))
    missing = {p.pricing for p in active}-set(pricers)
    if missing:
        raise ValueError('Missing action pricers: '+', '.join(sorted(missing)))
