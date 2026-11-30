"""One sampled state contract; no image, platform or runtime dependencies."""
from dataclasses import dataclass
from math import isfinite
from typing import Protocol
from threading import Event


@dataclass(frozen=True)
class Stamina:
    """Amounts in the same resource units as MotionProfile, never fractions.

    Visual adapters use a fixed display calibration across accounts. A native
    adapter must convert game points into these units before publishing state.
    """
    current: float
    maximum: float
    resolution: float = 0.  # Smallest distinguishable amount; exact sources use zero.

    def __post_init__(self):
        if not all(isfinite(v) for v in (self.current,self.maximum)) or not 0 <= self.current <= self.maximum or self.maximum <= 0:
            raise ValueError('Invalid current/maximum stamina')
        if not isfinite(self.resolution) or not 0 <= self.resolution <= self.maximum:
            raise ValueError('Invalid stamina resolution')

    @property
    def fraction(self):
        return self.current/self.maximum

    @property
    def is_full(self):
        return self.maximum-self.current <= self.resolution


@dataclass(frozen=True)
class Progress:
    moving: bool
    seconds: float
    # Metric displacement is available to native sources; optical displacement
    # is evidence only and is never relabelled as meters.
    meters: float | None = None
    pixels: float | None = None
    features: int | None = None


@dataclass(frozen=True)
class ActorState:
    sequence: int
    captured: float
    completed: float
    x: float | None
    z: float | None
    heading: float | None  # camera: north=0 clockwise, degrees
    position_reason: str | None
    heading_reason: str | None
    motion: str
    gameplay: bool
    y: float | None = None
    body_heading: float | None = None
    stamina: Stamina | None = None
    stamina_reason: str | None = 'unavailable'
    progress: Progress | None = None
    frame: int | None = None  # optional evidence reference, never the state ID
    source: str = 'visual'

    @property
    def y_measured(self):
        return self.y is not None

    def require(self, now, max_age, *, position=True, heading=False, stamina=False):
        """All fields are sampled together; adapters may not merge old fields."""
        if not 0 <= now-self.captured <= max_age:
            raise RuntimeError('Character state expired')
        if not self.gameplay:
            raise RuntimeError('Character is not in controllable gameplay')
        if position and (self.x is None or self.z is None or self.position_reason or
                not all(isfinite(v) for v in (self.x,self.z)) or
                self.y is not None and not isfinite(self.y)):
            raise RuntimeError('Character position unavailable: '+str(self.position_reason))
        if heading and (self.heading is None or self.heading_reason or not isfinite(self.heading)):
            raise RuntimeError('Camera heading unavailable: '+str(self.heading_reason))
        if stamina and self.stamina is None:
            raise RuntimeError('Current stamina unavailable: '+str(self.stamina_reason))
        return self


@dataclass(frozen=True)
class StateCapabilities:
    xz_tolerance: float = 1.5
    altitude: bool = False
    gliding: bool = False


class StateProvider(Protocol):
    requires_frame: bool

    def sample(self, frame) -> ActorState: ...
    def reset(self) -> None: ...
    def close(self) -> None: ...


class StateStream(Protocol):
    pose: ActorState | None
    closed: Event
    def wait_pose(self, after: float=0., timeout: float=8.) -> ActorState: ...
