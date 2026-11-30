"""Search scheduling and spatial discovery limits, not game motion bounds."""
from dataclasses import dataclass


@dataclass(frozen=True)
class SearchLimits:
    spacing: float = 3.
    # Interactive allowance shared by first-route discovery and automatic
    # detour refinement. Runtime policy only; never a movement distance cap.
    seconds: float = 60.
    max_candidates: int | None = None
    max_states: int | None = None
