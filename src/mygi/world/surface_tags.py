"""Static collider tag lookup, separate from body geometry and climb states.

Native CN7.2 RVA 0x15534e0 searches exclusive cumulative triangle ends;
0x1554410 falls back to the owner GameObject tag when no range matches.
"""
from bisect import bisect_right
from dataclasses import dataclass


@dataclass(frozen=True)
class SurfacePermissions:
    climb_tags: frozenset[int]

    def climbable(self, tag):
        # Other tags may pass layer/actor overrides. Do not invent a denial.
        return True if tag.value in self.climb_tags else None


@dataclass(frozen=True)
class SurfaceTag:
    value: int | None
    source: str
    range_index: int | None = None

@dataclass(frozen=True)
class ColliderTagTable:
    object_tag: int | None
    use_ranges: bool = False
    ends: tuple[int, ...] = ()
    tags: tuple[int, ...] = ()

    def __post_init__(self):
        if len(self.ends) != len(self.tags):
            raise ValueError('Tag ranges and values must have matching lengths')
        if any(end < 0 for end in self.ends) or any(a >= b for a, b in zip(self.ends, self.ends[1:])):
            raise ValueError('Expected strictly increasing triangle range ends')

    def at(self, triangle_index: int) -> SurfaceTag:
        if self.use_ranges and triangle_index >= 0:
            index = bisect_right(self.ends, triangle_index)
            if index < len(self.ends):
                return SurfaceTag(self.tags[index], 'triangle_range', index)
        return SurfaceTag(self.object_tag, 'game_object' if self.object_tag is not None else 'unknown')
