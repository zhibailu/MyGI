"""Live-frame SIFT localization with a retained 3x3 feature-block selection.

Uses BetterGI's Teyvat_0_2048_SIFT assets and documented x/z transform.
This estimates a horizontal surface-map position, not native XYZ telemetry.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from mygi.perception.vision import MinimapVision


def pixel_to_world(pixel: np.ndarray) -> tuple[float, float]:
    return (24576-float(pixel[1]))/2, (32768-float(pixel[0]))/2


@dataclass(frozen=True)
class Position:
    x: float | None
    z: float | None
    mode: str
    good_matches: int
    inliers: int
    inlier_ratio: float
    reprojection_error_pixels: float | None
    query_coverage: float
    elapsed_ms: float
    reason: str | None

    def as_dict(self) -> dict:
        return {**asdict(self), "height": None, "map": "Teyvat",
                "physical_floor": None, "absolute_error": None,
                "source": "BetterGI surface SIFT assets / Python OpenCV",
                "status": "visual_estimate" if self.x is not None else "unavailable"}
