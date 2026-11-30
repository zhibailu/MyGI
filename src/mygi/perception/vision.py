"""HUD validation and geometrically verified camera-sector observations."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from mygi.perception.camera_sector import ALPHA, CameraSectorDetector, SectorEstimate


@dataclass(frozen=True)
class Heading:
    camera_compass_degrees: float | None
    score: float
    hud_score: float
    reason: str | None
    sector: SectorEstimate | None = None

    def as_dict(self) -> dict:
        return {"camera_compass_degrees": self.camera_compass_degrees,
                "angle_convention": "north=0, clockwise; north-up minimap required",
                "camera_score": self.score, "camera_score_kind": "paired_rays_and_photometry", "hud_score": self.hud_score,
                "camera_evidence": self.sector.as_dict() if self.sector else None,
                "body_heading_degrees": None, "body_heading_status": "not_measured",
                "absolute_angle_error": None, "reason": self.reason}


def _white(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return (hsv[:, :, 2] > 200) & (hsv[:, :, 1] < 60)


class MinimapVision:
    def __init__(self, template: Path, instance_template: Path | None = None):
        self.hud_templates = []
        for path in [template, instance_template or template.with_name('hud-instance-exit.png')]:
            image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(path)
            self.hud_templates.append(image)
        self.camera = CameraSectorDetector()

    def hud_score(self, frame: np.ndarray) -> float:
        height, width = frame.shape[:2]
        scale = height / 1440
        x0, y0, x1, y1 = (round(v * scale) for v in (33, 28, 127, 110))
        if x1 > width or y1 > height:
            return 0.0
        observed_image = frame[y0:y1, x0:x1]
        observed = _white(observed_image)
        # Sky behind the icon can also be white. Validate the icon's foreground
        # and its contour rather than penalizing unrelated white background.
        kernel = np.ones((3, 3), np.uint8)
        observed_edges = cv2.dilate(cv2.Canny(observed_image, 60, 120), kernel) > 0
        scores = []
        # Ordinary gameplay uses Paimon; instanced gameplay replaces it with
        # an exit glyph. Both are explicit foreground-shape templates.
        for image in self.hud_templates:
            template_image = cv2.resize(image, (x1-x0, y1-y0), interpolation=cv2.INTER_AREA)
            template = _white(template_image)
            expected_edges = (cv2.Canny(template_image, 60, 120) > 0) & (cv2.dilate(template.astype(np.uint8), kernel) > 0)
            white_recall = np.count_nonzero(observed & template)/max(1, np.count_nonzero(template))
            edge_recall = np.count_nonzero(observed_edges & expected_edges)/max(1, np.count_nonzero(expected_edges))
            scores.append(min(white_recall, edge_recall))
        return float(max(scores))

    def require_main(self, frame: np.ndarray) -> float:
        height, width = frame.shape[:2]
        if height < 540 or abs(width / height - 16/9) > .02:
            raise ValueError(f"当前画面 {width}×{height} 不符合定位校准：需要完整的 16:9 客户区，至少 960×540")
        score = self.hud_score(frame)
        if score < .8:
            raise ValueError(f"Gameplay HUD not established (HUD overlap={score:.3f}); no input")
        return score

    def measure_heading(self, frame: np.ndarray) -> Heading:
        hud = self.hud_score(frame)
        try:
            self.require_main(frame)
        except ValueError as error:
            return Heading(None, 0, hud, str(error))
        src = cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_LINEAR)[47:203, 90:246].copy()
        sector = self.camera.measure(src)
        return Heading(sector.degrees, sector.score, hud, sector.reason, sector)
