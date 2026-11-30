"""Single-frame camera sector: paired radial edges and alpha-overlay evidence."""
from dataclasses import asdict, dataclass

import cv2
import numpy as np

ALPHA = np.float32([18.632, 20.157, 24.093, 34.617, 38.566, 41.94,
                   47.654, 51.087, 58.561, 63.925, 67.759, 71.77, 75.214])


@dataclass(frozen=True)
class RayEvidence:
    degrees: float
    strength: float
    support_pixels: int
    span_pixels: int
    radial_bins: tuple[float, ...]

    @property
    def supported_bins(self) -> int:
        return sum(value > .10 for value in self.radial_bins)


@dataclass(frozen=True)
class SectorEstimate:
    degrees: float | None
    score: float
    reason: str | None
    photometric_support: float
    photometric_contrast: float
    photometric_agreement: float
    photometric_background: float
    photometric_peak_width_degrees: float
    competing_margin: float
    left: RayEvidence
    right: RayEvidence

    def as_dict(self) -> dict:
        return asdict(self)


class CameraSectorDetector:
    """156px north-up crop, centered at (78,78); no history or input side effects.

    Geometry and photometry score the same 720 hypotheses. Neither estimator
    serves as a fallback for the other. A rejected hypothesis has no angle.
    Scores measure image support, not a calibrated probability of correctness.
    """

    def __init__(self):
        radius = np.broadcast_to(np.arange(19, 79, dtype=np.float32), (360, 60)).copy()
        theta = np.broadcast_to(np.arange(360, dtype=np.float32)[:, None], (360, 60)).copy()
        xx, yy = cv2.polarToCart(radius, theta, angleInDegrees=True)
        self._photo_x, self._photo_y = xx+78, yy+78
        self._alpha1 = 229+np.searchsorted(ALPHA, radius)
        self._alpha2 = 137+1.43*radius
        self._icon_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._radial_smooth = (5, 1)
        self._edge_alpha = (1-(137+1.43*np.arange(19, 79, dtype=np.float32))/255)[None, :, None]

        theta = np.radians(np.arange(720, dtype=np.float32)/2)[:, None]
        radius = np.arange(19, 79, dtype=np.float32)[None, :]
        ux, uy, tx, ty = np.sin(theta), -np.cos(theta), np.cos(theta), np.sin(theta)
        self._ray_maps = tuple(
            ((78+(radius+dr)*ux+dt*tx).astype(np.float32),
             (78+(radius+dr)*uy+dt*ty).astype(np.float32))
            for dr, dt in [(0, -2), (0, 2), (-2, 0), (2, 0)])
        self._indices = np.arange(720)

    def _photometry(self, src: np.ndarray) -> np.ndarray:
        # BetterGI's inverse-alpha hue/brightness model. The complete circular
        # support curve is retained; its maximum alone cannot certify a sector.
        maximum, minimum = src.max(axis=2), src.min(axis=2)
        invalid = (maximum == minimum) & (maximum >= 50) & (maximum <= 127)
        difference = np.minimum(maximum-minimum,
                                np.clip(np.rint((255-maximum)/6), 0, 255).astype(np.uint8))+10
        ratio = np.clip(np.rint(np.where(invalid, 255, maximum).astype(float)/difference*10), 0, 255)
        invalid = np.uint8(ratio > 200)*255
        invalid = cv2.morphologyEx(cv2.dilate(invalid, self._icon_kernel),
                                   cv2.MORPH_CLOSE, self._icon_kernel)
        polar = cv2.remap(src, self._photo_x, self._photo_y, cv2.INTER_LINEAR)
        mask = cv2.remap(invalid, self._photo_x, self._photo_y, cv2.INTER_NEAREST) != 0
        hue = cv2.cvtColor(polar, cv2.COLOR_BGR2HLS_FULL)[:, :, 0].astype(np.float32)
        gray = cv2.cvtColor(polar, cv2.COLOR_BGR2GRAY).astype(np.float32)
        outside = np.where(mask, gray, gray*255/self._alpha1).astype(np.float32)
        unblended = (gray-255)*255/self._alpha2+255
        inside = np.where(mask, unblended, unblended*255/self._alpha1).astype(np.float32)
        hist_out = cv2.calcHist([hue, outside], [0, 1], None, [256, 256], [0, 256, 0, 256])
        hist_in = cv2.calcHist([hue, inside], [0, 1], None, [256, 256], [0, 256, 0, 256])
        votes = np.zeros((360, 60), np.float32)
        valid = (outside >= 0) & (inside < 256)
        votes[valid & (outside >= 256)] = 255
        votes[valid & (outside < 256) & (inside < 0)] = -255
        normal = valid & (outside < 256) & (inside >= 0)
        ha = hist_out[hue[normal].astype(int), outside[normal].astype(int)]
        hb = hist_in[hue[normal].astype(int), inside[normal].astype(int)]
        votes[normal] = np.where(ha > hb, 0, np.where(np.abs(ha-hb) < .0001, 100, 255))
        signal = cv2.resize(votes.sum(axis=1)[None, :], (720, 1), interpolation=cv2.INTER_CUBIC)
        shifted = np.roll(signal, 181, axis=1)
        windows = cv2.integral(signal-shifted)[1, 1:]+shifted[:, :181].sum()
        # Integral index describes a window endpoint. Convert its center into
        # north=0 clockwise half-degree indices, matching the geometric rays.
        return np.roll(windows/(181*60*255), 90)

    def _geometry(self, src: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        smooth = cv2.GaussianBlur(src.astype(np.float32), (3, 3), 0)
        color_before, color_after = (
            cv2.remap(smooth, xx, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            for xx, yy in self._ray_maps[:2])
        gray = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY)
        before, after = cv2.cvtColor(color_before, cv2.COLOR_BGR2GRAY), cv2.cvtColor(color_after, cv2.COLOR_BGR2GRAY)
        inner, outer = (
            cv2.remap(gray, xx, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            for xx, yy in self._ray_maps[2:4])
        across, along = after-before, outer-inner
        alignment = np.abs(across)/(np.hypot(across, along)+1e-4)
        # White alpha overlay increases dark pixels more than already bright
        # ones. Normalize that effect and cap individual votes so an icon or
        # one cliff edge cannot outweigh an entire ray.
        strength = across/(255-np.minimum(before, after)+20)
        rays = []
        for polarity, outside in [(1, color_before), (-1, color_after)]:
            delta = (color_after-color_before)*polarity
            expected = (255-outside)*self._edge_alpha
            residual = np.linalg.norm(delta-expected, axis=2)
            tolerance = .65*np.linalg.norm(expected, axis=2)+5
            physical_fit = 1/(1+(residual/tolerance)**2)
            evidence = np.clip(strength*polarity/.12, 0, 1)*alignment**2*physical_fit
            rays.append(cv2.GaussianBlur(evidence, self._radial_smooth, 0))
        return tuple(rays)

    @staticmethod
    def _ray_scores(support: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        bins = support.reshape(720, 6, 10).mean(axis=2)
        # Occlusions may split the line. Require support spread across radius,
        # rather than either one uninterrupted line or disconnected peak votes.
        coverage = support.mean(axis=1)
        score = coverage*np.minimum((bins > .10).sum(axis=1)/4, 1)
        return score, bins

    @staticmethod
    def _ray_evidence(index, support, scores, bins) -> RayEvidence:
        pixels = np.flatnonzero(support[index] > .10)
        span = int(pixels[-1]-pixels[0]+1) if pixels.size else 0
        return RayEvidence(index/2, float(scores[index]), int(pixels.size), span,
                           tuple(float(v) for v in bins[index]))

    def measure(self, src: np.ndarray) -> SectorEstimate:
        if src.shape != (156, 156, 3) or src.dtype != np.uint8:
            raise ValueError('Camera sector requires a 156x156 uint8 BGR minimap crop')
        photo = self._photometry(src)
        positive, negative = self._geometry(src)
        left_scores, left_bins = self._ray_scores(positive)
        right_scores, right_bins = self._ray_scores(negative)
        # Positive transition enters the sector; 90 degrees clockwise, the
        # negative transition leaves it. The reported view is their bisector.
        geometry = np.roll(np.sqrt(left_scores*np.roll(right_scores, -180)), 90)
        contrast = float(np.ptp(photo))
        agreement = (photo-photo.min())/max(contrast, 1e-5)
        peak_width = float(np.count_nonzero(agreement >= .8)/2)
        joint = geometry*agreement**4
        # Enforce ray length/coverage on the entire hypothesis set before
        # selecting the maximum. A nearby valid line must not be discarded
        # simply because a subpixel-shifted, shorter fragment scored higher.
        def ray_valid(support, scores, bins):
            present = support > .10
            count = present.sum(axis=1)
            first = present.argmax(axis=1)
            last = 59-present[:, ::-1].argmax(axis=1)
            # A putative boundary cannot explain the cone if another long ray
            # of the same polarity is more than twice as strong. This catches
            # pairing one true boundary with a weaker road when the other true
            # boundary contradicts the proposed sector.
            # Radius coverage is already enforced by count/span/bins. An
            # additional absolute score floor rejects long but partially
            # icon-occluded edges even when the paired cone is unambiguous.
            return ((scores >= .5*scores.max()) &
                    (count >= 25) & (last-first+1 >= 30) &
                    ((bins > .10).sum(axis=1) >= 3))
        edges_valid = np.roll(ray_valid(positive, left_scores, left_bins) &
                              np.roll(ray_valid(negative, right_scores, right_bins), -180), 90)
        eligible = edges_valid
        best = int(np.where(eligible, joint, 0).argmax()) if eligible.any() else int(joint.argmax())
        left = self._ray_evidence((best-90) % 720, positive, left_scores, left_bins)
        right = self._ray_evidence((best+90) % 720, negative, right_scores, right_bins)
        separated = np.abs((self._indices-best+360) % 720-360) > 24
        competing = float(joint[separated].max())
        margin = float(1-competing/max(float(joint[best]), 1e-5))
        # A 90.5-degree window covers 181/720 of the angular samples. The
        # remaining region must be less sector-like: widespread whitening
        # cannot establish a single 90-degree view cone.
        background = float((photo.mean()*720-photo[best]*181)/539)
        reason = None
        if contrast < .08 or photo[best] < .2:
            reason = 'camera_sector_photometry_missing'
        elif peak_width > 90:
            reason = 'camera_sector_photometry_ambiguous'
        elif not eligible[best]:
            reason = 'camera_sector_edges_missing'
        elif agreement[best] < .85 or photo[best] < 1.5*background:
            reason = 'camera_sector_evidence_conflict'
        # Require the winner to be at least 1.25 times the strongest distinct
        # direction. A high absolute score alone cannot resolve two sectors.
        elif margin < .20:
            reason = 'camera_sector_ambiguous'
        return SectorEstimate(best/2 if reason is None else None, float(joint[best]), reason,
                              float(photo[best]), contrast, float(agreement[best]), background,
                              peak_width, margin, left, right)
