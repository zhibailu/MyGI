"""Local multiview plant landmarks; no authoritative material coordinates.

The stationary panorama identifies stems with independent local heights. Metric
positions use a camera-height prior and live BetterGI XZ. Local landmarks guide
bounded model-checked approaches; stopped visual/F evidence owns completion.
"""

from dataclasses import dataclass
import math
from itertools import product

import numpy as np
from scipy.optimize import linear_sum_assignment

from mygi.perception.flowers import FOCAL, FlowerBox, PlantTrack, FlowerTracker
from mygi.perception.tracking import LocalFlowerTracker


@dataclass
class PlantLandmark(PlantTrack):
    elevation: float = 0.0


@dataclass(frozen=True)
class GroundView:
    pitch: float = 35.0
    height: float = 5.2
    foot_y: float = 820.0

    def relative(self, box, heading):
        s, c = math.sin(math.radians(self.pitch)), math.cos(math.radians(self.pitch))
        foot = (self.foot_y - 540.0) / FOCAL
        rear = (c - foot * s) / (foot * c + s)
        u, v = (box.cx - 960.0) / FOCAL, (box.y1 - 540.0) / FOCAL
        if v * c + s <= 0.05:
            return None
        forward = (c - v * s) / (v * c + s) - rear
        lateral = u / (v * c + s)
        h = math.radians(heading)
        return np.array(
            [
                forward * math.cos(h) - lateral * math.sin(h),
                -forward * math.sin(h) - lateral * math.cos(h),
            ]
        )

    def project(self, relative_xz, heading, box):
        h = math.radians(heading)
        forward = np.dot(relative_xz, [math.cos(h), -math.sin(h)]) / self.height
        lateral = np.dot(relative_xz, [-math.sin(h), -math.cos(h)]) / self.height
        s, c = math.sin(math.radians(self.pitch)), math.cos(math.radians(self.pitch))
        foot = (self.foot_y - 540.0) / FOCAL
        rear = (c - foot * s) / (foot * c + s)
        depth = (forward + rear) * c + s
        if depth <= 0.05:
            return None
        x = 960.0 + FOCAL * lateral / depth
        y = 540.0 + FOCAL * (c - (forward + rear) * s) / depth
        width = box.x1 - box.x0
        return FlowerBox(
            x - width / 2, y - box.height, x + width / 2, y, box.confidence
        )

    def project_stem(self, relative_xz, relative_y, heading, box):
        h = math.radians(heading)
        s, c = math.sin(math.radians(self.pitch)), math.cos(math.radians(self.pitch))
        foot = (self.foot_y - 540.0) / FOCAL
        rear = (c - foot * s) / (foot * c + s)
        forward = np.dot(relative_xz, [math.cos(h), -math.sin(h)]) / self.height + rear
        lateral = np.dot(relative_xz, [-math.sin(h), -math.cos(h)]) / self.height
        up = relative_y / self.height - 1.0
        depth = forward * c - up * s
        if depth <= 0.05:
            return None
        x = 960.0 + FOCAL * lateral / depth
        y = 540.0 + FOCAL * (-forward * s - up * c) / depth
        width = box.x1 - box.x0
        return FlowerBox(
            x - width / 2, y - box.height, x + width / 2, y, box.confidence
        )


def census_plants(observations, origin, *, ground_y=0.0):
    """Triangulate stationary orbit observations; terrain heights may differ.

    Camera-height scale is a prior, not measured world Y. Do not exclude an
    observed stem by a planar distance estimate. Only image evidence inventories
    stems; local XZ positions subsequently guide routing and re-association.
    """
    samples = [(obs[0], obs[1], b) for obs in observations for b in obs[2]]
    if len(samples) < 4:
        return GroundView(), [], dict(complete=False)
    positions = np.array(
        [
            obs[3] if len(obs) > 3 else (origin[0], ground_y, origin[1])
            for obs in observations
            for b in obs[2]
        ],
        dtype=float,
    )
    positions -= np.array([origin[0], ground_y, origin[1]])
    frames = np.array([f for f, _, _ in samples])
    heading = np.radians([h for _, h, _ in samples])
    ch, sh = np.cos(heading), np.sin(heading)
    uv = np.array([[(b.cx - 960) / FOCAL, (b.y1 - 540) / FOCAL] for _, _, b in samples])
    scale = np.array([max(25.0, b.height * 0.35) for _, _, b in samples])
    best = None
    heights = (
        (3.5, 4.5, 5.2, 6.0)
        if np.linalg.norm(np.ptp(positions[:, [0, 2]], axis=0)) > 2.0
        else (5.2,)
    )
    for pitch, height in product(range(25, 66, 5), heights):
        view = GroundView(pitch=float(pitch), height=height)
        s, c = np.sin(np.radians(pitch)), np.cos(np.radians(pitch))
        foot = (view.foot_y - 540) / FOCAL
        rear = view.height * (c - foot * s) / (foot * c + s)
        origins = np.column_stack(
            [-rear * ch, np.full(len(samples), view.height), rear * sh]
        )
        origins += positions
        directions = np.column_stack(
            [
                (c - uv[:, 1] * s) * ch - uv[:, 0] * sh,
                -s - uv[:, 1] * c,
                -(c - uv[:, 1] * s) * sh - uv[:, 0] * ch,
            ]
        )
        directions /= np.linalg.norm(directions, axis=1)[:, None]
        ii, jj = np.triu_indices(len(samples), 1)
        yaw = np.abs((heading[ii] - heading[jj] + np.pi) % (2 * np.pi) - np.pi)
        valid = (
            (yaw > np.radians(12))
            & (yaw < np.radians(130))
            & (frames[ii] != frames[jj])
        )
        ii, jj = ii[valid], jj[valid]
        b = np.einsum("ij,ij->i", directions[ii], directions[jj])
        w = origins[ii] - origins[jj]
        d = np.einsum("ij,ij->i", directions[ii], w)
        e = np.einsum("ij,ij->i", directions[jj], w)
        den = 1 - b * b
        t = (b * e - d) / np.maximum(den, 1e-9)
        u = (e - b * d) / np.maximum(den, 1e-9)
        pa = origins[ii] + t[:, None] * directions[ii]
        pb = origins[jj] + u[:, None] * directions[jj]
        points = (pa + pb) / 2
        valid = (
            (den > 0.002)
            & (t > 0)
            & (u > 0)
            & (np.linalg.norm(pa - pb, axis=1) < 1.0)
            & (np.linalg.norm(points[:, [0, 2]], axis=1) < 25)
            & (np.abs(points[:, 1]) < 6)
        )
        points = points[valid]
        if not len(points):
            continue

        def residual(points):
            delta = points[:, None, :] - origins[None, :, :]
            forward = delta[:, :, 0] * ch - delta[:, :, 2] * sh
            lateral = -delta[:, :, 0] * sh - delta[:, :, 2] * ch
            up = delta[:, :, 1]
            depth = forward * c - up * s
            xy = np.stack(
                [
                    lateral / np.maximum(depth, 0.01),
                    (-forward * s - up * c) / np.maximum(depth, 0.01),
                ],
                axis=-1,
            )
            errors = np.linalg.norm((xy - uv) * FOCAL, axis=-1) / scale
            errors[depth <= 0.05] = 1e6
            return errors

        errors = residual(points)
        remaining = np.ones(len(samples), bool)
        groups = []
        for _ in range(len(samples) // 4):
            inliers = (errors < 1) & remaining[None, :]
            counts = inliers.sum(axis=1)
            choices = np.argsort(-counts)[: min(100, len(points))]
            chosen = None
            for k in choices:
                ix = np.flatnonzero(inliers[k])
                unique = []
                for f in np.unique(frames[ix]):
                    same = ix[frames[ix] == f]
                    unique.append(same[np.argmin(errors[k, same])])
                ix = np.array(unique, dtype=int)
                if (
                    len(ix) < 4
                    or len(np.unique((np.degrees(heading[ix]) % 360 // 15).astype(int)))
                    < 2
                ):
                    continue
                score = (len(ix), -float(np.mean(errors[k, ix] ** 2)))
                if chosen is None or score > chosen[0]:
                    chosen = (score, k, ix)
            if chosen is None:
                break
            _, k, ix = chosen
            # Refit the observed 3-D point by all supporting rays.
            projectors = (
                np.eye(3)[None, :, :]
                - directions[ix, :, None] * directions[ix, None, :]
            )
            xyz = np.linalg.lstsq(
                projectors.sum(axis=0),
                np.einsum("nij,nj->ni", projectors, origins[ix]).sum(axis=0),
                rcond=None,
            )[0]
            groups.append((xyz, ix))
            remaining[ix] = False
        assigned = sum(len(ix) for _, ix in groups)
        if not assigned:
            continue
        score = (
            (1 - assigned / len(samples))
            + 0.03 * len(groups)
            + sum(
                float(np.sum(residual(xyz[None, :])[0, ix] ** 2)) for xyz, ix in groups
            )
            / assigned
            * 0.2
        )
        if best is None or score < best[0]:
            best = score, view, groups, assigned
    if best is None:
        return GroundView(), [], dict(complete=False)
    score, view, groups, assigned = best
    tracks = []
    for xyz, ix in sorted(groups, key=lambda g: tuple(g[0][[0, 2]])):
        tracks.append(
            PlantLandmark(
                len(tracks) + 1,
                np.array(origin) + xyz[[0, 2]],
                samples[ix[-1]][2],
                hits=len(ix),
                seen=-1,
                elevation=ground_y + float(xyz[1]),
            )
        )
    return (
        view,
        tracks,
        dict(
            complete=assigned / len(samples) >= 0.8,
            observations=len(samples),
            assigned=assigned,
            assigned_fraction=assigned / len(samples),
            pitch=view.pitch,
            score=score,
            camera_height_prior=view.height,
            scope="stable visible stems in stationary panorama",
            method="camera-orbit multi-view ray intersection; independent stem heights",
            metric_coordinates="approximate local landmarks, not authoritative XZ or measured Y",
            unresolved=len(samples) - assigned,
        ),
    )


class PlantMapTracker(FlowerTracker):
    """Physical scope IDs survive image-track loss and camera re-entry."""

    def __init__(self, view, tracks, pose, heading, *, ground_y=0.0):
        super().__init__()
        self.view, self.pose, self.heading = view, np.asarray(pose), heading
        self.ground_y = ground_y
        self.tracks = {track.id: track for track in tracks}
        self.images = LocalFlowerTracker()
        self.links = {}
        self.flow_only = set()
        self.identity_valid = True
        self.identity_reason = None

    def reset_view(self):
        super().reset_view()
        self.images.reset_view()
        self.links.clear()
        self.flow_only.clear()

    def projected_box(self, key):
        return self.view.project_stem(
            self.tracks[key].world - self.pose,
            self.tracks[key].elevation - self.ground_y,
            self.heading,
            self.tracks[key].box,
        )

    def update(
        self, boxes, pose, frame=None, *, heading=None, stable=True, ground_y=None
    ):
        if pose is not None:
            self.pose = np.asarray(pose[:2], dtype=float)
        if ground_y is not None:
            self.ground_y = ground_y
        if heading is None:
            self.flow_only = set()
            return []
        self.heading = heading
        self.frame += 1
        images = self.images.update(boxes, None, frame, heading=heading)
        if not stable:
            self.flow_only = set()
            return []
        landmarks = list(self.tracks.values())
        cost = np.full((len(images), len(landmarks) + len(images)), 10.0)
        predictions = [self.projected_box(p.id) for p in landmarks]
        for i, image in enumerate(images):
            errors = [
                float("inf")
                if box is None
                else math.hypot(box.cx - image.box.cx, box.y1 - image.box.y1)
                / max(40.0, image.box.height * 0.5)
                for box in predictions
            ]
            distances = sorted(errors)
            ambiguous = len(distances) > 1 and distances[1] - distances[0] < 0.35
            for j, plant in enumerate(landmarks):
                error = errors[j]
                continuous = self.links.get(image.id) == plant.id
                # Image continuity cannot overrule a clear neighbouring stem.
                # The avatar can hide a plant during a turn and leave another
                # box at a similar screen location.
                if distances and error > distances[0] + 0.5:
                    continue
                if ambiguous and not continuous:
                    continue
                prediction = predictions[j]
                if prediction is None:
                    continue
                separation = min(
                    (
                        math.hypot(prediction.cx - other.cx, prediction.y1 - other.y1)
                        / max(40.0, image.box.height * 0.5)
                        for k, other in enumerate(predictions)
                        if k != j and other is not None
                    ),
                    default=float("inf"),
                )
                # Uncertainty is relative to competing stems. Camera collision
                # may change its orbit radius at close range; an isolated
                # continuation must not be discarded by a fixed pixel gate.
                if error < max(2.0, separation * 0.5) or continuous:
                    cost[i, j] = min(9.0, error) - (3.0 if continuous else 0.0)
        self.flow_only = set()
        visible = []
        if not images:
            return visible
        rows, cols = linear_sum_assignment(cost)
        for i, j in zip(rows, cols):
            if j >= len(landmarks) or cost[i, j] >= 10.0:
                continue
            image, plant = images[i], landmarks[j]
            # A flow-only box cannot establish a new physical identity.
            if (
                image.id in self.images.flow_only
                and self.links.get(image.id) != plant.id
            ):
                continue
            self.links[image.id] = plant.id
            plant.box, plant.seen = image.box, self.frame
            plant.hits += 1
            if image.id in self.images.flow_only:
                self.flow_only.add(plant.id)
            visible.append(plant)
        return visible
