"""CUDA flower detection and local visual tracking; no scoring or game input."""
from dataclasses import dataclass
from mygi.world.heading import angle_delta
import math
import os
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

@dataclass(frozen=True)
class FlowerBox:
    x0: float
    y0: float
    x1: float
    y1: float
    confidence: float

    @property
    def height(self):
        return self.y1-self.y0

    @property
    def cx(self):
        return (self.x0+self.x1)/2


class FlowerDetector:
    """DT's single-class YOLO11n, exported once; coordinates are 1920x1080."""

    def __init__(self, model: Path, confidence=.25, nms_iou=.45):
        if 'CUDAExecutionProvider' not in ort.get_available_providers():
            raise RuntimeError('Flower detection requires onnxruntime-gpu and CUDA')
        # cuDNN loads additional engine DLLs lazily. Register the installed
        # package's bin directory as well as preloading the top-level runtime.
        cudnn_bin = Path(ort.__file__).resolve().parent.parent/'nvidia/cudnn/bin'
        self.dll_directory = os.add_dll_directory(str(cudnn_bin))
        os.environ['PATH'] = str(cudnn_bin)+os.pathsep+os.environ.get('PATH','')
        ort.preload_dlls(directory='')
        options = ort.SessionOptions()
        options.intra_op_num_threads = 6
        self.session = ort.InferenceSession(str(model), options,
            providers=[('CUDAExecutionProvider', {'device_id': 0, 'cudnn_conv_algo_search': 'HEURISTIC'})])
        if self.session.get_providers()[0] != 'CUDAExecutionProvider':
            raise RuntimeError('CUDA initialization failed; CPU fallback is not permitted')
        self.session.disable_fallback()
        self.input = self.session.get_inputs()[0].name
        self.confidence = confidence
        self.nms_iou = nms_iou

    def warmup(self):
        self(np.zeros((1080,1920,3),np.uint8))

    def __call__(self, frame):
        image = cv2.resize(frame, (1920, 1080))
        image = cv2.copyMakeBorder(image, 4, 4, 0, 0, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        tensor = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)/255
        rows = self.session.run(None, {self.input: tensor})[0][0].T
        rows = rows[rows[:, 4] >= self.confidence]
        if not len(rows):
            return []
        boxes = rows[:, :4].copy()
        boxes[:, 0] -= boxes[:, 2]/2
        boxes[:, 1] -= boxes[:, 3]/2+4
        keep = cv2.dnn.NMSBoxes(boxes.tolist(), rows[:, 4].tolist(), self.confidence, self.nms_iou)
        result = []
        for index in np.asarray(keep).ravel():
            x, y, width, height = boxes[index]
            # Match DT's detector contract: return model detections anywhere in
            # the frame. A HUD-sized rectangle can also contain a real flower.
            result.append(FlowerBox(float(x), float(y), float(x+width), float(y+height), float(rows[index, 4])))
        return sorted(result, key=lambda b: -b.height)


FOCAL = 1920/(2*math.tan(math.radians(73/2)))
CAMERA_REAR = 3.
HEIGHT_DEPTH = 850.  # Relative-depth prior only, not calibrated metres.


def bearing_interval(box, camera_turn):
    """Bound yaw response between an orbit-centred close target and distant terrain.

    The camera orbits behind the character. A nearby flower therefore shifts
    less on screen than a distant background under the same minimap yaw change.
    """
    before = math.degrees(math.atan2(box.cx-960, FOCAL))
    return tuple(sorted((before, before-camera_turn)))


def association_cost(previous, box, camera_turn):
    if not .4 <= box.height/previous.height <= 2.5:
        return float('inf')
    low,high = bearing_interval(previous,camera_turn)
    observed = math.degrees(math.atan2(box.cx-960,FOCAL))
    return max(low-observed,observed-high,0.)+2*abs(math.log(box.height/previous.height))


def camera_ray(pose, box):
    x, z, heading = pose
    h = math.radians(heading)
    origin = np.array([x-CAMERA_REAR*math.cos(h), z+CAMERA_REAR*math.sin(h)])
    theta = h+math.atan2(box.cx-960, FOCAL)
    return origin, np.array([math.cos(theta), -math.sin(theta)])


def approximate_world(pose, box):
    origin, direction = camera_ray(pose, box)
    depth = HEIGHT_DEPTH/max(12, box.height)
    return origin+direction*depth/math.cos(math.atan2(box.cx-960, FOCAL))


def targets_region(track, pose, target, radius):
    """A detection may guide this goal only if its camera ray crosses its region.

    Box height is not calibrated distance. Use the known map goal and camera
    orbit instead of treating the largest visible plant as the intended goal.
    """
    origin, ray = camera_ray(pose, track.box)
    dx, dz = target['x']-origin[0], target['z']-origin[1]
    along = dx*ray[0]+dz*ray[1]
    across = abs(dx*ray[1]-dz*ray[0])
    return along >= 0 and across <= radius


@dataclass
class PlantTrack:
    id: int
    world: np.ndarray | None
    box: FlowerBox
    hits: int = 1
    seen: int = 0
    done: bool = False


class FlowerTracker:
    """Local visual associations; handled tracks are excluded from selection.

    Box association helps choose a fresh visual target. It is not a requirement
    to prove global physical plant identity or centimetre-level positioning.
    """

    def __init__(self):
        self.tracks = {}
        self.frame = 0
        self.previous_gray = None
        self.previous_heading = None

    def reset_view(self):
        self.previous_gray = None
        self.previous_heading = None
        # A teleport breaks image continuity even when screen boxes coincide.
        # Preserve handled/world records, but do not reuse local geometry.
        for track in self.tracks.values():
            track.seen = -1

    def mark_done(self, track):
        self.tracks[track.id].done = True

    def update(self, boxes, pose, frame=None, *, heading=None):
        self.frame += 1
        gray = None if frame is None else cv2.cvtColor(cv2.resize(frame,(1920,1080)),cv2.COLOR_BGR2GRAY)
        predicted = {}
        if gray is not None and self.previous_gray is not None:
            for track in self.tracks.values():
                if track.seen != self.frame-1:
                    continue
                mask = np.zeros_like(gray)
                b = track.box
                cv2.rectangle(mask,(max(0,round(b.x0)),max(0,round(b.y0))),
                              (min(1919,round(b.x1)),min(1079,round(b.y1))),255,-1)
                points = cv2.goodFeaturesToTrack(self.previous_gray,24,.03,4,mask=mask)
                if points is None or len(points) < 4:
                    continue
                moved,valid,errors = cv2.calcOpticalFlowPyrLK(self.previous_gray,gray,points,None,
                    winSize=(41,41),maxLevel=4)
                if moved is None or valid is None or errors is None:
                    continue
                valid = (valid.ravel()>0)&(errors.ravel()<18)
                if valid.sum() >= 4:
                    flow = np.median((moved-points)[valid],axis=0).ravel()
                    predicted[track.id] = np.array([b.cx,(b.y0+b.y1)/2])+flow
        projections = [approximate_world(pose, box) if pose is not None else None for box in boxes]
        pairs = []
        turn = angle_delta(heading,self.previous_heading) if heading is not None and self.previous_heading is not None else 0.
        for i, (box, world) in enumerate(zip(boxes, projections)):
            for track in self.tracks.values():
                # Local geometry is also an association signal when a flower
                # has too little texture for optical flow. Do this before IDs
                # are allocated, so pursuit cannot silently fork its identity.
                if track.seen == self.frame-1:
                    cost = association_cost(track.box,box,turn)
                    if cost < 12:
                        pairs.append((cost/12,i,track.id))
                if track.id in predicted:
                    center = np.array([box.cx,(box.y0+box.y1)/2])
                    error = np.linalg.norm(center-predicted[track.id])/max(60,box.height*.6)
                    if error < 1:
                        pairs.append((float(error)-1,i,track.id))
                if pose is None or world is None or track.world is None:
                    continue
                origin, ray = camera_ray(pose, box)
                delta = track.world-origin
                projected = math.degrees(math.atan2(-delta[1], delta[0]))
                observed = math.degrees(math.atan2(-ray[1], ray[0]))
                angular = abs(angle_delta(projected, observed))
                distance = float(np.linalg.norm(world-track.world))
                gate = max(3.5, .4*float(np.linalg.norm(delta)))
                if angular < 16 and distance < gate:
                    pairs.append((angular/12+distance/gate, i, track.id))
        assigned, used = {}, set()
        for _, i, track_id in sorted(pairs):
            if i not in assigned and track_id not in used:
                assigned[i] = track_id
                used.add(track_id)
        visible = []
        for i, (box, world) in enumerate(zip(boxes, projections)):
            if i in assigned:
                track = self.tracks[assigned[i]]
                track.hits += 1
                if not track.done and world is not None:
                    track.world = world if track.world is None else .8*track.world+.2*world
            else:
                track = PlantTrack(len(self.tracks)+1, world, box)
                self.tracks[track.id] = track
            track.box, track.seen = box, self.frame
            visible.append(track)
        self.previous_gray = gray
        self.previous_heading = heading
        return visible

    def eligible(self, track):
        return not track.done

    def choose(self, visible):
        # Detector confidence is the only score cutoff. Identity/geometry do
        # not silently impose a second, uncalibrated confidence threshold.
        candidates = [t for t in visible if self.eligible(t)]
        # Clipped edge detections must not steal selection from fully visible
        # flowers. This is also the selection rule used by DT's collection loop.
        central = [t for t in candidates if 192 < t.box.cx < 1728]
        return min(central or candidates,
                   key=lambda t: (-t.box.height, abs(t.box.cx-960)), default=None)

    def follow(self, visible, previous_box, camera_turn=0., previous_id=None):
        """Keep one visual bearing across frames, regardless of bookkeeping IDs."""
        # update() has already matched local image features. Preserve that
        # association before using the less precise camera-rotation prediction.
        candidates = [t for t in visible if self.eligible(t) and
                      .4 <= t.box.height/previous_box.height <= 2.5]
        tracked = next((t for t in candidates if t.id == previous_id),None)
        if tracked is not None:
            return tracked
        def cost(track):
            return association_cost(previous_box,track.box,camera_turn)
        match = min(candidates, key=cost, default=None)
        return match if match is not None and cost(match) < 12 else None
