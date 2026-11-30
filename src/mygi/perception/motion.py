"""Explicit HUD evidence. Missing prompts have no implied ground semantics."""
from dataclasses import dataclass, asdict
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np



@dataclass(frozen=True)
class MotionEvidence:
    candidate: str
    x_score: float
    space_score: float
    x_location: tuple[int,int]
    space_location: tuple[int,int]
    elapsed_ms: float

    def as_dict(self):
        return asdict(self)


class MotionObserver:
    def __init__(self, assets: Path):
        self.templates = {name:cv2.imread(str(assets/f'key_{name}.png'),0) for name in ('x','space')}
        glide = assets/'gliding.png'
        self.gliding_template = cv2.imread(str(glide), 0) if glide.is_file() else None
        if any(t is None for t in self.templates.values()):
            raise FileNotFoundError('Run assets preparation before motion experiments')

    def measure(self, frame: np.ndarray) -> MotionEvidence:
        start = perf_counter()
        image = cv2.resize(frame,(1920,1080))
        roi = cv2.cvtColor(image[900:1080,1400:1920],cv2.COLOR_BGR2GRAY)
        matches = {}
        for name,template in self.templates.items():
            _,score,_,point = cv2.minMaxLoc(cv2.matchTemplate(roi,template,cv2.TM_CCOEFF_NORMED))
            matches[name] = (float(score),point)
        x,a = matches['x']; space,b = matches['space']
        pair = x>=.8 and space>=.8 and abs(a[1]-b[1])<=8 and 40<=b[0]-a[0]<=160
        candidate = 'climbing' if pair else 'unknown'
        if not pair and self.gliding_template is not None:
            template = self.gliding_template
            if template.shape[0] <= roi.shape[0] and template.shape[1] <= roi.shape[1]:
                score = cv2.minMaxLoc(cv2.matchTemplate(roi,template,cv2.TM_CCOEFF_NORMED))[1]
                if score >= .85:
                    candidate = 'gliding'
        return MotionEvidence(candidate,x,space,a,b,(perf_counter()-start)*1000)


class WallFlow:
    """Background image motion supports progress/stall evidence, never metric Y."""
    def __init__(self):
        self.previous = None
        self.captured = None

    def measure(self, image, captured):
        gray=cv2.cvtColor(cv2.resize(image,(640,360)),cv2.COLOR_BGR2GRAY)
        if self.previous is None:
            self.previous,self.captured=gray,captured
            return None
        if captured-self.captured<.3:
            return None
        mask=np.zeros_like(gray)
        mask[80:285,90:510]=255  # party HUD begins around x=520
        mask[100:300,220:420]=0  # avatar, hair, hands and cloth are not translation
        points=cv2.goodFeaturesToTrack(self.previous,160,.005,8,mask=mask)
        result=None
        if points is not None and len(points)>=12:
            moved,status,_=cv2.calcOpticalFlowPyrLK(self.previous,gray,points,None)
            back,back_status,_=cv2.calcOpticalFlowPyrLK(gray,self.previous,moved,None)
            valid=(status.ravel()>0)&(back_status.ravel()>0)&(
                np.linalg.norm(back-points,axis=2).ravel()<1.5)
            flow=(moved-points)[valid,0]
            if len(flow)>=12:
                pixels=float(np.percentile(np.linalg.norm(flow,axis=1),60))
                result=dict(features=len(flow),pixels=pixels,
                            moving=pixels>.7,seconds=captured-self.captured)
        self.previous,self.captured=gray,captured
        return result
