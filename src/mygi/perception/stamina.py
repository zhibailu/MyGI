"""Fixed HUD arc only: visible fill, translucent empty slot, otherwise full."""
from dataclasses import dataclass

import cv2
import numpy as np

from mygi.state.types import Stamina


@dataclass(frozen=True)
class StaminaReading:
    stamina: Stamina | None
    reason: str

    @property
    def fraction(self):
        return None if self.stamina is None else self.stamina.fraction


class StaminaReader:
    def __init__(self, *, center=(1316.,728.), radius=150., angles=(-28.5,28.5),
                 half_width=3, empty_bgr=(18.,65.,170.), empty_alpha=.4,
                 similarity_threshold=18., maximum=200.):
        self.maximum = maximum
        theta = np.deg2rad(np.arange(angles[0],angles[1]+.125,.25))
        direction = np.stack((np.cos(theta),np.sin(theta)),axis=1)
        # Exactly this fixed pixel band is allowed to contribute to the amount.
        def coordinates(offsets):
            points = np.array(center)+(radius+np.array(offsets)[:,None,None])*direction
            return np.rint(points[:,:,0]).astype(int),np.rint(points[:,:,1]).astype(int)
        self.arc = coordinates(range(-half_width,half_width+1))
        self.environment = coordinates((-half_width-6,half_width+6))
        self.empty_bgr = np.array(empty_bgr)
        self.alpha,self.threshold = empty_alpha,similarity_threshold
        self.unit = maximum/len(theta)

    def measure(self, frame):
        if frame.ndim != 3 or frame.shape[2] != 3 or abs(frame.shape[1]/frame.shape[0]-16/9) > .01:
            return StaminaReading(None,'unsupported_frame')
        height,width = frame.shape[:2]
        # Scale the fixed coordinates, without resizing or examining the rest of the image.
        def sample(coordinates):
            x,y = coordinates
            return frame[np.rint(y*height/1440).astype(int),np.rint(x*width/2560).astype(int)]
        pixels = sample(self.arc)
        hsv = cv2.cvtColor(pixels,cv2.COLOR_BGR2HSV)
        bright = (((hsv[:,:,0] <= 38)|(hsv[:,:,0] >= 165)) &
                  (hsv[:,:,1] >= 130) & (hsv[:,:,2] >= 170))
        filled = np.sum(bright,axis=0) >= 2
        environment = sample(self.environment).astype(float).mean(axis=0)
        mixed = (1-self.alpha)*environment+self.alpha*self.empty_bgr
        observed = pixels.astype(float)
        mixed_error = np.linalg.norm(observed-mixed,axis=2)
        environment_error = np.linalg.norm(observed-environment,axis=2)
        empty = np.sum((mixed_error <= self.threshold) &
                       (mixed_error+6 < environment_error),axis=0) >= 2
        if np.any(filled):
            current = float(np.sum(filled)*self.unit)
            capacity = float(np.sum(filled|empty)*self.unit)
            return StaminaReading(Stamina(current,capacity,min(capacity,3*self.unit)),'visible_fill')
        elif np.sum(empty) >= 3:
            return StaminaReading(Stamina(0.,float(np.sum(empty)*self.unit),self.unit),'visible_empty')
        else:
            return StaminaReading(Stamina(self.maximum,self.maximum,self.unit),'hidden_assumed_full')
