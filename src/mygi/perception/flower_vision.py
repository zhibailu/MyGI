"""DT CUDA detections at native and half scale, in one screen coordinate frame."""
import cv2
import numpy as np

from mygi.perception.flowers import FlowerBox, FlowerDetector
from mygi.perception.prompt import PromptFinder


def merge_scales(native, reduced, nms_iou):
    """One detection per overlapping plant, including nested scale proposals.

    IoU alone misses a large, low-score box surrounding a tighter box. Only
    nearly contained head proposals receive this extra suppression;
    neighbouring plants with partial overlap remain distinct.
    """
    proposals = [(b,0) for b in native]+[(b,1) for b in reduced]
    # The model can return both a whole stem and a tight flower-head box.
    # IoU is necessarily low in that case, even within the SAME scale. A head
    # almost wholly contained in a taller plant is not a second physical stem.
    def contained_head(box, outer):
        area=(box.x1-box.x0)*box.height
        overlap=(max(0.,min(box.x1,outer.x1)-max(box.x0,outer.x0))*
                 max(0.,min(box.y1,outer.y1)-max(box.y0,outer.y0)))
        return (area>0 and outer.height>1.35*box.height and
                outer.x1-outer.x0>.85*(box.x1-box.x0) and overlap/area>.98)
    proposals = [(b,scale) for b,scale in proposals
                 if not any(other is not b and contained_head(b,other) for other,_ in proposals)]
    candidates = sorted(proposals,
                        key=lambda item: -item[0].confidence)
    kept = []
    for box, scale in candidates:
        area = max(0., box.x1-box.x0)*max(0., box.height)
        if area <= 0:
            continue
        duplicate = False
        for other, other_scale in kept:
            overlap = (max(0., min(box.x1,other.x1)-max(box.x0,other.x0))*
                       max(0., min(box.y1,other.y1)-max(box.y0,other.y0)))
            other_area = (other.x1-other.x0)*other.height
            nested = (scale != other_scale and overlap/min(area,other_area) >= .8 and
                      abs(box.cx-other.cx) <= .25*max(box.x1-box.x0,other.x1-other.x0) and
                      abs(box.y0+box.y1-other.y0-other.y1)/2 <= .35*max(box.height,other.height))
            if overlap/(area+other_area-overlap) > nms_iou or nested:
                duplicate = True
                break
        if not duplicate:
            kept.append((box,scale))
    return sorted((b for b,_ in kept),key=lambda b:-b.height)


class MultiScaleFlowerDetector(FlowerDetector):
    scales = (1., .5)

    def __init__(self, model_path, *args, **kwargs):
        super().__init__(model_path, *args, **kwargs)
        self.labels = PromptFinder(None, model_path.parent.parent/'prompt_windwheel.png')

    def __call__(self, frame):
        image=cv2.resize(frame,(1920,1080))
        # An item-list illustration is not a scene plant. Mask only observed
        # template labels before detection; do not reject an arbitrary screen
        # rectangle that might contain a real flower when no UI is present.
        for label in self.labels.labels(image):
            x,y=label['x'],label['y']
            image[y:y+label['height'],x:x+label['width']]=114
        native=super().__call__(image)
        canvas=np.full_like(image,114)
        canvas[270:810,480:1440]=cv2.resize(image,(960,540))
        reduced=[FlowerBox((b.x0-480)*2,(b.y0-270)*2,
                    (b.x1-480)*2,(b.y1-270)*2,b.confidence)
                 for b in super().__call__(canvas)]
        return merge_scales(native,reduced,self.nms_iou)
