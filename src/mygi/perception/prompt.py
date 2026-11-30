"""Selected Windwheel F prompt and optional real-pickup receipt recognition."""
from pathlib import Path
import re
import cv2
import numpy as np
from mygi.perception.ocr import ReceiptOCR

FLOWER = "\u98ce\u8f66\u83ca"


class PromptFinder:
    def __init__(self, ocr: ReceiptOCR, template: Path | None = None, *, target_name=FLOWER):
        self.ocr = ocr
        self.target_name = target_name
        self.templates = None
        if template is not None:
            raw = cv2.imdecode(np.fromfile(template,np.uint8),cv2.IMREAD_COLOR)
            self.templates = tuple(cv2.resize(crop,None,fx=.75,fy=.75) for crop in
                                   (raw[16:92,96:387],raw[32:77,8:61]))

    def labels(self, frame):
        """Observed item-label rectangles, including their illustrated icons."""
        if self.templates is None:
            return []
        normalized = cv2.resize(frame, (1920, 1080))
        template = self.templates[0]
        scores = cv2.matchTemplate(normalized[300:900,950:1650],template,cv2.TM_CCOEFF_NORMED)
        labels = []
        for _ in range(8):
            _,score,_,(x,y) = cv2.minMaxLoc(scores)
            if score < .8:
                break
            labels.append(dict(x=950+x,y=300+y,width=template.shape[1],height=template.shape[0],score=score))
            cv2.rectangle(scores,(max(0,x-60),max(0,y-30)),(x+60,y+30),-1,-1)
        return labels

    def find(self, frame: np.ndarray) -> dict | None:
        normalized = cv2.resize(frame, (1920, 1080))
        if self.templates is not None and self.target_name == FLOWER:
            _, badge = self.templates
            for label in self.labels(normalized):
                x,y,score = label['x'],label['y'],label['score']
                left,top = x-66,y+12
                region = normalized[top-6:top+badge.shape[0]+6,left-6:left+badge.shape[1]+6]
                _,badge_score,_,_ = cv2.minMaxLoc(cv2.matchTemplate(region,badge,cv2.TM_CCOEFF_NORMED))
                if badge_score >= .85:
                    return {'text':FLOWER,'score':score,'badge_score':badge_score,
                            'x':x,'y':y,'backend':'text-and-selected-F-templates'}
            return None
        left, top = 900, 350
        lines = self.ocr.lines(normalized[top:850, left:1550])
        flowers = [line for line in lines if line.text.strip() == self.target_name and line.confidence >= .9]
        badges = [line for line in lines if line.text.strip() == 'F' and line.confidence >= .9]
        for flower in flowers:
            x0, y0, x1, y1 = flower.box
            if self.templates is not None:
                # The F glyph is tiny; OCR can omit it while reading the item perfectly.
                # Its shared selected-key badge is stable across material names.
                badge=self.templates[1]
                left=max(0,x0-180); right=max(0,x0-20)
                top=max(0,y0-18); bottom=min(500,y1+18)
                region=normalized[350+top:350+bottom,900+left:900+right]
                if region.shape[0]>=badge.shape[0] and region.shape[1]>=badge.shape[1]:
                    _,score,_,_=cv2.minMaxLoc(cv2.matchTemplate(region,badge,cv2.TM_CCOEFF_NORMED))
                    if score>=.85:
                        return {'text':flower.text,'score':flower.confidence,'badge_score':score,
                                'x':900+x0,'y':350+y0,'backend':'item-OCR-and-selected-F-template'}
            for badge in badges:
                bx0, by0, bx1, by1 = badge.box
                if (0 <= x0-bx1 <= 180 and
                        abs((y0+y1-by0-by1)/2) <= max(y1-y0, by1-by0)*.6):
                    return {'text': flower.text, 'score': flower.confidence,
                            'badge_score': badge.confidence, 'x': left+x0, 'y': top+y0}
        return None


def receipt_quantity(lines) -> int | None:
    for line in lines:
        if FLOWER in line.text and line.confidence >= .8:
            suffix = line.text.split(FLOWER, 1)[1]
            match = re.search(r'[xX\u00d7*]?\s*(\d+)', suffix)
            return int(match[1]) if match else 1  # A single fresh item-name receipt proves at least one.
    return None
