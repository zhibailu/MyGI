"""Small CPU PaddleOCR adapter for obtained-item evidence, using local BGI models."""
from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


@dataclass(frozen=True)
class TextLine:
    text: str
    confidence: float
    box: tuple[int, int, int, int]


class ReceiptOCR:
    def __init__(self, assets: Path):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        root = assets/'Rec/V4/PP-OCRv4_mobile_rec_infer'
        self.rec = ort.InferenceSession(str(root/'slim.onnx'), options, providers=['CPUExecutionProvider'])
        self.det = ort.InferenceSession(str(assets/'Det/V4/PP-OCRv4_mobile_det_infer/slim.onnx'), options,
                                       providers=['CPUExecutionProvider'])
        dictionary = (root/'inference.yml').read_text(encoding='utf-8').split('  character_dict:\n', 1)[1]
        chars = []
        for line in dictionary.splitlines():
            if not line.startswith('  - '):
                break
            value = line[4:]
            if value.startswith("'") and value.endswith("'"):
                value = value[1:-1].replace("''", "'")
            elif value.startswith('"'):
                value = json.loads(value)
            chars.append(value)
        self.chars = ['', *chars, ' ']
        if len(self.chars) != 6625:
            raise ValueError('Unexpected OCR dictionary')

    def recognize(self, image: np.ndarray) -> tuple[str, float]:
        h, w = image.shape[:2]
        width = max(32, min(2048, round(w*48/h)))
        resized = cv2.resize(image, (width, 48)).astype(np.float32)/127.5-1
        padded = np.zeros((48, max(320, (width+31)//32*32), 3), np.float32)
        padded[:, :width] = resized
        prediction = self.rec.run(None, {'x': padded.transpose(2, 0, 1)[None]})[0][0]
        indices, scores = prediction.argmax(1), prediction.max(1)
        kept = [i for i, value in enumerate(indices) if value != 0 and (i == 0 or value != indices[i-1])]
        return ''.join(self.chars[indices[i]] for i in kept), float(np.mean(scores[kept])) if kept else 0.

    def lines(self, image: np.ndarray) -> list[TextLine]:
        h, w = image.shape[:2]
        scale = min(1., 640/max(h, w))
        dw, dh = max(32, round(w*scale/32)*32), max(32, round(h*scale/32)*32)
        data = cv2.resize(image, (dw, dh)).astype(np.float32)/255
        data = (data-np.array([.485, .456, .406], np.float32))/np.array([.229, .224, .225], np.float32)
        probability = self.det.run(None, {'x': data.transpose(2, 0, 1)[None]})[0][0, 0]
        contours, _ = cv2.findContours(np.uint8(probability > .3)*255, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        result = []
        ph, pw = probability.shape
        for contour in contours:
            x, y, bw, bh = cv2.boundingRect(contour)
            if bw < 5 or bh < 3 or float(probability[y:y+bh, x:x+bw].mean()) < .45:
                continue
            margin = bh*.55
            left, top = max(0, int((x-margin)*w/pw)), max(0, int((y-margin)*h/ph))
            right, bottom = min(w, int((x+bw+margin)*w/pw)), min(h, int((y+bh+margin)*h/ph))
            text, score = self.recognize(image[top:bottom, left:right])
            if text:
                result.append(TextLine(text, score, (left, top, right, bottom)))
        return sorted(result, key=lambda line: line.box[1])

    def receipt(self, frame: np.ndarray) -> list[TextLine]:
        normalized = cv2.resize(frame, (1920, 1080))
        return self.lines(normalized[240:850, 20:580])
