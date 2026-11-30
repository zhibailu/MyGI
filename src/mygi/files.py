"""UTF-8 JSON commits and encoded image files; no experiment dependencies."""
import json
from pathlib import Path
from time import perf_counter, sleep
from urllib.parse import quote

import cv2
import numpy as np


def artifact_id(identifier):
    """Keep namespaced target IDs distinct and valid in Windows filenames."""
    return quote(str(identifier), safe="")


def write_json(path: Path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    until = perf_counter()+1
    while True:
        try:
            temporary.replace(path)
            break
        except PermissionError as error:
            # Windows readers can briefly deny replacement while opening the
            # old snapshot. Retry that operation only; preserve atomic commit.
            if getattr(error,'winerror',None) not in (5,32,33) or perf_counter() >= until:
                raise
            sleep(.02)


def write_image(path: Path, image: np.ndarray):
    ok, data = cv2.imencode('.png', image)
    if not ok:
        raise RuntimeError(f'Image encoding failed: {path}')
    data.tofile(path)


def publish_directory(staging: Path, destination: Path):
    """Publish a completed sibling directory; tolerate Windows sharing violations."""
    if staging.resolve().parent != destination.resolve().parent:
        raise ValueError('Directory publication must stay within the same parent')
    until=perf_counter()+3.
    while True:
        try:
            staging.rename(destination)
            return
        except PermissionError as error:
            if getattr(error,'winerror',None) not in (5,32,33) or perf_counter()>=until:
                raise
            sleep(.05)
