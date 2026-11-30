"""Replay saved frames without opening a game session or sending any input."""
import argparse
from dataclasses import asdict
import hashlib
from pathlib import Path
import tomllib

import cv2

from mygi.config import load_settings
from mygi.perception.stamina import StaminaReader
from mygi.records import RunRecord


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('frames', type=Path)
    args = parser.parse_args()
    settings = load_settings()
    scale = tomllib.loads((settings.project/'config/stamina-visual.toml').read_text(encoding='utf-8'))
    reader = StaminaReader(**scale)
    source = args.frames.resolve()
    paths = sorted(source.glob('*.jpg'))
    if not paths:
        parser.error('No recorded JPEG frames found')
    record = RunRecord(settings.runs, settings.project, 'stamina-replay',
                       dict(source=str(source), scale=scale, sends_input=False))
    try:
        rows = []
        for path in paths:
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError('Unreadable source frame: '+str(path))
            reading = reader.measure(image)
            rows.append(dict(frame=path.stem, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                             **asdict(reading)))
        record.output('readings', rows)
        record.output('review', dict(frames=len(rows),
            visible=sum(row['stamina'] is not None for row in rows),
            unknown=sum(row['stamina'] is None for row in rows),
            unit="fixed HUD arc; hidden assumes 200 stamina points",
            limitations=['No native stamina labels; counts are coverage, not accuracy.',
                         'Live stable yellow depletion sampled to about 25%; shorter bars and red/empty arcs remain synthetic.',
                         'Hidden slot assumes 200 by user policy; this is not native telemetry.',
                         'Endpoint occlusion may resemble a shorter bar; needs live labelled samples.']))
        record.finish('succeeded')
        print(record.path)
    except BaseException as error:
        record.finish('failed', str(error))
        raise


if __name__ == '__main__':
    main()
