"""Known surface movement time from the audited conditional world speeds.

Switches and descent-attack duration have no complete calibration here. Their
unknown flags remain on graph edges; these formulas cover only known movement.
"""
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np


@dataclass(frozen=True)
class MotionTiming:
    speeds: dict[str, float]

    @classmethod
    def load(cls, source: Path):
        facts=json.loads(source.read_text(encoding='utf-8'))
        speeds={row['mode']:row.get('conditional_world_mps') for row in facts['modes']}
        for mode in ('run','climb_up','climb_down','climb_side'):
            if not np.isfinite(speeds[mode]) or speeds[mode]<=0:
                raise ValueError('Positive audited world speed required: '+mode)
        return cls(speeds)

    def climb(self, rise, side):
        # Existing axis-by-axis approximation, not calibrated diagonal timing.
        speed=np.where(np.asarray(rise)>=0,self.speeds['climb_up'],self.speeds['climb_down'])
        return np.abs(rise)/speed+side/self.speeds['climb_side']

    def handoff(self, delta):
        return (np.maximum(delta[:,:,1],0).sum(1)/self.speeds['climb_up']+
                np.maximum(-delta[:,:,1],0).sum(1)/self.speeds['climb_down']+
                np.linalg.norm(delta[:,:,[0,2]],axis=2).sum(1)/self.speeds['run'])
