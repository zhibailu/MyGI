"""Observed climbing phases and their wall-relative input commands."""
import numpy as np

from .model import PHASES, validate, control_runs, control_turns_observable
from .feedback import WallFeedback
from dataclasses import replace


class ClimbProgress:
    """Observed phase progression; time alone cannot complete a phase."""
    def __init__(self, segment, *, position_tolerance=1.5):
        validate(segment)
        self.segment, self.phase = segment, 'attach'
        self.runs = control_runs(segment.phases[1])
        self.run = 0
        self.position_tolerance = position_tolerance
        # XZ alone cannot locate a turn after a purely vertical ascent. Reject
        # before any input instead of substituting an elapsed-time altitude.
        if not control_turns_observable(segment.phases[1], position_tolerance):
            raise ValueError('Wall control turn requires observable XZ progress beyond localization uncertainty')
        self._feedback()

    def _feedback(self):
        phase = self.segment.phases[1]
        if self.runs:
            start, end, keys = self.runs[self.run]
            phase = replace(phase,points=phase.points[start:end+1],normals=phase.normals[start:end+1],
                            keys=keys,inputs=())
        self.feedback = WallFeedback(phase)

    def observe(self, motion, near_landing, actual_xz=None, *, attachment_jump=False):
        previous = self.phase
        if self.phase == 'attach' and motion == 'climbing':
            self.phase = 'ascend'
        elif self.phase == 'attach' and attachment_jump and near_landing and actual_xz is not None:
            # A low ledge can be cleared by the attachment jump without a
            # sampled climbing HUD. Crossing the destination plane is only a
            # stop candidate; stationary view and destination topology verify it.
            points = np.asarray(self.segment.points)[:, [0, 2]]
            direction = points[-1]-points[0]
            if np.linalg.norm(direction) > self.position_tolerance and (np.asarray(actual_xz)-points[-1]) @ direction >= 0:
                self.phase = 'mantle'
        elif self.phase == 'ascend' and motion not in ('climbing', 'gliding'):
            self.phase = 'mantle'
        elif self.phase == 'mantle' and motion == 'climbing':
            self.phase = 'ascend'
        if self.phase == 'ascend' and actual_xz is not None and self.run < len(self.runs)-1:
            start, end, _ = self.runs[self.run]
            points = np.asarray(self.segment.phases[1].points)[:, [0, 2]]
            direction = points[end]-points[start]
            progress = float((np.asarray(actual_xz)-points[start]) @ direction/np.linalg.norm(direction))
            if (progress >= np.linalg.norm(direction) and
                    np.linalg.norm(np.asarray(actual_xz)-points[end]) <= self.position_tolerance):
                self.run += 1
                self._feedback()
                return True
        return previous != self.phase

    @property
    def attaching(self):
        return self.phase == 'attach'

    @property
    def attachment_direction(self):
        """Face into the contact plane even if noisy XZ crosses its anchor."""
        return -np.asarray(self.segment.phases[1].normals[0])

    @property
    def landing_candidate(self):
        return self.phase == 'mantle'

    @property
    def corridor(self):
        # Attachment includes the jump: HUD contact can lag behind movement
        # along the wall. Its envelope is the whole planned action, not the
        # foot anchor alone. This does not advance the observed phase.
        if self.phase == 'attach':
            return self.segment.points
        # Mantling is an observed candidate, not inferred altitude or success.
        index = PHASES.index(self.phase)
        if self.phase == 'ascend' and self.runs:
            start, end, _ = self.runs[self.run]
            return self.segment.phases[1].points[start:end+1]
        return self.segment.phases[index].points

    @property
    def keys(self):
        if self.phase == 'ascend' and self.runs:
            return self.runs[self.run][2]
        return self.segment.phases[PHASES.index(self.phase)].keys
