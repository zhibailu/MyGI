"""Typed state samples for consumer contract tests."""
from mygi.state.types import ActorState, Progress, Stamina


def state(*, frame=1, captured=10., completed=None, sequence=None, **fields):
    defaults=dict(x=0.,z=0.,heading=0.,position_reason=None,heading_reason=None,
                  motion='unknown',gameplay=True)
    defaults.update(fields)
    return ActorState(sequence=frame if sequence is None else sequence,frame=frame,
                      captured=captured,completed=captured if completed is None else completed,**defaults)
