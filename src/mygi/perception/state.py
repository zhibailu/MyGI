"""Visual algorithms adapt their evidence to the shared character contract."""
from time import perf_counter
import tomllib

from mygi.state.types import ActorState, Progress, StateCapabilities
from .stamina import StaminaReader
from .motion import WallFlow


class VisualStateProvider:
    requires_frame = True

    def __init__(self, vision, position, motion, stamina):
        self.vision,self.position,self.motion=vision,position,motion
        self.stamina = stamina
        self.flow = WallFlow()

    def sample(self, frame):
        heading = self.vision.measure_heading(frame.image)
        x = z = None
        reason = 'gameplay_unavailable'
        gameplay = heading.hud_score >= .8
        if gameplay:
            try:
                position = self.position.measure(frame.image)
                x,z,reason=position.x,position.z,position.reason
            except ValueError as error:
                reason=str(error)
        motion=self.motion.measure(frame.image)
        stamina=self.stamina.measure(frame.image) if gameplay else None
        flow=self.flow.measure(frame.image,frame.captured)
        progress=None if flow is None else Progress(flow['moving'],flow['seconds'],
            pixels=flow['pixels'],features=flow['features'])
        return ActorState(frame.sequence,frame.captured,perf_counter(),x,z,
            heading.camera_compass_degrees,reason,heading.reason,motion.candidate,gameplay,
            stamina=stamina.stamina if stamina else None,
            stamina_reason=stamina.reason if stamina else 'gameplay_unavailable',
            progress=progress,frame=frame.sequence)

    def reset(self):
        self.position.prior=None
        self.flow=WallFlow()

    def close(self):
        pass


def visual_capabilities(resources):
    return StateCapabilities(gliding=(resources/'hud/gliding.png').is_file())


def visual_provider(settings):
    from .vision import MinimapVision
    from .localization import SurfacePosition
    from .motion import MotionObserver
    vision=MinimapVision(settings.resources/'vision/paimon.png')
    scale=tomllib.loads((settings.project/'config/stamina-visual.toml').read_text(encoding='utf-8'))
    return VisualStateProvider(vision,SurfacePosition(settings.map_features,vision),
                               MotionObserver(settings.resources/'hud'),
                               StaminaReader(**scale))
