"""Travel to a data-owned landmark through the shared capture/input session."""
from dataclasses import dataclass
from time import perf_counter

from mygi.world.landmarks import load_teleports


@dataclass(frozen=True)
class TravelRequest:
    portal_id: int


class TravelTask:
    def __init__(self, settings):
        self.settings = settings

    def validate(self, request):
        if self.settings.ocr_assets is None:
            raise ValueError('Map travel needs local OCR assets')
        return next((p for p in load_teleports(self.settings.data/'teleports.json')
                     if p.id == request.portal_id), None) or self.missing(request.portal_id)

    @staticmethod
    def missing(portal_id):
        raise ValueError(f'Unknown teleport landmark: {portal_id}')

    def execute(self, request, session, record):
        portal = self.validate(request)
        observations = session.observations

        def capture():
            deadline = perf_counter()+3.
            while perf_counter() < deadline:
                session.guard()
                observations.check_capture()
                frame = observations.frame
                if frame is not None and perf_counter()-frame.captured < self.settings.observation_max_age:
                    return frame.image
                observations.closed.wait(.03)
            raise TimeoutError('Map travel did not receive a fresh shared frame')

        travel = session.map_travel(capture)
        if travel.travel(portal) is None:
            raise RuntimeError('Teleport was not verified')
        # The gameplay matcher must discard its old city/region search hint.
        observations.relocated()
