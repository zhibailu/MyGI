"""Execute the exact server-owned itinerary that the user previewed."""
from dataclasses import dataclass, asdict
from contextlib import ExitStack
from math import hypot, isfinite
from time import perf_counter

from mygi.config import Settings
from mygi.movement.walking import GroundWalker, WalkingSettings
from mygi.movement.traversal import TraversalController
from mygi.navigation.ground import GroundNavigator, GroundRoute
from mygi.navigation.planner import RoutePlan
from mygi.movement.capabilities import validate_execution
from mygi.movement.resources import MotionProfile, route_budgets
from mygi.movement.observability import perception_blockers
from mygi.state.types import StateCapabilities
from mygi.world.scenes import SceneRepository


@dataclass(frozen=True)
class NavigateRequest:
    plan: RoutePlan
    max_seconds: float | None = None
    verify_scene: bool = False


class NavigateTask:
    def __init__(self, settings: Settings, scenes: SceneRepository, capabilities=StateCapabilities()):
        self.settings, self.scenes = settings, scenes
        self.capabilities = capabilities

    def validate(self, request: NavigateRequest):
        plan = request.plan
        if plan.field_trial and not request.verify_scene:
            raise ValueError('Field trial requires explicit scene verification execution')
        scene = self.scenes.get(plan.scene.id)
        if asdict(scene) != asdict(plan.scene):
            raise ValueError('Scene changed since preview; replan before execution')
        if plan.segment_scenes:
            if len(plan.segment_scenes)!=len(plan.route.segments):
                raise ValueError('Every regional action requires its previewed map binding')
            for bound in {s.id:s for s in plan.segment_scenes}.values():
                if asdict(self.scenes.get(bound.id))!=asdict(bound):
                    raise ValueError('Regional map changed since preview: '+bound.id)
                self.scenes.verify_navigation(bound.id)
        if plan.origin is None or tuple(plan.origin.landing) != tuple(plan.requested_start):
            raise ValueError('Task route must start at its explicit teleport landing')
        if scene.execution_blockers and not request.verify_scene:
            raise ValueError('Scene not executable: '+'; '.join(scene.execution_blockers))
        if request.max_seconds is not None and (not isfinite(request.max_seconds) or request.max_seconds <= 0):
            raise ValueError('Invalid navigation duration')
        profile = MotionProfile.load(self.settings.project, field_trial=True) if plan.field_trial else MotionProfile.load(self.settings.project)
        budgets, blockers = route_budgets(plan.route, profile)
        blockers = (*blockers, *perception_blockers(plan.route, self.capabilities))
        if blockers or (not request.verify_scene and not plan.route.execution_accepted):
            raise ValueError('Itinerary is not executable: '+'; '.join((*plan.execution_blockers, *blockers)))
        if profile != plan.motion_profile or budgets != plan.budgets:
            raise ValueError('Motion bounds changed since preview; replan before execution')
        for segment in plan.route.segments:
            validate_execution(segment)
        for previous, following in zip(plan.route.segments, plan.route.segments[1:]):
            if sum((a-b)**2 for a,b in zip(previous.points[-1], following.points[0])) > .01:
                raise ValueError('Previewed action itinerary is discontinuous')
        required = sum(b.max_seconds for b in budgets if b)
        if request.max_seconds is not None and required >= request.max_seconds:
            raise ValueError('Run duration cannot cover the previewed action budgets')
        self.scenes.verify_navigation(scene.id)
        return scene

    def execute(self, request: NavigateRequest, session, record):
        scene = self.validate(request)
        if asdict(scene) != record.manifest['configuration']['scene']:
            raise ValueError('Scene identity changed after this run was created')
        plan = request.plan
        record.event('execution_plan', **plan.document())
        if request.verify_scene:
            record.event('scene_verification', unresolved=scene.execution_blockers,
                         acceptance='local field verification; does not certify the whole scene')
        with ExitStack() as navigation:
            nav = navigation.enter_context(self.scenes.navigator(scene.id))
            active_scene=scene.id
            walker = GroundWalker(session.observations, session.keyboard, session.mouse,
                                  session.guard, record, WalkingSettings(
                                      observation_max_age=self.settings.observation_max_age,
                                      movement_lease=self.settings.movement_lease,
                                      max_seconds=request.max_seconds or float('inf')))
            first = walker.fresh(perf_counter()+.1)
            start = plan.route.segments[0].points[0]
            if hypot(first.x-start[0], first.z-start[2]) > 1.5:
                raise RuntimeError('Player moved since route preview; replan from observed position')
            selected = perf_counter()
            try:
                session.keyboard.press('1')
                session.observations.closed.wait(.08)
            finally:
                session.keyboard.release('1')
                record.event('input_segment', start=selected, end=perf_counter(), keys=['1'], reason='select_actor')
            deadline = perf_counter()+request.max_seconds if request.max_seconds is not None else float('inf')
            support = start
            for index, segment in enumerate(plan.route.segments):
                session.guard()
                bound=plan.segment_scenes[index] if plan.segment_scenes else scene
                if bound.id!=active_scene:
                    if asdict(self.scenes.get(bound.id))!=asdict(bound):
                        raise ValueError('Regional map changed during execution: '+bound.id)
                    navigation.close()
                    nav=navigation.enter_context(self.scenes.navigator(bound.id))
                    active_scene=bound.id
                    record.event('navigation_map_changed',scene_id=bound.id,index=index)
                record.event('action_started', plan_id=plan.id, index=index, mode=segment.mode,
                             points=segment.points, budget=asdict(plan.budgets[index]) if plan.budgets[index] else None)
                if perf_counter() >= deadline:
                    raise TimeoutError('Navigation run exceeded its duration')
                if segment.mode == 'walk':
                    walker.settings = WalkingSettings(observation_max_age=self.settings.observation_max_age,
                        movement_lease=self.settings.movement_lease, max_seconds=deadline-perf_counter())
                    route = GroundRoute('complete', segment.points, 0., segment.length,
                                        len(segment.corners) <= 2, corners=segment.corners)
                    support = walker.walk(nav, segment.points[-1], segment.points[0][1], route=route, support=support)
                else:
                    traversal = TraversalController(session, nav, record, self.settings, plan.motion_profile)
                    support = traversal.execute(segment, plan.budgets[index], deadline)
                record.event('action_completed', plan_id=plan.id, index=index, mode=segment.mode)
            final = walker.fresh(perf_counter()+.25, require_heading=False)
            goal = plan.route.segments[-1].points[-1]
            estimate = nav.follow_ground(support, [final.x, final.z], grounded=True,
                                         max_distance=4., max_residual=1.5)
            if (hypot(final.x-goal[0], final.z-goal[2]) > 1.5 or
                    estimate.xyz is None or abs(estimate.xyz[1]-goal[1]) > 1. or
                    final.y is not None and abs(final.y-goal[1]) > 1.):
                raise RuntimeError('Final arrival lacks an unambiguous matching model floor')
            record.event('navigation_completed', plan_id=plan.id, actual_xz=[final.x, final.z],
                         frame=final.frame, model_ground_xyz=list(estimate.xyz),
                         y_measured=final.y_measured, measured_y=final.y, visual_acceptance_required=True)
