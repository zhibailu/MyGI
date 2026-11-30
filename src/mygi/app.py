"""Composition root for the local application and its shared run manager."""
from contextlib import asynccontextmanager
from dataclasses import asdict
import json
import secrets
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, FiniteFloat, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from mygi.config import Settings, load_settings
from mygi.perception.state import visual_capabilities
from mygi.navigation.planner import Planner
from mygi.navigation.regional import RegionalRouter
from mygi.navigation.preparation import MapPreparation
from mygi.runtime.manager import RunManager
from mygi.records import RunStore
from mygi.tasks.navigate import NavigateRequest
from mygi.tasks.calibrate import CalibrationRequest
from mygi.tasks.travel import TravelRequest
from mygi.tasks.supervise import SupervisedRequest, VisualDecision
from mygi.world.scenes import SceneRepository
from mygi.world_api import world_router

Vec3 = tuple[FiniteFloat, FiniteFloat, FiniteFloat]


class Owner(BaseModel):
    owner: str = Field(min_length=8, max_length=128)


class StartObservation(Owner):
    command: str = Field(min_length=8, max_length=128)
    max_seconds: float = Field(default=300, gt=0, le=600)


class PlanRequest(BaseModel):
    field_trial: bool = False
    portal_id: int | None = None
    scene_id: str
    start: Vec3
    goal: Vec3
    modes: tuple[Literal['walk', 'climb', 'drop', 'glide'], ...] = ('walk', 'climb', 'drop', 'glide')


class RegionalPlanRequest(BaseModel):
    goal: Vec3
    portal_id: int | None = None


class StartCalibration(Owner):
    command: str = Field(min_length=8, max_length=128)
    expected_xz: tuple[FiniteFloat, FiniteFloat]
    expected_heading: FiniteFloat
    seconds: float = Field(default=.7, ge=.2, le=2.)
    purpose: Literal['baseline', 'drop', 'climb'] = 'baseline'


class StartTravel(Owner):
    command: str = Field(min_length=8, max_length=128)
    portal_id: int


class StartNavigation(Owner):
    command: str = Field(min_length=8, max_length=128)
    plan_id: str = Field(min_length=1, max_length=64)
    max_seconds: FiniteFloat | None = Field(default=None, gt=0)
    verify_scene: bool = False


class StartSupervision(Owner):
    command: str = Field(min_length=8, max_length=128)
    expected_xz: tuple[FiniteFloat, FiniteFloat]
    expected_heading: FiniteFloat
    objective: str = Field(min_length=1, max_length=300)
    max_seconds: float = Field(default=120, ge=1, le=180)
    max_displacement: float = Field(default=12, ge=1, le=100)


class SupervisedDecision(Owner):
    run_id: str
    action: Literal['forward', 'sprint', 'pause', 'camera', 'jump', 'dash', 'reached', 'not_reached']
    frame: int = Field(ge=1)
    note: str = Field(min_length=1, max_length=500)
    dx: int = Field(default=0, ge=-600, le=600)
    dy: int = Field(default=0, ge=-400, le=400)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()
    scenes = SceneRepository(settings)
    world_browser = scenes.regions
    capabilities = visual_capabilities(settings.resources)
    planner = Planner(settings, scenes, capabilities)
    regional_router = RegionalRouter(settings, world_browser, planner)
    preparation = MapPreparation(settings, planner, regional_router)
    manager = RunManager(settings, scenes, capabilities=capabilities)
    store = RunStore(settings.runs, legacy_roots=(settings.runs.parent/'runs',))
    token = secrets.token_urlsafe(32)

    @asynccontextmanager
    async def lifespan(app):
        yield
        preparation.close()
        regional_router.close()
        manager.close()

    app = FastAPI(title="MyGI", lifespan=lifespan)
    app.state.manager, app.state.scenes, app.state.planner = manager, scenes, planner
    app.state.preparation = preparation
    app.include_router(world_router(world_browser))
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "[::1]", "testserver"])

    @app.middleware("http")
    async def local_control(request: Request, call_next):
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            origin = request.headers.get("origin")
            if origin and origin != f"{request.url.scheme}://{request.headers.get('host')}":
                return JSONResponse({"detail": "Untrusted request origin"}, status_code=403)
            if not secrets.compare_digest(request.headers.get("x-mygi-token", ""), token):
                return JSONResponse({"detail": "Missing control session token"}, status_code=403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = "frame-ancestors 'none'"
        return response

    @app.exception_handler(ValueError)
    async def invalid(request, error):
        return JSONResponse({"detail": str(error)}, status_code=400)

    @app.exception_handler(FileNotFoundError)
    async def missing(request, error):
        return JSONResponse({"detail": str(error)}, status_code=404)

    @app.get("/api/session")
    def session():
        return JSONResponse(dict(token=token, platform="windows", version="0.1.0"), headers={"Cache-Control": "no-store"})

    @app.post('/api/state/native/access')
    def native_access():
        from mygi.adapters.windows.memory import probe_access,probe_module_access
        return dict(access=probe_access(),modules=probe_module_access())

    @app.post('/api/state/native/fields')
    def native_fields():
        from mygi.adapters.windows.native_state import probe_fields
        try:
            return probe_fields()
        except OSError as error:
            raise HTTPException(409,detail=dict(error=str(error),winerror=error.winerror)) from error

    @app.get("/api/status")
    def status():
        return manager.snapshot()

    @app.get('/api/maps/preparation')
    def preparation_status():
        return preparation.snapshot()

    @app.post('/api/maps/preparation/{operation}')
    def prepare_map(operation: Literal['inventory','decode-sectors','restore-sectors','prepare-world','build-ground','prepare-climbs','prepare-actions','index-region'],
                    scene_id: str | None = None, seconds: FiniteFloat = 60.):
        return preparation.start(operation, scene_id=scene_id, seconds=seconds)

    @app.get("/api/scenes")
    def list_scenes():
        return [asdict(scene) for scene in scenes.list()]

    @app.post('/api/world/{region}/routes')
    def regional_route(region: str,payload: RegionalPlanRequest):
        return regional_router.plan(region,payload.goal,payload.portal_id)

    @app.get("/api/scenarios")
    def scenarios():
        return [json.loads(path.read_text(encoding="utf-8"))
                for path in sorted((settings.project / "scenarios").glob("*.json"))]

    @app.get("/api/scenes/{scene_id}/mesh")
    def mesh(scene_id: str):
        return FileResponse(scenes.mesh(scene_id), media_type="application/octet-stream")

    @app.get("/api/scenes/{scene_id}/navigation-surface")
    def navigation_surface(scene_id: str):
        return FileResponse(scenes.navigation_surface(scene_id), media_type="application/json")

    @app.get('/api/scenes/{scene_id}/holding-surfaces')
    def scene_holding(scene_id: str):
        key=world_browser.scene_key(scene_id)
        if key is None:raise FileNotFoundError('Scene has no stationary surface layer')
        return world_browser.holding_surfaces('mondstadt',key)

    @app.post("/api/routes")
    def route(payload: PlanRequest):
        plan=planner.plan(payload.scene_id, payload.start, payload.goal, payload.modes, portal_id=payload.portal_id, field_trial=payload.field_trial)
        result=plan.document()
        if payload.field_trial:
            try:
                manager.task.validate(NavigateRequest(plan,verify_scene=True))
                result['verification']=dict(ready=True,reason=None)
            except ValueError as error:
                result['verification']=dict(ready=False,reason=str(error))
        return result

    @app.get('/api/scenes/{scene_id}/origins')
    def scene_origins(scene_id: str):
        return scenes.origins(scene_id)

    @app.get("/api/scenes/{scene_id}/document")
    def scene_document(scene_id: str):
        return scenes.document(scene_id)

    @app.get("/api/scenes/{scene_id}/chunks/{chunk_id}")
    def scene_chunk(scene_id: str, chunk_id: str):
        return scenes.chunk_document(scene_id, chunk_id)

    @app.get("/api/scenes/{scene_id}/meshes/{mesh_id}")
    def scene_mesh(scene_id: str, mesh_id: str):
        return FileResponse(scenes.render_mesh(scene_id, mesh_id), media_type="application/octet-stream")

    @app.post("/api/observe")
    def observe(payload: StartObservation):
        return manager.start(payload.owner, payload.command, max_seconds=payload.max_seconds)

    @app.post("/api/navigate")
    def navigate(payload: StartNavigation):
        return manager.start(payload.owner, payload.command, NavigateRequest(
            planner.get(payload.plan_id), payload.max_seconds, payload.verify_scene))

    @app.post('/api/calibrate')
    def calibrate(payload: StartCalibration):
        return manager.start(payload.owner, payload.command, CalibrationRequest(
            payload.expected_xz, payload.expected_heading, payload.seconds, payload.purpose))

    @app.post('/api/travel')
    def travel(payload: StartTravel):
        return manager.start(payload.owner, payload.command, TravelRequest(payload.portal_id))

    @app.post("/api/heartbeat")
    def heartbeat(payload: Owner):
        manager.heartbeat(payload.owner)
        return manager.snapshot()

    @app.post('/api/supervise')
    def supervise(payload: StartSupervision):
        return manager.start(payload.owner, payload.command, SupervisedRequest(
            payload.expected_xz, payload.expected_heading, payload.objective,
            payload.max_seconds, payload.max_displacement))

    @app.get('/api/supervise/{run_id}/frame')
    def supervised_frame(run_id: str):
        frame = manager.supervision_frame(run_id)
        return Response(frame.jpeg, media_type='image/jpeg', headers={
            'Cache-Control': 'no-store', 'X-Frame-Sequence': str(frame.sequence)})

    @app.post('/api/supervise/decision')
    def supervised_decision(payload: SupervisedDecision):
        return manager.decide(payload.owner, payload.run_id, VisualDecision(
            payload.action, payload.frame, payload.note, payload.dx, payload.dy))

    @app.post("/api/stop")
    def stop(payload: Owner):
        return manager.stop(owner=payload.owner)

    @app.get("/api/frame")
    def frame():
        with manager.lock:
            current = manager.session.observations.frame if manager.session else None
        if current is None:
            raise HTTPException(404, "No live frame; start observation first")
        return Response(current.jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store",
                         "X-Frame-Sequence": str(current.sequence), "X-Captured-At": str(current.captured)})

    @app.get("/api/runs")
    def runs():
        return store.list(kinds=('observe', 'navigate', 'travel', 'calibrate', 'supervise'))

    @app.get('/api/records')
    def records():
        return store.list()

    @app.get('/api/records/{record_id}/outputs/{name}')
    def record_output(record_id: str, name: str):
        directory = store.directory(record_id)
        manifest = json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
        filename = manifest.get('outputs', {}).get(name)
        if filename is None: raise HTTPException(404, 'No such output')
        path = (directory/filename).resolve()
        if not path.is_relative_to(directory.resolve()): raise HTTPException(400, 'Invalid output path')
        return FileResponse(path, media_type='application/json')

    @app.get("/api/runs/{run_id}")
    def timeline(run_id: str):
        return dict(events=store.timeline(run_id))

    @app.get("/api/runs/{run_id}/frames/{sequence}")
    def recorded_frame(run_id: str, sequence: int):
        if sequence < 1:
            raise HTTPException(404)
        path = store.directory(run_id) / "frames" / f"{sequence:08d}.jpg"
        if not path.exists():
            raise HTTPException(404)
        return FileResponse(path, media_type="image/jpeg")

    if settings.frontend.exists():
        app.mount("/", StaticFiles(directory=settings.frontend, html=True), name="frontend")
    else:
        @app.get("/")
        def unbuilt():
            return HTMLResponse("<html lang='zh-CN'><title>MyGI</title><body>网页尚未构建；后端接口已就绪。</body></html>", status_code=503)
    return app
