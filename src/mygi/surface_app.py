"""Inspect a frozen source-surface graph; no game session is started."""
import json
import numpy as np
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, FiniteFloat, ConfigDict, Field
from mygi.config import load_settings
from mygi.world_api import world_router
from mygi.navigation.surface.catalog import SurfaceCatalog
from mygi.navigation.surface.query import route
from mygi.world.runtime_data import RuntimeRegions
from mygi.navigation.surface.policy import CostPolicy

class MovementPreference(BaseModel):
    model_config=ConfigDict(extra='forbid')
    factor:FiniteFloat=Field(default=1.,ge=0)
    enabled:bool=True

class LocalPreference(BaseModel):
    model_config=ConfigDict(extra='forbid')
    minimum:tuple[FiniteFloat,FiniteFloat,FiniteFloat]
    maximum:tuple[FiniteFloat,FiniteFloat,FiniteFloat]
    movements:dict[str,MovementPreference]

class PolicyRequest(BaseModel):
    model_config=ConfigDict(extra='forbid')
    movements:dict[str,MovementPreference]=Field(default_factory=dict)
    connections:dict[str,MovementPreference]=Field(default_factory=dict)
    regions:list[LocalPreference]=Field(default_factory=list)

class Query(BaseModel):
    start:tuple[FiniteFloat,FiniteFloat,FiniteFloat]
    goal:tuple[FiniteFloat,FiniteFloat,FiniteFloat]
    policy:PolicyRequest|None=None

def create_app(settings=None):
    """Assemble one independent offline application from explicit project paths."""
    settings=load_settings() if settings is None else settings
    catalog=SurfaceCatalog(settings);rng=np.random.default_rng()
    app=FastAPI(title='Surface preprocessing demo')
    regions=RuntimeRegions(catalog.runtime_directory,catalog.package)
    app.include_router(world_router(regions))

    @app.exception_handler(ValueError)
    async def invalid(request,error):
        return JSONResponse({'detail':str(error)},status_code=400)

    @app.exception_handler(FileNotFoundError)
    async def missing(request,error):
        return JSONResponse({'detail':str(error)},status_code=404)

    @app.get('/')
    def home():return FileResponse(settings.frontend/'surface-demo.html')

    def describe(entry):
        index=regions.index('mondstadt')
        portals=index['portals']
        center=np.asarray(entry.meta['bounds']).mean(axis=0)
        nearest=min(portals,key=lambda p:np.linalg.norm(np.asarray(p['xyz'])[[0,2]]-center[[0,2]])) if portals else {}
        landmark=' / '.join([*nearest.get('areas',()),nearest.get('name','传送点')])
        audit=entry.directory/'audit.json'
        return dict(entry.meta,title=f"蒙德 · {entry.meta['selection']} · 邻近 {landmark}",
                    audit=json.loads(audit.read_text(encoding='utf-8'))['summary'] if audit.is_file() else None)

    @app.get('/api/surface/graphs')
    def graphs():
        return dict(default=catalog.entry().meta['identity'],graphs=[describe(entry) for entry in catalog.entries()])

    @app.get('/api/surface/info')
    def info(graph_id:str|None=None):
        return describe(catalog.entry(graph_id))

    @app.get('/api/surface/random')
    def random_pair(graph_id:str|None=None):
        with catalog.open(graph_id) as (graph,scene,area):
            ids=rng.choice(graph.ground_ids,2,replace=False,p=area)
            return dict(start=graph.points[ids[0]].tolist(),goal=graph.points[ids[1]].tolist(),sampling='all standing surface area; no component filter')

    @app.get('/api/surface/example')
    def example(graph_id:str|None=None):
        directory=catalog.entry(graph_id).directory
        air_demo=directory/'air-demo.json'
        if air_demo.is_file():
            inputs=json.loads(air_demo.read_text(encoding='utf-8'))['input']
            return dict(inputs,sampling='demonstration from user-picked endpoints; all actions compete')
        audit=directory/'audit.json'
        if not audit.is_file():return random_pair(graph_id)
        rows=[r for r in json.loads(audit.read_text(encoding='utf-8'))['queries'] if r['status']=='complete']
        if not rows:return random_pair(graph_id)
        result=max(rows,key=lambda r:sum(a['seconds'] for a in r['actions'] if a['mode']=='climb'))
        return dict(start=result['start'],goal=result['goal'],sampling='demonstration from audited random inputs')

    @app.post('/api/surface/route')
    def query(q:Query,graph_id:str|None=None):
        with catalog.open(graph_id) as (graph,scene,area):
            policy=None if q.policy is None else CostPolicy.from_document(q.policy.model_dump())
            view=None if policy is None else catalog.costs(graph,policy)
            return route(graph,scene,q.start,q.goal,view=view)

    app.mount('/',StaticFiles(directory=settings.frontend,html=True),name='frontend')
    return app
