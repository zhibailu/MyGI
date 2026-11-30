"""Read-only world HTTP endpoints shared by offline and game applications."""
from fastapi import APIRouter
from fastapi.responses import FileResponse

from mygi.world.files import verified


def world_router(world_browser) -> APIRouter:
    router = APIRouter()

    @router.get('/api/world/regions')
    def world_regions():
        return world_browser.list()

    @router.get('/api/world/{region}')
    def world_index(region: str):
        return world_browser.index(region)

    @router.get('/api/world/{region}/windows/{selection}')
    def regional_window(region: str, selection: str):
        return world_browser.display_window(region, selection)[3]

    @router.get('/api/world/{region}/windows/{selection}/document')
    def regional_document(region: str, selection: str):
        return world_browser.display_window(region, selection)[0]

    @router.get('/api/world/{region}/windows/{selection}/chunks/{chunk}')
    def regional_chunk(region: str, selection: str, chunk: str):
        if chunk != 'window':
            raise FileNotFoundError('Unknown regional window chunk')
        return dict(objects=world_browser.display_window(region, selection)[1])

    @router.get('/api/world/{region}/windows/{selection}/meshes/{mesh_id}')
    def regional_mesh(region: str, selection: str, mesh_id: str):
        entry = world_browser.display_window(region, selection)[2].get(mesh_id)
        if entry is None:
            raise FileNotFoundError('Unknown regional mesh')
        return FileResponse(verified(*entry), media_type='application/octet-stream')

    @router.get('/api/world/{region}/windows/{selection}/navigation-surface')
    def regional_surface(region: str, selection: str):
        return world_browser.navigation_surface(region, selection)

    @router.get('/api/world/{region}/windows/{selection}/holding-surfaces')
    def regional_holding(region: str, selection: str):
        return world_browser.holding_surfaces(region, selection)

    @router.get('/api/world/{region}/windows/{selection}/display')
    @router.get('/api/world/{region}/blocks/{selection}/display')
    def regional_display(region: str, selection: str):
        return world_browser.display_support(region, selection)

    @router.get('/api/world/{region}/windows/{selection}/display-textures/{digest}')
    @router.get('/api/world/{region}/blocks/{selection}/display-textures/{digest}')
    def regional_texture(region: str, selection: str, digest: str):
        return FileResponse(world_browser.display_texture(digest), media_type='image/png')

    @router.get('/api/world/{region}/blocks/{key}/holding-surfaces')
    def block_holding(region: str, key: str):
        return world_browser.holding_surfaces(region, key)

    @router.get('/api/world/{region}/blocks/{key}')
    def world_block(region: str, key: str):
        return world_browser.detail(region, key)

    @router.get('/api/world/{region}/blocks/{key}/document')
    def world_document(region: str, key: str):
        return world_browser.prepared_window(region, key)[0]

    @router.get('/api/world/{region}/blocks/{key}/chunks/{chunk}')
    def world_chunk(region: str, key: str, chunk: str):
        if chunk != 'window':
            raise FileNotFoundError('Unknown window chunk')
        return dict(objects=world_browser.prepared_window(region, key)[1])

    @router.get('/api/world/{region}/blocks/{key}/meshes/{mesh_id}')
    def world_mesh(region: str, key: str, mesh_id: str):
        return FileResponse(world_browser.mesh(region, key, mesh_id), media_type='application/octet-stream')

    @router.get('/api/world/{region}/blocks/{key}/navigation-surface')
    def world_navigation(region: str, key: str):
        return world_browser.navigation_polygons(region, key)

    return router
