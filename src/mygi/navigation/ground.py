"""Model-derived local ground navigation, independent of game input and vision."""
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess

import numpy as np

from mygi.world.geometry import GeometryRegion, TriangleScene

from mygi.config import Settings, load_settings
from .bridge import JsonProcess


def validate_navigation_pair(nav, body):
    """Both radii must represent the same scene and movement assumptions."""
    for key in ('geometry_sha256', 'exclusions_sha256', 'bounds'):
        if nav.metadata[key] != body.metadata[key]:
            raise ValueError('Planning and body mesh geometry disagree')
    if (nav.metadata.get('water_tiles', []) != body.metadata.get('water_tiles', []) or
            nav.metadata.get('water_table_policy') != body.metadata.get('water_table_policy')):
        raise ValueError('Planning and body water surfaces disagree')
    if ({k:v for k,v in nav.metadata['profile'].items() if k!='radius'} !=
            {k:v for k,v in body.metadata['profile'].items() if k!='radius'} or
            body.metadata['profile']['radius'] > nav.metadata['profile']['radius']):
        raise ValueError('Planning and body profiles disagree')


@dataclass(frozen=True)
class AgentShape:
    """World units; experimental locomotion limits, not measured game physics."""
    cellSize: float = .3
    cellHeight: float = .1
    height: float = 1.8
    radius: float = .45
    maxClimb: float = .5
    maxSlope: float = 45.

    def __post_init__(self):
        if not all(math.isfinite(v) and v > 0 for v in asdict(self).values()):
            raise ValueError('Shape values must be positive and finite')
        if self.maxSlope >= 90 or self.cellHeight*3 > self.height:
            raise ValueError('Invalid slope or vertical resolution')


@dataclass(frozen=True)
class GroundRoute:
    status: str
    points: tuple[tuple[float, float, float], ...]
    query_ms: float
    length: float | None = None
    direct_walk: bool | None = None
    boundary_fraction: float | None = None
    boundary_normal: tuple[float, float, float] | None = None
    corners: tuple[tuple[float, float, float], ...] = ()

    @property
    def next_waypoint(self) -> tuple[float, float, float] | None:
        """Next funnel corner from this query's start; re-query after movement.

        Never skip a corner for lookahead distance: that can cut through a wall.
        Portal crossings are retained separately in points for height inspection.
        """
        return self.corners[1] if self.status=='complete' and len(self.corners)>1 else None


def ground_support(body, start, *, vertical_tolerance=3.):
    """Resolve the observed foot without authorizing an unobserved approach."""
    support = body.route(start, start, horizontal_tolerance=.8,
                         vertical_tolerance=vertical_tolerance)
    if support.status != 'complete':
        raise ValueError('Observed start lacks body-mesh support: '+support.status)
    return support.points[0]


def ground_entry(nav, body, start, goal, *, horizontal_tolerance=3., vertical_tolerance=3.):
    """Join an observed start to the planning mesh through the body mesh.

    The .8-unit horizontal allowance covers minimap quantization, not an
    unobserved walk to a convenient surface. Planning-radius erosion may move
    the entrance farther away, but that connector must itself be walkable.
    """
    pose = ground_support(body, start, vertical_tolerance=vertical_tolerance)
    route = nav.route(pose, goal, horizontal_tolerance=horizontal_tolerance,
                      vertical_tolerance=vertical_tolerance)
    if route.status != 'complete':
        raise ValueError('Initial model route: '+route.status)
    connector = body.route(pose, route.points[0], horizontal_tolerance=.2,
                           vertical_tolerance=.5)
    if connector.status != 'complete' or (connector.length > .02 and not connector.direct_walk):
        raise ValueError('Planning-mesh entrance lacks a direct body connector')
    return pose, route


@dataclass(frozen=True)
class SurfaceEstimate:
    status: str
    xyz: tuple[float, float, float] | None
    xz_residual: float | None = None


@dataclass(frozen=True)
class GroundMotionEstimate:
    status: str
    end: tuple[float,float,float] | None
    reachable_fraction: float | None = None
    boundary_normal: tuple[float,float,float] | None = None


def build_region(region: GeometryRegion, output: Path, shape=AgentShape(), *, exclusions=(), allow_snapshot=False, water_tiles=(), settings: Settings | None = None) -> dict:
    """Rasterize actual imported triangles. Unknown variants require a separate build."""
    if region.activation not in ('constant_group','base_world_terrain','assembled_static_world','test_fixture') and not (
            allow_snapshot and region.activation=='explicit_candidate_snapshot'):
        raise ValueError('Choose an explicit active scene before building conditional geometry')
    if len(region.faces)==0:
        raise ValueError('No source triangles in region; unknown space cannot be filled')
    output.mkdir(parents=True,exist_ok=False)
    payload = (struct.pack('<iii',0x314e4947,len(region.vertices),len(region.faces))+
               np.asarray(region.vertices,dtype='<f4').tobytes()+
               np.asarray(region.faces,dtype='<i4').tobytes())
    geometry = output/'input.meshbin'
    geometry.write_bytes(payload)
    request = dict(geometry=str(geometry.resolve()),output=str(output.resolve()),
                   bounds=region.bounds.tolist(),profile=asdict(shape),
                   exclusions=[asdict(e) for e in exclusions])
    (output/'build-request.json').write_text(json.dumps(request,indent=2),encoding='utf-8')
    settings = settings or load_settings()
    result = subprocess.run([str(settings.dotnet),str(settings.nav_probe),'build',str(output/'build-request.json')],
                            capture_output=True,text=True,encoding='utf-8',check=True,timeout=300)
    report = json.loads(result.stdout)
    report.update(frame='Unity Teyvat XYZ; Y up',kind=region.kind,sources=region.sources,
        bounds=region.bounds.tolist(),activation=region.activation,
        geometry_sha256=hashlib.sha256(payload).hexdigest(),
        exclusions_sha256=hashlib.sha256(json.dumps(request['exclusions'],sort_keys=True).encode()).hexdigest(),
        exclusions=request['exclusions'],
        navmesh_sha256=hashlib.sha256((output/'navmesh.bin').read_bytes()).hexdigest() if report['polygons'] else None,
        shape_calibrated_in_game=False,game_verified=False,
        scene_complete=False,offmesh_connections=0,
        algorithm='DotRecast 2026.3.1: solid spans / slope / headroom / ledge / radius erosion / regions / Detour A* + funnel')
    report['water_tiles'] = [dict(name=t.name, source=t.source) for t in water_tiles]
    report['water_table_policy'] = 'primary_surface_only; secondary_table_unclassified'
    (output/'build.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


def build_scene(scene: TriangleScene, bounds, output: Path, shape=AgentShape()) -> dict:
    return build_region(scene.region(bounds),output,shape)


class GroundNavigator:
    """Persistent Detour process: loaded once, explicit start/goal XYZ per query."""
    def __init__(self, directory: Path, *, settings: Settings | None = None):
        settings = settings or load_settings()
        self.directory = directory
        self.metadata = json.loads((directory/'build.json').read_text(encoding='utf-8'))
        digest = hashlib.sha256((directory/'navmesh.bin').read_bytes()).hexdigest()
        if digest!=self.metadata['navmesh_sha256']:
            raise ValueError('Navigation cache hash does not match its source metadata')
        from mygi.world.water import WaterTile
        from mygi.world.provenance import source_path
        self.water = []
        if (self.metadata.get('water_tiles') and self.metadata.get('water_table_policy') !=
                'primary_surface_only; secondary_table_unclassified'):
            raise ValueError('Rebuild navigation: water-table interpretation changed')
        for entry in self.metadata.get('water_tiles', []):
            source, digest = entry['source'].rsplit(' sha256:', 1)
            tile = WaterTile.load(entry['name'], source_path(source, settings))
            if tile.source.rsplit(' sha256:', 1)[1] != digest:
                raise ValueError('Water source changed since navigation build')
            self.water.append(tile)
        self.process = JsonProcess([str(settings.dotnet),str(settings.nav_probe),'serve',str(directory/'navmesh.bin')])
        try:
            ready = self._read()
        except BaseException:
            self.close()
            raise
        if ready!=dict(ready=True):
            self.close()
            raise RuntimeError('Navigation process did not become ready')

    def _read(self):
        return self.process.read()

    def surface_medium(self, xyz):
        """Model support type, not a visual assertion about avatar movement."""
        for tile in self.water:
            height = tile.height_at(xyz[0], xyz[2])
            if height is not None and abs(height-xyz[1]) <= .6:
                return 'swimming'
        return 'walking'

    def topology(self):
        """Actual Detour adjacency; rounded display vertices are not topology."""
        return self.process.request(dict(op='topology'))['polygons']

    def support_layers(self, xz):
        """All modeled floors at XZ, so arrival cannot silently choose a layer."""
        if not hasattr(self, '_support_polygons'):
            self._support_polygons = [np.array(p['vertices'], float) for p in self.topology()]
        heights = []
        xz = np.array(xz, float)
        for polygon in self._support_polygons:
            flat = polygon[:, [0, 2]]
            if np.any(xz < flat.min(axis=0)-.01) or np.any(xz > flat.max(axis=0)+.01):
                continue
            for index in range(1, len(polygon)-1):
                tri = polygon[[0, index, index+1]]
                origin, u, v = tri[0, [0, 2]], tri[1, [0, 2]]-tri[0, [0, 2]], tri[2, [0, 2]]-tri[0, [0, 2]]
                matrix = np.column_stack((u, v))
                if abs(np.linalg.det(matrix)) < 1e-8:
                    continue
                a, b = np.linalg.solve(matrix, xz-origin)
                if a >= -.01 and b >= -.01 and a+b <= 1.01:
                    height = float(tri[0, 1]+a*(tri[1, 1]-tri[0, 1])+b*(tri[2, 1]-tri[0, 1]))
                    if all(abs(height-other) > .5 for other in heights):
                        heights.append(height)
        return sorted(heights)

    def route(self, start, end, *, horizontal_tolerance=1., vertical_tolerance=1.) -> GroundRoute:
        request = dict(start=list(start),end=list(end),horizontalTolerance=horizontal_tolerance,
                       verticalTolerance=vertical_tolerance)
        data = self.process.request(request)
        return self._route_result(data)

    def routes(self, pairs, *, horizontal_tolerance=.25, vertical_tolerance=.4):
        """Batch independent exact corridors in one native exchange; ordered results.

        This amortizes transport, not Detour expansions. No centre-distance
        estimate is substituted for an actual supported corridor.
        """
        requests=[dict(start=list(a),end=list(b),horizontalTolerance=horizontal_tolerance,
                       verticalTolerance=vertical_tolerance) for a,b in pairs]
        if not requests:return ()
        rows=self.process.request(dict(op='routes',routes=requests))['routes']
        if len(rows)!=len(requests):raise ValueError('Incomplete ground route batch')
        return tuple(self._route_result(row) for row in rows)

    @staticmethod
    def _route_result(data):
        return GroundRoute(data['status'],tuple(tuple(p) for p in data['points']),data['queryMs'],
            data.get('length'),data.get('directWalk'),data.get('boundaryFraction'),
            tuple(data['boundaryNormal']) if data.get('boundaryNormal') else None,
            tuple(tuple(p) for p in data.get('corners',[])))

    def follow_ground(self, previous, observed_xz, *, grounded: bool,
                      max_distance=4., max_residual=.75) -> SurfaceEstimate:
        """Continue the known floor using horizontal observations and topology.

        grounded is an external movement-state assertion, not inferred here.
        Climbing/flying/falling must not consume this as measured avatar height.
        """
        if not grounded:
            return SurfaceEstimate('requires_vertical_observation',None)
        request = dict(op='follow',previous=list(previous),observedXZ=list(observed_xz),
                       maxDistance=max_distance,maxResidual=max_residual)
        data = self.process.request(request)
        return SurfaceEstimate(data['status'],tuple(data['xyz']) if data['xyz'] else None,data.get('xzResidual'))

    def predict_forward(self,start,heading,seconds,horizontal_speed,*,grounded):
        """Straight constant horizontal speed on the current connected layer.

        Compass frame matches the controller; missing geometry and avatar
        physics remain model uncertainty, never measured avatar telemetry.
        """
        if not grounded:
            return GroundMotionEstimate('requires_vertical_observation',None)
        request=dict(op='predict',start=list(start),heading=heading,seconds=seconds,
                     horizontalSpeed=horizontal_speed)
        data=self.process.request(request)
        return GroundMotionEstimate(data['status'],tuple(data['end']) if data.get('end') else None,
            data.get('reachableFraction'),tuple(data['boundaryNormal']) if data.get('boundaryNormal') else None)

    def close(self):
        self.process.close()

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()
