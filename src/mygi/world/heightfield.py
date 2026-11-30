"""Client TerrainData base surfaces in Unity world XYZ (not avatar altitude).

Locate the height section structurally: a square short array followed by two
quadtree float arrays, dimensions and scale. No asset-specific byte offsets.
Only exact base-world names are accepted; quest variants require explicit state.
"""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import struct

import numpy as np


@dataclass(frozen=True)
class HeightTile:
    name: str
    tile: tuple[int, int]
    scale: tuple[float, float, float]
    heights: np.ndarray  # x-major, verified against seams and world anchors
    source: Path
    offset: int
    sha256: str
    replica_offsets: tuple[int, ...] = ()
    replica_max_delta: float = 0.

    @property
    def span(self) -> tuple[float, float]:
        return ((self.heights.shape[0]-1)*self.scale[0],
                (self.heights.shape[1]-1)*self.scale[2])

    def ground_y(self, x: float, z: float) -> float:
        """Bilinear base terrain height. Does not include props, bridges or holes."""
        if not math.isfinite(x) or not math.isfinite(z):
            raise ValueError('Nonfinite coordinates')
        u = (x-self.tile[0]*self.span[0])/self.scale[0]
        v = (z-self.tile[1]*self.span[1])/self.scale[2]
        n, m = self.heights.shape
        if not (0 <= u <= n-1 and 0 <= v <= m-1):
            raise ValueError('Outside tile')
        i, j = min(int(u), n-2), min(int(v), m-2)
        a, b = u-i, v-j
        h = self.heights
        return float((1-a)*(1-b)*h[i,j]+a*(1-b)*h[i+1,j]
                     +(1-a)*b*h[i,j+1]+a*b*h[i+1,j+1])


def parse_tile(path: Path) -> HeightTile:
    raw = path.read_bytes()
    if len(raw) < 4:
        raise ValueError('Truncated TerrainData')
    length, = struct.unpack_from('<i', raw)
    if not 0 < length <= 512 or length+4 > len(raw):
        raise ValueError('Invalid TerrainData name')
    name = raw[4:4+length].decode('utf-8')
    match = re.fullmatch(r'BigWorldTerrain_(-?\d+)_(-?\d+)\.bin', name)
    if not match:
        raise ValueError(f'Not a base Teyvat terrain: {name}')
    candidates = []
    for side in (33, 65, 129, 257, 513, 1025, 2049):
        marker = struct.pack('<i', side*side)
        offset = raw.find(marker)
        while offset >= 0:
            try:
                if offset % 4:
                    raise ValueError('Unaligned height section')
                cursor = (offset+4+side*side*2+3) & ~3
                # Unity stores quadtree errors and min/max patch pairs.
                error_count, = struct.unpack_from('<i', raw, cursor)
                if not 0 < error_count < side*side:
                    raise ValueError('Invalid error array')
                error_start = cursor+4
                cursor += 4+error_count*4
                pair_count, = struct.unpack_from('<i', raw, cursor)
                if pair_count != error_count*2:
                    raise ValueError('Invalid patch array')
                pair_start = cursor+4
                cursor += 4+pair_count*4
                width, height, thickness, levels, sx, sy, sz = struct.unpack_from('<iifi3f', raw, cursor)
                if width != side or height != side or not 0 <= levels <= 10:
                    raise ValueError('Invalid height dimensions')
                if error_count != (4**(levels+1)-1)//3:
                    raise ValueError('Invalid quadtree depth')
                if not all(math.isfinite(v) and v > 0 for v in (sx, sy, sz)):
                    raise ValueError('Invalid scale')
                if not math.isfinite(thickness):
                    raise ValueError('Invalid thickness')
                errors = np.frombuffer(raw, '<f4', error_count, error_start)
                pairs = np.frombuffer(raw, '<f4', pair_count, pair_start).reshape(-1,2)
                if not np.isfinite(errors).all() or not np.isfinite(pairs).all() or np.any(pairs[:,0] > pairs[:,1]):
                    raise ValueError('Invalid patch bounds')
                samples = np.frombuffer(raw, '<i2', side*side, offset+4)
                if np.any(samples < 0):
                    raise ValueError('Unsupported negative height encoding')
                heights = samples.reshape(side,side).astype(np.float64)*(sy/32767.)
                heights.flags.writeable = False
                candidates.append(HeightTile(name, tuple(map(int,match.groups())),
                    (sx,sy,sz), heights, path, offset, hashlib.sha256(raw).hexdigest()))
            except (ValueError, struct.error):
                pass
            offset = raw.find(marker, offset+1)
    if not candidates:
        raise ValueError(f'{name}: no valid height section')
    candidates.sort(key=lambda c:c.offset)
    primary = candidates[0]
    # Some assets include a second quantized copy, differing by one short unit.
    # Accept only verified replicas, never choose among distinct surface layers.
    max_delta = 0.
    for replica in candidates[1:]:
        if replica.scale != primary.scale or replica.heights.shape != primary.heights.shape:
            raise ValueError(f'{name}: ambiguous height sections')
        delta = float(np.max(np.abs(replica.heights-primary.heights)))
        if delta > primary.scale[1]/32767.+1e-9:
            raise ValueError(f'{name}: distinct height sections ({delta})')
        max_delta = max(max_delta,delta)
    return HeightTile(primary.name, primary.tile, primary.scale, primary.heights,
                      path, primary.offset, primary.sha256,
                      tuple(c.offset for c in candidates[1:]), max_delta)


class HeightAtlas:
    def __init__(self, tiles: list[HeightTile]):
        self.tiles = {}
        for tile in tiles:
            if tile.tile in self.tiles:
                raise ValueError(f'Duplicate base terrain {tile.tile}')
            self.tiles[tile.tile] = tile
        spans = {tile.span for tile in tiles}
        if len(spans) != 1:
            raise ValueError(f'Expected consistent tile spans: {spans}')
        self.span = spans.pop()

    @classmethod
    def from_exports(cls, directories: list[Path]):
        tiles = []
        for directory in directories:
            index = json.loads((directory/'index.json').read_text(encoding='utf-8-sig'))
            for cab in index['files']:
                for obj in cab['objects']:
                    if obj['type'] != 'TerrainData':
                        continue
                    path = directory/cab['fileName']/f"{obj['id']}.raw"
                    raw = path.read_bytes()
                    length, = struct.unpack_from('<i',raw)
                    name = raw[4:4+length].decode('utf-8')
                    if re.fullmatch(r'BigWorldTerrain_-?\d+_-?\d+\.bin',name):
                        tiles.append(parse_tile(path))
        return cls(tiles)

    def ground_y(self, x: float, z: float) -> float:
        if not math.isfinite(x) or not math.isfinite(z):
            raise ValueError('Nonfinite coordinates')
        key = (math.floor(x/self.span[0]),math.floor(z/self.span[1]))
        if key not in self.tiles:
            raise KeyError(f'No base terrain for tile {key}')
        return self.tiles[key].ground_y(x,z)

    def save(self, directory: Path, evidence: dict) -> None:
        directory.mkdir(parents=True,exist_ok=False)
        metadata = []
        arrays = {}
        for i,tile in enumerate(self.tiles.values()):
            key = f'tile_{i}'
            arrays[key] = tile.heights
            metadata.append(dict(key=key,name=tile.name,tile=tile.tile,scale=tile.scale,
                source=str(tile.source.resolve()),sha256=tile.sha256,offset=tile.offset,
                replica_offsets=tile.replica_offsets,replica_max_delta=tile.replica_max_delta))
        np.savez_compressed(directory/'heightfields.npz',**arrays)
        (directory/'index.json').write_text(json.dumps(dict(
            frame='Unity Teyvat world XYZ; Y up; base terrain only',
            axis='x-major',origin='tile index * 1024; Y origin zero',
            tiles=metadata,evidence=evidence),indent=2),encoding='utf-8')

    @classmethod
    def load(cls,directory: Path):
        metadata = json.loads((directory/'index.json').read_text(encoding='utf-8'))
        tiles = []
        with np.load(directory/'heightfields.npz',allow_pickle=False) as arrays:
            for entry in metadata['tiles']:
                h = arrays[entry['key']]
                h.flags.writeable = False
                tiles.append(HeightTile(entry['name'],tuple(entry['tile']),tuple(entry['scale']),
                    h,Path(entry['source']),entry['offset'],entry['sha256'],
                    tuple(entry['replica_offsets']),entry['replica_max_delta']))
        return cls(tiles)

    def seams(self) -> list[dict]:
        seams = []
        for (x,z), tile in self.tiles.items():
            for axis, key in (('x',(x+1,z)),('z',(x,z+1))):
                other = self.tiles.get(key)
                if other is None:
                    continue
                a,b = ((tile.heights[-1,:],other.heights[0,:]) if axis=='x'
                       else (tile.heights[:,-1],other.heights[:,0]))
                delta = np.abs(a-b)
                seams.append(dict(a=tile.name,b=other.name,axis=axis,
                    median=float(np.median(delta)),maximum=float(delta.max())))
        return seams

    def region(self, bounds):
        """Original base terrain grid as upward-facing world triangles.

        Preserve native resolution and missing tiles; never interpolate across
        absent assets. This layer supplies base ground, not architecture/props.
        """
        from mygi.world.geometry import GeometryRegion
        parts=list(self.region_parts(bounds))
        offsets=np.cumsum([0,*[len(part.vertices) for part in parts]])
        return GeometryRegion(np.concatenate([part.vertices for part in parts]) if parts else np.empty((0,3)),
            np.concatenate([part.faces+offset for part,offset in zip(parts,offsets)]) if parts else np.empty((0,3),dtype=int),
            np.asarray(bounds,dtype=float).copy(),'base_terrain',
            tuple(source for part in parts for source in part.sources),'base_world_terrain')

    def region_parts(self, bounds):
        """Keep each native TerrainData identity through collision assembly."""
        from mygi.world.geometry import GeometryRegion
        bounds = np.asarray(bounds,dtype=float)
        if bounds.shape!=(2,3) or not np.isfinite(bounds).all() or np.any(bounds[1]<=bounds[0]):
            raise ValueError('Expected finite, increasing XYZ region bounds')
        for tile in self.tiles.values():
            origin = np.array(tile.tile)*np.array(tile.span)
            low = np.maximum(np.floor((bounds[0,[0,2]]-origin)/np.array(tile.scale)[[0,2]]).astype(int),0)
            high = np.minimum(np.ceil((bounds[1,[0,2]]-origin)/np.array(tile.scale)[[0,2]]).astype(int),np.array(tile.heights.shape)-1)
            if np.any(high<=low):
                continue
            x,z = np.meshgrid(np.arange(low[0],high[0]+1),np.arange(low[1],high[1]+1),indexing='ij')
            v = np.column_stack([origin[0]+x.ravel()*tile.scale[0],
                tile.heights[x,z].ravel(),origin[1]+z.ravel()*tile.scale[2]])
            ids = np.arange(x.size).reshape(x.shape)
            a,b,c,d = ids[:-1,:-1].ravel(),ids[1:,:-1].ravel(),ids[:-1,1:].ravel(),ids[1:,1:].ravel()
            f = np.concatenate([np.column_stack([a,c,b]),np.column_stack([b,c,d])])
            triangles = v[f]
            selected = np.all((triangles.max(axis=1)>=bounds[0])&(triangles.min(axis=1)<=bounds[1]),axis=1)
            if not selected.any():
                continue
            yield GeometryRegion(v,f[selected],bounds.copy(),'base_terrain',
                (tile.name+' sha256:'+tile.sha256,),'base_world_terrain')
