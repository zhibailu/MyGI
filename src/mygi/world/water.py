"""Client MonoWaterTile masks, not water guessed from render color or altitude."""
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
import struct

import numpy as np

from mygi.world.geometry import GeometryRegion, SurfaceExclusion


@dataclass(frozen=True)
class WaterTile:
    name: str
    origin: tuple[float,float]
    masks: np.ndarray  # z-major, one bit per table water level, native 1-unit cells
    levels: np.ndarray
    source: str
    secondary_masks: np.ndarray | None = field(default=None, repr=False)
    secondary_levels: np.ndarray | None = field(default=None, repr=False)

    def height_at(self, x, z):
        col, row = int(np.floor(x-self.origin[0])), int(np.floor(z-self.origin[1]))
        if not (0 <= row < 128 and 0 <= col < 128):
            return None
        mask = int(self.masks[row, col])
        heights = [height for bit, height in enumerate(self.levels) if mask & (1 << bit)]
        return float(max(heights)) if heights else None

    def heights_at(self, points):
        """Primary-table heights for XZ rows; NaN explicitly denotes dry/outside."""
        points=np.asarray(points,float).reshape(-1,2)
        cells=np.floor(points-np.asarray(self.origin)).astype(np.int64)
        inside=np.all((cells>=0)&(cells<128),axis=1)
        masks=np.zeros(len(points),self.masks.dtype)
        masks[inside]=self.masks[cells[inside,1],cells[inside,0]]
        result=np.full(len(points),np.nan)
        for bit,height in enumerate(self.levels):
            active=(masks&(1<<bit))!=0
            result[active]=np.fmax(result[active],height)
        return result

    def region(self, bounds):
        """Actual water cells as swimming support, retaining dry holes and banks."""
        bounds = np.asarray(bounds, dtype=float)
        vertices, faces = [], []
        for row, col in zip(*np.nonzero(self.masks)):
            x, z = self.origin[0]+col, self.origin[1]+row
            y = self.height_at(x, z)
            if (x+1 <= bounds[0,0] or x >= bounds[1,0] or
                    z+1 <= bounds[0,2] or z >= bounds[1,2] or
                    not bounds[0,1] <= y <= bounds[1,1]):
                continue
            x0, x1 = max(x,bounds[0,0]), min(x+1,bounds[1,0])
            z0, z1 = max(z,bounds[0,2]), min(z+1,bounds[1,2])
            offset = len(vertices)
            vertices.extend(((x0,y,z0),(x0,y,z1),(x1,y,z0),(x1,y,z1)))
            faces.extend(((offset,offset+1,offset+2),(offset+2,offset+1,offset+3)))
        return GeometryRegion(np.asarray(vertices).reshape(-1,3),
            np.asarray(faces,dtype=int).reshape(-1,3),bounds.copy(),
            'water_surface',(self.name+' '+self.source,),'constant_group')

    @classmethod
    def load(cls, name, path):
        raw = path.read_bytes()
        # MonoBehaviour prefix, bounds, and two complete water tables. Each
        # table uses sparse grid keys or a dense 128x128 grid of level bitmasks.
        if len(raw)<84 or struct.unpack_from('<i',raw,28)[0]!=0:
            raise ValueError('Unsupported MonoWaterTile prefix')
        center = np.array(struct.unpack_from('<3f',raw,36))
        extent = np.array(struct.unpack_from('<3f',raw,48))
        if not np.isfinite(center).all() or not np.allclose(extent,[64,250,64]):
            raise ValueError('Unsupported water cell bounds')
        at=60
        tables=[]
        def array(dtype):
            nonlocal at
            if at+4>len(raw):raise ValueError('Truncated water array')
            count,=struct.unpack_from('<i',raw,at)
            size=np.dtype(dtype).itemsize
            if not 0<=count<=16384 or at+4+count*size>len(raw):
                raise ValueError('Invalid water array size')
            data=np.frombuffer(raw,dtype,count,at+4).copy()
            at=(at+4+count*size+3)&~3
            return data
        for _ in range(2):
            buckets,keys,values,next_entries,dense,levels,flags=[array(dt) for dt in
                ('<i4','<i4','<u2','<i4','<u2','<f4','<i4')]
            if len({len(buckets),len(keys),len(values),len(next_entries)})!=1:
                raise ValueError('Sparse water table dimensions disagree')
            if len(dense) not in (0,16384) or (len(dense) and len(keys)):
                raise ValueError('Ambiguous water mask storage')
            if len(levels)>16 or len(flags)!=len(levels) or not np.isfinite(levels).all():
                raise ValueError('Invalid water level table')
            if np.any(levels<center[1]-extent[1]) or np.any(levels>center[1]+extent[1]):
                raise ValueError('Water heights outside serialized bounds')
            grid=dense.copy() if len(dense) else np.zeros(16384,np.uint16)
            if len(keys):
                # Sparse dictionaries have unused zero-valued slots. Their
                # occupied keys use Cantor pairing, not a row-major index.
                active=values!=0
                codes=keys[active].astype(np.int64)
                if np.any(codes<0):raise ValueError('Negative sparse water key')
                diagonal=np.floor((np.sqrt(8*codes+1)-1)/2).astype(np.int64)
                z=codes-diagonal*(diagonal+1)//2
                x=diagonal-z
                if np.any(x<0) or np.any(x>=128) or np.any(z<0) or np.any(z>=128):
                    raise ValueError('Sparse water coordinate outside tile')
                indices=z*128+x
                if len(np.unique(indices))!=len(indices):raise ValueError('Duplicate water coordinates')
                grid[indices]=values[active]
            if np.any(grid.astype(np.uint32)>=(1<<len(levels))):
                raise ValueError('Water mask refers outside height table')
            if at+12>len(raw):raise ValueError('Truncated water table bounds')
            uniform_mask,high,low=struct.unpack_from('<Iff',raw,at);at+=12
            # The trailing bitset supplies tile-wide levels, including tables
            # with no per-cell entries (e.g. the ocean plane). It is not a
            # state enum: real exports combine bits such as 32770.
            if uniform_mask >= (1 << len(levels)):
                raise ValueError('Uniform water mask refers outside height table')
            # Serialized range caches need not equal extrema of every level
            # slot: actual exports retain unsorted/unused entries.
            if not np.isfinite([high,low]).all() or high < low:
                raise ValueError('Invalid cached water height range')
            grid |= np.uint16(uniform_mask)
            tables.append((grid.reshape(128,128).astype(np.uint64),levels.copy()))
        if at!=len(raw):raise ValueError('Unparsed MonoWaterTile data')
        # These are two independently serialized tables, not extra bits in one
        # height table. Only the primary table has water-surface corroboration.
        # The secondary table marks dry ground at the Springvale domain too;
        # retain it without inventing swimming surfaces or flooded volumes.
        return cls(name,tuple((center-extent)[[0,2]]),*tables[0],
                   str(path.resolve())+' sha256:'+hashlib.sha256(raw).hexdigest(),
                   *tables[1])

    def exclusions(self,bounds,vertical_margin=.5):
        """Only surfaces below water are blocked; elevated decks remain usable."""
        bounds=np.asarray(bounds,dtype=float)
        selected=np.full(self.masks.shape,np.nan)
        for bit,height in enumerate(self.levels):
            active=(self.masks&(1<<bit))!=0
            selected[active]=np.fmax(selected[active],height)
        out=[]
        for row,heights in enumerate(selected):
            z=self.origin[1]+row
            if z+1<bounds[0,2] or z>bounds[1,2]:continue
            col=0
            while col<len(heights):
                if not np.isfinite(heights[col]):col+=1;continue
                end=col+1
                while end<len(heights) and heights[end]==heights[col]:end+=1
                x0,x1=self.origin[0]+col,self.origin[0]+end
                if x1>bounds[0,0] and x0<bounds[1,0]:
                    out.append(SurfaceExclusion(((max(x0,bounds[0,0]),bounds[0,1],z),
                        (min(x1,bounds[1,0]),float(heights[col])+vertical_margin,z+1)),
                        'water',self.name+' '+self.source))
                col=end
        return out


def load_water_exports(directories, bounds):
    """Return decoded masks plus explicit unsupported assets, never fill holes."""
    tiles,rejected=[],[]
    bounds=np.asarray(bounds,dtype=float)
    for directory in directories:
        index=json.loads((directory/'index.json').read_text(encoding='utf-8-sig'))
        for cab in index['files']:
            names={o['id']:o['name'] for o in cab['objects'] if o['type']=='GameObject'
                   and re.fullmatch(r'BigWorld_-?\d+_-?\d+_WaterTile_\d+',o['name'])}
            if not names:continue
            for obj in cab['objects']:
                if obj['type']!='MonoBehaviour':continue
                folder=directory/cab['fileName']
                ref=json.loads((folder/f"{obj['id']}.behaviour.json").read_text(encoding='utf-8'))
                name=names.get(ref['gameObject']['m_PathID'])
                if ref['gameObject']['m_FileID']!=0 or name is None:continue
                script=ref['script']
                if script['m_FileID']!=0:raise ValueError('Unresolved water script')
                script_data=json.loads((folder/f"{script['m_PathID']}.script.json").read_text(encoding='utf-8'))
                if script_data['m_ClassName']!='MonoWaterTile':continue
                path=folder/f"{obj['id']}.raw"
                raw=path.read_bytes()
                center=np.array(struct.unpack_from('<3f',raw,36))
                extent=np.array(struct.unpack_from('<3f',raw,48))
                if not np.all((center+extent>=bounds[0])&(center-extent<=bounds[1])):continue
                try:tiles.append(WaterTile.load(name,path))
                except ValueError as error:rejected.append(dict(name=name,reason=str(error),source=str(path),
                    bounds=[(center-extent).tolist(),(center+extent).tolist()]))
    return tiles,rejected
