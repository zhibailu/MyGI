"""Strictly decode the indexed transform records of legacy world sectors.

Resource keys and activation flags retain their serialized meaning as opaque
values. A decoded placement alone is not a verified collision or active object.
"""
from dataclasses import asdict, dataclass
import hashlib
import math
from pathlib import Path
import re
import struct


class Reader:
    def __init__(self, data):
        self.data, self.at = data, 0

    def uint(self, bits=32):
        value, shift = 0, 0
        while True:
            if self.at >= len(self.data) or shift >= bits:
                raise ValueError('Truncated or oversized scene varint')
            byte = self.data[self.at]
            self.at += 1
            value |= (byte & 127) << shift
            if byte < 128:
                if value >= 1 << bits or (shift and byte == 0):
                    raise ValueError('Noncanonical scene varint')
                return value
            shift += 7

    def scalar(self):
        if self.at+4 > len(self.data):
            raise ValueError('Truncated scene float')
        value = struct.unpack_from('<f', self.data, self.at)[0]
        self.at += 4
        if not math.isfinite(value):
            raise ValueError('Nonfinite scene float')
        return value

    def vector(self):
        mask = self.uint()
        if mask > 7:
            raise ValueError('Unknown vector component mask')
        return tuple(self.scalar() if mask & (1 << axis) else 0. for axis in range(3))


@dataclass(frozen=True)
class SceneInstance:
    group_key: int
    group_index: int
    record_index: int
    byte_offset: int
    fields: int
    reference_flags: int | None
    resource_key64: int | None
    resource_key32: int | None
    scalar: float | None
    position: tuple[float, float, float] | None
    rotation_euler: tuple[float, float, float] | None
    scale: tuple[float, float, float] | None
    instance_key: int | None
    trailing_flags: int | None


def decode(index_path: Path, payload_path: Path):
    index, payload = index_path.read_bytes(), payload_path.read_bytes()
    if len(index) < 36:
        raise ValueError('Truncated SectorBinData header')
    length = struct.unpack_from('<i', index, 28)[0]
    if not 0 < length < 4096 or 32+length > len(index):
        raise ValueError('Invalid sector index name')
    name = index[32:32+length].decode('utf-8', errors='strict')
    if not re.fullmatch(r'BigWorld_-?\d+_-?\d+_Index', name):
        raise ValueError('An explicit base-world sector index is required')
    at = (32+length+3)//4*4
    if at+4 > len(index):
        raise ValueError('Missing sector index count')
    count = struct.unpack_from('<i', index, at)[0]
    if count < 2 or at+4+count*12 != len(index):
        raise ValueError('Sector index count or trailing bytes')
    entries = [struct.unpack_from('<iQ', index, at+4+i*12) for i in range(count)]
    ends = [e[0] for e in entries]
    if ends[-1] != len(payload) or any(a >= b for a,b in zip([0]+ends, ends)):
        raise ValueError('Sector boundaries do not match payload')
    instances, groups, start = [], [], 0
    # The last index entry is the sector's separate metadata table. Preserve its
    # identity and bytes; do not reinterpret it as another group of placements.
    for group_index, (end, group_identity) in enumerate(entries[:-1]):
        reader = Reader(payload[start:end])
        if reader.uint() != 3:
            raise ValueError(f'Unknown group schema at {start}')
        group_key, records = reader.uint(), reader.uint()
        if records > len(reader.data):
            raise ValueError('Impossible scene instance count')
        for record_index in range(records):
            offset = start+reader.at
            fields = reader.uint()
            if fields & ~511:
                raise ValueError(f'Unknown instance fields at {offset}')
            values = [None]*9
            for field in range(9):
                if fields & (1 << field):
                    values[field] = (reader.uint(64) if field == 1 else reader.scalar() if field == 3
                                     else reader.vector() if field in (4,5,6) else reader.uint())
            instances.append(SceneInstance(group_key,group_index,record_index,offset,fields,*values))
        if reader.at != len(reader.data):
            raise ValueError(f'Unconsumed group bytes at {start+reader.at}')
        groups.append(dict(key=group_key,index_identity=group_identity,start=start,end=end,records=records))
        start = end
    return dict(sector=name.removesuffix('_Index'),frame='Unity world XYZ; Y up',
        index_sha256=hashlib.sha256(index).hexdigest(),payload_sha256=hashlib.sha256(payload).hexdigest(),
        groups=groups,instances=[asdict(i) for i in instances],
        metadata_table=dict(offset=start,bytes=len(payload)-start,index_identity=entries[-1][1],
            sha256=hashlib.sha256(payload[start:]).hexdigest(),decoded=False),
        geometry_resolved=False,activation_resolved=False)
