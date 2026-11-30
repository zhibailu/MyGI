"""Read supported BigWorldConfig membership, preserving unverified fields.

Registry values never manufacture mesh transforms or navigation bounds.
"""
from dataclasses import dataclass
import hashlib
from pathlib import Path
import struct

import numpy as np


@dataclass(frozen=True)
class WorldAreaRegistry:
    source: Path
    sha256: str
    records: dict[str, tuple]

    @classmethod
    def load(cls,path: Path):
        raw = path.read_bytes()
        cursor = 28  # MonoBehaviour: GameObject PPtr, enabled/alignment, script PPtr

        def string():
            nonlocal cursor
            count, = struct.unpack_from('<i',raw,cursor)
            cursor += 4
            if not 0<count<=512 or cursor+count>len(raw):
                raise ValueError('Invalid world registry string')
            text = raw[cursor:cursor+count].decode('utf-8')
            cursor = (cursor+count+3)&~3
            return text

        try:
            if string()!='BigWorldConfig':
                raise ValueError('Expected BigWorldConfig, not a separate scene')
            reserved,count = struct.unpack_from('<ii',raw,cursor)
            cursor += 8
            if reserved!=0 or not 0<count<100000:
                raise ValueError('Unsupported world registry header')
            records = {}
            for _ in range(count):
                name = string()
                fields = struct.unpack_from('<i10f',raw,cursor)
                cursor += 44
                if name in records or fields[0] not in (0,1) or not np.isfinite(fields[1:]).all():
                    raise ValueError('Invalid or duplicate world registry record')
                records[name] = fields
            if cursor!=len(raw):
                raise ValueError('Unsupported trailing world registry data')
        except struct.error as error:
            raise ValueError('Truncated world registry') from error
        return cls(path,hashlib.sha256(raw).hexdigest(),records)
