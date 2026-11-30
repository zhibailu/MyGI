"""CN 7.2 field-path investigation; cached utility values are not live telemetry.

Offsets come from recorded decompilation, not user-configurable memory ranges.
A probe never calls client functions or obtains input ownership.
"""
from functools import lru_cache
from pathlib import Path
import hashlib
import struct
from .memory import ReadOnlyProcess, module_base

EXE_SHA256='8b014f64b5dc12fbc476e0c362b053abfdd7a1378cd282e4ad81057621dbd6b5'

@lru_cache(maxsize=2)
def fingerprint(path,size,modified):
    with open(path,'rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def probe_fields():
    from .window import find_game
    game=find_game()
    with ReadOnlyProcess(game.pid) as process:
        path=Path(process.executable);stat=path.stat()
        digest=fingerprint(str(path),stat.st_size,stat.st_mtime_ns)
        if digest != EXE_SHA256:
            raise ValueError('Native reader does not support this executable fingerprint')
        try:
            base=module_base(game.pid,str(path))
        except OSError as error:
            return dict(stage='module_discovery',readable=False,error=str(error),winerror=error.winerror,
                        exe_sha256=digest,supported_build=True)
        def integer(address,size=8):
            return int.from_bytes(process.read(address,size),'little')
        # Shared singleton table used by ActorUtils getters. ASLR is explicit.
        try:
            table=integer(base+0x586b600)
        except OSError as error:
            return dict(stage='read_singleton_table',readable=False,error=str(error),winerror=error.winerror,
                        exe_sha256=digest,supported_build=True)
        manager=integer(table+0xa3a0) if table else 0
        flags={name:integer(base+rva,1) for name,rva in (
            ('avatar_position',0x582c4e0),('avatar_entity',0x581a6ff),
            ('entity_lookup',0x581a6a3),('avatar_forward',0x581a76d),
            ('entity_position',0x57ec1b3))}
        # Diagnostics only: these globals update when utility getters are called.
        cached=struct.unpack('<3f',process.read(base+0x5880c78,12))
        return dict(pid=game.pid,exe_sha256=digest,supported_build=True,
                    manager_available=bool(manager),hotpatch_flags=flags,
                    cached_utility_xyz=cached,cache_is_live_verified=False,
                    avatar_id=integer(manager+0x230,4) if manager else None)
