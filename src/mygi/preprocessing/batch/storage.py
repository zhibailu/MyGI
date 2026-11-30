"""Controller-owned scratch and post-commit construction cache reclamation."""
import json
import os
from pathlib import Path
import re
import shutil
from contextlib import contextmanager

from ..store import verify_stage, owned as _owned
from .resources import GIB, estimate_peak


@contextmanager
def block_lease(settings,key):
    """One writer/reclaimer per block across batch records; OS crash releases it."""
    import msvcrt
    root=settings.surface_graphs.resolve();root.mkdir(parents=True,exist_ok=True)
    block=_owned(root/key,root);block.mkdir(exist_ok=True)
    with (block/'writer.lock').open('a+b') as lock:
        lock.seek(0);lock.write(b'1');lock.flush();lock.seek(0)
        # A duplicate submission is an error, not an indefinitely queued writer.
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        yield


def recover_temporary(settings,key):
    """Remove abandoned uncommitted directories only while holding block_lease."""
    roots=(settings.surface_graphs/key,settings.data/'navigation/runtime-cache'/key,
           settings.preparation_state/'holding-surfaces/mondstadt'/key)
    removed=[]
    for base in roots:
        if not base.exists():continue
        base=base.absolute()
        for path in list(base.rglob('*')):
            if not path.exists() or not (path.name.startswith(('.pending-','.update-')) or
                path.name.endswith('.pending.json') or path.name=='surfaces.json.gz.tmp'):continue
            path=_owned(path,base)
            children=list(path.rglob('*')) if path.is_dir() else []
            for child in children:_owned(child,base)
            size=sum(p.stat().st_size for p in children if p.is_file()) if path.is_dir() else path.stat().st_size
            if path.is_dir():shutil.rmtree(path)
            else:path.unlink()
            removed.append(dict(path=str(path),bytes=size))
    return removed


def release_runtime_versions(settings,key,current):
    """Installed packages own their copies; a build cache retains one result."""
    base=(settings.data/'navigation/runtime-cache'/key).absolute()
    current=_owned(Path(current),base)
    from mygi.navigation.surface.runtime import RuntimeGraph
    RuntimeGraph(current)  # Never delete the previous version for a damaged commit.
    removed=[]
    for path in base.iterdir():
        if path==current or not path.is_dir() or not re.fullmatch('[0-9a-f]{64}',path.name):continue
        path=_owned(path,base);children=list(path.rglob('*'))
        for child in children:_owned(child,base)
        size=sum(p.stat().st_size for p in children if p.is_file())
        shutil.rmtree(path);removed.append(dict(path=str(path),bytes=size))
    return removed


def block_bytes(settings,key,record):
    roots=(settings.surface_graphs/key,settings.data/'navigation/runtime-cache'/key,
           settings.preparation_state/'holding-surfaces/mondstadt'/key,record/'blocks'/key)
    size=0
    for root in roots:
        if not root.exists():continue
        for path in root.rglob('*'):
            try:
                if path.is_file():size+=path.stat().st_size
            except FileNotFoundError:pass  # Atomic writers may have renamed a pending file.
    return size


class DiskAdmission:
    """Reserve predicted *future* growth, accounting for writes already on disk."""
    def __init__(self,settings,record,polygons,triangles,fallback_bytes=GIB):
        self.settings,self.record,self.polygons,self.triangles=settings,record,polygons,triangles
        self.fallback=fallback_bytes;self.starts={};self.peaks={};self.measurements={}
        path=record/'disk-profile.json'
        self.samples=json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}

    def volumes(self):
        """All output volumes, including redirected data and preparation roots."""
        paths=(self.settings.surface_graphs,self.settings.data,self.settings.preparation_state,self.record)
        result={}
        for path in paths:
            path=Path(path).resolve()
            while not path.exists():path=path.parent
            # Windows drive/UNC root; on POSIX device ID separates mounted volumes.
            key=path.anchor.lower() if os.name=='nt' else str(path.stat().st_dev)
            result[key]=dict(path=str(path),free_bytes=shutil.disk_usage(path).free)
        return result

    def room(self,reserve_bytes,active):
        # Until per-volume observations are available, conservatively reserve
        # the full growth on each output volume. Never charge only the log disk.
        future=sum(self.future(key) for key in active)
        volumes=self.volumes()
        for row in volumes.values():row['room_bytes']=row['free_bytes']-reserve_bytes-future
        return min(row['room_bytes'] for row in volumes.values()),volumes

    def begin(self,key):
        self.measurements.pop(key,None)
        self.starts[key]=block_bytes(self.settings,key,self.record)

    def estimate(self,key):
        return estimate_peak(self.polygons[key],self.samples,self.fallback,
                             triangles=self.triangles[key],observation_key=key,minimum_bytes=0)

    def future(self,key):
        # Account at producer phase boundaries, not by walking every historical
        # payload five times a second. Until the next receipt, retaining the
        # old byte count conservatively reserves more future disk growth.
        phase=self.record/'blocks'/key/'phase.json'
        token=phase.stat().st_mtime_ns if phase.is_file() else None
        previous=self.measurements.get(key)
        if previous is None or previous[0]!=token:
            current=block_bytes(self.settings,key,self.record)
            self.measurements[key]=(token,current)
        else:current=previous[1]
        self.peaks[key]=max(self.peaks.get(key,0),current)
        used=current-self.starts.get(key,0)
        return max(0,self.estimate(key)-max(0,used))

    def observe(self,key,result):
        peak=max(result.get('storage',{}).get('peak_block_bytes',0),self.peaks.get(key,0))
        if not peak:return
        growth=max(0,peak-self.starts.get(key,0))
        old=self.samples.get(key,{}).get('peak_private_bytes',0)
        self.samples[key]=dict(polygons=self.polygons[key],triangles=self.triangles[key],
                               peak_private_bytes=max(old,growth))
        from ..store import write_json
        write_json(self.record/'disk-profile.json',self.samples)


def deduplicate(settings,source):
    """Hard-link byte-identical sealed payloads; never change manifests/identities.

    The index names an existing payload, not a second pinned object store. Normal
    reclamation can unlink either name; the remaining references retain bytes.
    """
    import msvcrt
    from ..store import file_digest, write_json
    root=settings.surface_graphs.resolve();block=Path(source).resolve().parent.parent
    _owned(block,root)
    index_path=root/'payload-index.json';lock_path=root/'payload-index.lock'
    linked=[]
    with lock_path.open('a+b') as lock:
        lock.seek(0);lock.write(b'1');lock.flush();lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_LOCK,1)
        index=json.loads(index_path.read_text(encoding='utf-8')) if index_path.is_file() else {}
        for manifest in sorted(block.rglob('manifest.json')):
            meta=json.loads(manifest.read_text(encoding='utf-8'))
            if not meta.get('files') or 'inputs' not in meta:continue
            verify_stage(manifest.parent)
            for name,sha in meta['files'].items():
                path=_owned(manifest.parent/name,root)
                canonical=Path(index[sha]) if sha in index else None
                if canonical is None or not canonical.is_file():index[sha]=str(path);continue
                canonical=_owned(canonical,root)
                if os.path.samefile(path,canonical):continue
                if file_digest(canonical)!=sha:raise ValueError('Damaged deduplication source: '+str(canonical))
                temporary=path.with_name(path.name+'.pending-link')
                if temporary.exists():temporary.unlink()
                try:
                    try:os.link(canonical,temporary)
                    except OSError as error:
                        if getattr(error,'winerror',None)!=1142:raise
                        # NTFS limits links per file. This existing payload
                        # starts the next group; no content or identity changes.
                        index[sha]=str(path);continue
                    temporary.replace(path)
                    linked.append(dict(path=str(path),canonical=str(canonical),bytes=path.stat().st_size))
                finally:
                    if temporary.exists():temporary.unlink()
        write_json(index_path,index)
    return linked


def release_scratch(directory):
    """Called only after the controller has reaped this worker."""
    directory = Path(directory).resolve()
    scratch = _owned(directory/'scratch', directory)
    if not scratch.exists():return 0
    for path in scratch.rglob('*'):
        _owned(path, directory)
    size = sum(p.stat().st_size for p in scratch.rglob('*') if p.is_file())
    shutil.rmtree(scratch)
    return size


def release_intermediates(settings, source):
    """Reclaim only sealed first-build surface/ground stages in a finished block.

    Never sweep all unreferenced hashes: inactive action layers must survive
    for cheap capability restoration. Check every index's actual candidate
    source, including historical selections, before removing an intermediate.
    """
    source = Path(source).resolve()
    if json.loads((source/'manifest.json').read_text(encoding='utf-8')).get('format')=='certified-actions-v1':
        from ..reclamation import reclaim
        return reclaim(settings,source)
    root = settings.surface_graphs.resolve()
    block = source.parent.parent
    if source.parent.name != 'indexes' or block.parent != root:
        raise ValueError('Expected a block-owned phase index')
    _owned(source, root)
    meta = json.loads((source/'manifest.json').read_text(encoding='utf-8'))
    if meta.get('schema') != 3 or meta.get('format') != 'phase-layers-v1':
        return []
    if not meta.get('geometry_ready') or meta.get('pending') != 0:
        raise ValueError('Cannot reclaim before a certified phase index exists')
    verify_stage(source)
    recorded = settings.preparation_source(Path(meta['source_candidates']))
    if not recorded.absolute().is_relative_to(block):
        return []  # Imported baselines have a different lifecycle/owner.
    candidate = _owned(recorded, block)
    if candidate.parent != block:
        raise ValueError('Expected a direct first-build candidate source')
    if verify_stage(candidate)['inputs'].get('stage') != 'air':
        return []  # Historical/foreign sources do not establish this lifecycle.
    required = {candidate}
    for manifest in (block/'indexes').glob('*/manifest.json'):
        index = json.loads(manifest.read_text(encoding='utf-8'))
        if index.get('source_candidates'):
            required.add(settings.preparation_source(Path(index['source_candidates'])).resolve())
    removed = []
    for directory in sorted(block.iterdir()):
        if not re.fullmatch('[0-9a-f]{64}', directory.name) or directory in required:
            continue
        directory = _owned(directory, block)
        manifest = directory/'manifest.json'
        if not directory.is_dir() or not manifest.is_file():continue
        stage = json.loads(manifest.read_text(encoding='utf-8'))
        if stage.get('inputs', {}).get('stage') not in ('surfaces', 'ground'):
            continue
        verify_stage(directory)
        for path in directory.rglob('*'):
            _owned(path, block)
        size = sum(p.stat().st_size for p in directory.rglob('*') if p.is_file())
        shutil.rmtree(directory)
        removed.append(dict(path=str(directory), bytes=size))
    return removed
