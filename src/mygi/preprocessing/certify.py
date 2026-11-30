"""Offline-only, resumable certification with shared span checks and early rejection."""
import time
from pathlib import Path
import numpy as np
from .validation import verify_spans


def certify(scene,geometry,body,work,progress=print,batch=None):
    batch=scene.query_batch_size(2048) if batch is None else batch
    work=Path(work);work.mkdir(parents=True,exist_ok=True)
    paths,constraints=geometry['paths'],geometry['constraints']
    target=work/'segments.npy'
    if target.is_file():
        status=np.lib.format.open_memmap(target,mode='r+')
        if status.shape!=(len(paths),):raise ValueError('Certificate checkpoint identity mismatch')
    elif len(paths):
        status=np.lib.format.open_memmap(target,mode='w+',dtype=np.uint8,shape=(len(paths),))
        status[:]=0;status.flush()
    else:
        status=np.empty(0,np.uint8)
    offsets=geometry['edge_offsets'];cursor=offsets[:-1].copy()
    accepted=np.ones(len(cursor),bool);began=time.perf_counter();level=0
    while True:
        active=np.flatnonzero(accepted & (cursor<offsets[1:]))
        if not len(active):break
        spans=geometry['segment_ids'][cursor[active]]
        needed=np.unique(spans[status[spans]==0])
        for lo in range(0,len(needed),batch):
            ids=needed[lo:lo+batch]
            good=verify_spans(scene,paths[ids],constraints[ids],body)
            status[ids]=np.where(good,1,2);status.flush()
            progress(f'phase {level} checked {lo+len(ids)}/{len(needed)} spans; alive {len(active)}; elapsed {time.perf_counter()-began:.1f}s',flush=True)
        accepted[active[status[spans]!=1]]=False
        cursor[active]+=1;level+=1
    if np.any(accepted & (cursor!=offsets[1:])):raise ValueError('Pending candidate certification')
    # 3 means irrelevant: every candidate using this unchecked span was already
    # rejected by another checked span. It never means geometric rejection.
    saved=np.asarray(status).copy();saved[saved==0]=3
    return dict(accepted=accepted,span_status=saved,generated=np.array(len(accepted)),
                passed=np.array(accepted.sum()),rejected=np.array((~accepted).sum()),pending=np.array(0))


def certify_batches(scene,batches,points,body,water,start_ratio,work,allowed,progress=print):
    """Certify bounded candidate packs, retaining only accepted shared geometry.

    Candidate source IDs and accepted ordering match monolithic certification.
    Temporary certificates belong to one consumed pack and are released before
    the next; accepted packs use the ordinary global span assembly.
    """
    from tempfile import TemporaryDirectory
    from .actions.proposals import pack_batches
    from .validation import check_phase_links,check_certificate
    from .media import certify as medium
    from .index import compact
    from mygi.navigation.surface.contracts import NAMES
    totals=dict(generated=0,passed=0,rejected=0,pending=0);constraints=set()
    work=Path(work);work.mkdir(parents=True,exist_ok=True)
    def accepted():
        for g in batches:
            offset=totals['generated']
            g['source_edges']=np.arange(offset,offset+len(g['edges']),dtype=np.int64)
            check_phase_links(g,points)
            if not {NAMES[int(m)] for m in np.unique(g['phase_modes'])}<=set(allowed):
                raise ValueError('Action uses disabled movement')
            with TemporaryDirectory(prefix='pack-',dir=work) as temporary:
                checks=certify(scene,g,body,temporary,progress)
                checks=medium(water,g,checks,body,start_ratio);check_certificate(g,checks)
                constraints.update(np.unique(g['constraints']).tolist())
                for k in totals:totals[k]+=int(checks[k])
                yield compact(g,checks['accepted'])
    result=pack_batches(accepted())
    if totals['passed']!=len(result['edges']) or totals['generated']!=totals['passed']+totals['rejected'] or totals['pending']:
        raise ValueError('Incomplete streamed candidate proof')
    return result,totals,sorted(constraints)
