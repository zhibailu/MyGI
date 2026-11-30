"""Offline action continuity and geometric certificate checks."""
import numpy as np
from dataclasses import dataclass
from typing import Callable
from mygi.navigation.surface.contracts import AIR, GROUND, CONTACT, HANDOFF, WATER, SHORE, AIR_WATER
from mygi.world.water_support import swimming_supported, shore_supported, air_water_supported
from .store import function_rules, rules


def body_clear(scene,paths,body):
    return scene.swept_capsules_clear_mask(paths[:,0],paths[:,1],body.radius,body.height)


def ground_supported(scene,paths,body):
    return scene.ground_support_mask(paths[:,0],paths[:,1],body.height/2,body.stand_slope)


@dataclass(frozen=True)
class SpanRule:
    predicate: Callable | None
    module: str = 'preprocessing/validation.py'
    symbols: tuple[str,...] = ()
    sources: tuple[str,...] = ()


# CONTACT/HANDOFF currently certify clearance only; this is not a contact proof.
SPAN_RULES = {AIR:SpanRule(None), GROUND:SpanRule(ground_supported,symbols=('ground_supported',),
              sources=('world/support.py',)), CONTACT:SpanRule(None), HANDOFF:SpanRule(None),
              WATER:SpanRule(swimming_supported, module='world/water_support.py',
                             symbols=('WaterSurface','swimming_supported')),
              SHORE:SpanRule(shore_supported, module='world/water_support.py',
                             symbols=('WaterSurface','shore_supported'), sources=('world/support.py',)),
              AIR_WATER:SpanRule(air_water_supported,module='world/water_support.py',
                                 symbols=('WaterSurface','air_water_supported'))}


def dependencies(project,constraints):
    result=dict(dispatch=function_rules(project,'preprocessing/validation.py','verify_spans','body_clear'),
                body=rules(project,'world/geometry.py','world/sweep.py'),predicates={})
    for constraint in np.unique(constraints):
        if int(constraint) not in SPAN_RULES:raise ValueError('Unknown phase geometry constraint')
        rule=SPAN_RULES[int(constraint)]
        result['predicates'][str(int(constraint))]=dict(
            implementation=function_rules(project,rule.module,*rule.symbols),sources=rules(project,*rule.sources))
    return result


def verify_spans(scene,paths,constraints,body):
    """One invariant geometric predicate, shared across offline batch schedules."""
    good=body_clear(scene,paths,body)
    for constraint in np.unique(constraints):
        rule=SPAN_RULES[int(constraint)]
        ids=np.flatnonzero(good & (constraints==constraint))
        if len(ids) and rule.predicate is not None:good[ids]&=rule.predicate(scene,paths[ids],body)
    return good


def check_phase_links(geometry,points):
    """Every action is a continuous path between its declared stored states."""
    g=geometry;offsets=g['edge_offsets'];edges=g['edges'];refs=g['segment_ids']
    if not np.isin(g['constraints'],list(SPAN_RULES)).all():
        raise ValueError('Unknown phase geometry constraint')
    if len(offsets)!=len(edges)+1 or offsets[0]!=0 or offsets[-1]!=len(refs) or np.any(np.diff(offsets)<=0):
        raise ValueError('Invalid action phase boundaries')
    if not len(edges):return
    def endpoints(ids):
        p=g['paths'][refs[ids]].copy();reverse=g['reverse'][ids]
        p[reverse]=p[reverse,::-1]
        return p[:,0],p[:,1]
    a,_=endpoints(offsets[:-1]);_,b=endpoints(offsets[1:]-1)
    if not np.allclose(a,points[edges[:,0]],rtol=0,atol=1e-10) or not np.allclose(b,points[edges[:,1]],rtol=0,atol=1e-10):
        raise ValueError('Action endpoint differs from declared state')
    # Batch temporary coordinates; internal joins can cross storage batches.
    join=np.ones(len(refs)-1,bool);join[offsets[1:-1]-1]=False
    for lo in range(0,len(refs)-1,65536):
        ids=np.arange(lo,min(lo+65536,len(refs)-1))
        ids=ids[join[ids]]
        if not len(ids):continue
        _,left=endpoints(ids);right,_=endpoints(ids+1)
        if not np.allclose(left,right,rtol=0,atol=1e-10):raise ValueError('Discontinuous action phases')


def check_certificate(geometry,certificate):
    refs=geometry['segment_ids'];at=geometry['edge_offsets'][:-1]
    status=certificate['span_status'][refs]
    passed=np.logical_and.reduceat(status==1,at) if len(at) else np.empty(0,bool)
    rejected=np.logical_or.reduceat(status==2,at) if len(at) else np.empty(0,bool)
    if not np.array_equal(passed,certificate['accepted']) or not np.all(passed|rejected):
        raise ValueError('Incomplete candidate proof')
