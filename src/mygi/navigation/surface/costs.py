"""Read-only costs on the installed network. No geometry discovery or writes.

Within a merged phase its known time is apportioned by guidance arc length.
This is a local preference measure, never a new estimate of physical time.
Later matching regional rules replace earlier/global rules for that portion.
"""
from dataclasses import dataclass
import numpy as np
from .contracts import NAMES
from .policy import CostPolicy


def path_costs(paths,modes,seconds,policy):
    """Price straight spans, including portions crossing regional boundaries."""
    paths=np.asarray(paths,float);modes=np.asarray(modes);seconds=np.asarray(seconds,float)
    n=len(paths);factor=np.ones(n);enabled=np.ones(n,bool)
    for rule in policy.movements:
        chosen=modes==NAMES.index(rule.mode);factor[chosen]=rule.factor;enabled[chosen]=rule.enabled
    if not policy.regions:return seconds*factor,enabled
    a=paths[:,0];delta=paths[:,1]-a;length=np.linalg.norm(delta,axis=1)
    intervals=[]
    for region in policy.regions:
        low=np.asarray(region.minimum);high=np.asarray(region.maximum)
        parallel=delta==0
        with np.errstate(divide='ignore',invalid='ignore'):
            x=(low-a)/delta;y=(high-a)/delta
        lo=np.where(parallel,-np.inf,np.minimum(x,y)).max(axis=1)
        hi=np.where(parallel,np.inf,np.maximum(x,y)).min(axis=1)
        valid=~(parallel&((a<low)|(a>high))).any(axis=1)
        lo=np.clip(lo,0,1);hi=np.clip(hi,0,1);valid &= hi>lo
        # A zero-length transition still has a location and may have a cost.
        stationary=(length==0)&((a>=low)&(a<=high)).all(axis=1)
        valid|=stationary;lo=np.where(stationary,0,lo);hi=np.where(stationary,1,hi)
        intervals.append((lo,hi,valid,region.movements))
    cuts=np.sort(np.column_stack([np.zeros(n),np.ones(n),*[v for lo,hi,_,_ in intervals for v in (lo,hi)]]),axis=1)
    total=np.zeros(n);permitted=np.ones(n,bool)
    for column in range(cuts.shape[1]-1):
        width=cuts[:,column+1]-cuts[:,column];mid=(cuts[:,column+1]+cuts[:,column])/2
        f=factor.copy();ok=enabled.copy()
        for lo,hi,valid,rules in intervals:
            inside=valid&(mid>=lo)&(mid<=hi)
            for rule in rules:
                chosen=inside&(modes==NAMES.index(rule.mode));f[chosen]=rule.factor;ok[chosen]=rule.enabled
        total+=width*f;permitted &= ok|(width==0)
    return seconds*total,permitted


@dataclass(frozen=True)
class CostView:
    graph_identity: str
    policy: CostPolicy
    seconds: np.ndarray
    enabled: np.ndarray

    def endpoint(self,point,targets,modes,seconds):
        paths=np.stack([np.repeat(np.asarray(point)[None,:],len(targets),axis=0),targets],axis=1)
        costs,enabled=path_costs(paths,modes,seconds,self.policy)
        for rule in self.policy.connections:
            chosen=modes==NAMES.index(rule.mode);costs[chosen]*=rule.factor
            if not rule.enabled:enabled[chosen]=False
        return costs,enabled


def cost_view(graph,policy):
    """Snapshot all parallel edges; never overwrite graph.seconds/winners."""
    if not isinstance(policy,CostPolicy):raise TypeError('Expected CostPolicy')
    costs=np.zeros(len(graph.edges));enabled=np.ones(len(graph.edges),bool)
    # Runtime arrays avoid per-edge Python work. Source graphs are deliberately
    # excluded: policies belong to the self-contained installed query network.
    owners=np.repeat(np.arange(len(graph.edges)),np.diff(graph.phase_offsets))
    times=np.asarray(graph.phase_seconds,float).copy()
    fallback=np.isnan(times);times[fallback]=graph.seconds[owners[fallback]]
    if not policy.regions:
        factors=np.ones(len(NAMES));permitted=np.ones(len(NAMES),bool)
        for rule in policy.movements:
            factors[NAMES.index(rule.mode)]=rule.factor;permitted[NAMES.index(rule.mode)]=rule.enabled
        costs=np.bincount(owners,weights=times*factors[graph.phase_modes],minlength=len(graph.edges))
        np.logical_and.at(enabled,owners,permitted[graph.phase_modes])
    # Bound working arrays by bytes, independently of the map's edge count.
    batch=max(1,(16*1024**2)//max(1,64*(2+2*len(policy.regions))))
    for begin in (range(0,len(times),batch) if policy.regions else ()):
        end=min(len(times),begin+batch);phases=np.arange(begin,end)
        counts=np.diff(graph.phase_point_offsets[begin:end+1].astype(np.int64))-1
        phase_ids=np.repeat(phases,counts)
        offsets=np.r_[0,np.cumsum(counts)]
        refs=np.repeat(graph.phase_point_offsets[phases].astype(np.int64)-offsets[:-1],counts)+np.arange(offsets[-1])
        paths=graph.coordinates[graph.phase_points[np.column_stack([refs,refs+1])]]
        lengths=np.linalg.norm(paths[:,1]-paths[:,0],axis=1)
        sums=np.bincount(phase_ids-begin,weights=lengths,minlength=end-begin)
        denominator=sums[phase_ids-begin]
        portions=np.divide(lengths,denominator,out=np.zeros(len(lengths)),where=denominator>0)
        # Degenerate phase's time belongs to its first span, exactly once.
        zero=sums==0;first=offsets[:-1][zero];portions[first]=1
        values,valid=path_costs(paths,graph.phase_modes[phase_ids],times[phase_ids]*portions,policy)
        np.add.at(costs,owners[phase_ids],values)
        np.logical_and.at(enabled,owners[phase_ids],valid)
    # A policy on a compound capability can disable it as a whole. Its factor
    # is otherwise applied only to matching actual phases, never double charged.
    # Preserve the existing total's rounding when every phase factor is neutral.
    if not policy.regions and all(p.factor==1 for p in policy.movements):costs=graph.seconds.astype(float).copy()
    for rule in policy.connections:
        chosen=graph.kinds==NAMES.index(rule.mode)
        costs[chosen]*=rule.factor
        if not rule.enabled:enabled[chosen]=False
    if not np.isfinite(costs).all():raise ValueError('Policy cost overflow')
    costs.flags.writeable=False;enabled.flags.writeable=False
    return CostView(graph.meta['identity'],policy,costs,enabled)
