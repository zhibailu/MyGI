"""Geometry coverage belongs to loading, never to a movement ability limit."""
import numpy as np
from mygi.world.geometry import TriangleScene
from .world_query import WorldLoading


class CoveredScene(TriangleScene):
    def configure_coverage(self,ground,keys):
        self.loading=WorldLoading(ground)
        self.source_keys=set(keys)
        self.coverage_requests=set()
        self.missing_blocks=set()

    def require_segments(self,starts,ends,radius=0.):
        starts,ends=np.asarray(starts,float),np.asarray(ends,float)
        complete=True
        for a,b in zip(starts,ends):
            # Most local rays stay in one source. Only crossings need the
            # exact segment/cell test; no fixed neighbour halo is loaded.
            low=np.floor((np.minimum(a,b)[[0,2]]-radius)/self.loading.size).astype(int)
            high=np.floor((np.maximum(a,b)[[0,2]]+radius)/self.loading.size).astype(int)
            if all(f'{x}_{z}' in self.source_keys for x in range(low[0],high[0]+1)
                   for z in range(low[1],high[1]+1)):continue
            selected=self.loading.corridor(a,b,radius)
            unloaded=set(selected.keys)-self.source_keys
            self.coverage_requests.update(unloaded)
            self.missing_blocks.update(selected.missing)
            complete &= not (unloaded or selected.missing)
        return complete

    def segments(self,starts,ends):
        starts,ends=np.asarray(starts,float),np.asarray(ends,float)
        # A ray terminates at contact. Its tail after an established collision
        # is not a loading dependency (in particular for long natural glides).
        # Keep the ordered known prefix, never return a hit across unknown space.
        rows=[]
        for a,b,hits in zip(starts,ends,super().segments(starts,ends)):
            low=np.floor(np.minimum(a,b)[[0,2]]/self.loading.size).astype(int)
            high=np.floor(np.maximum(a,b)[[0,2]]/self.loading.size).astype(int)
            if all(f'{x}_{z}' in self.source_keys for x in range(low[0],high[0]+1)
                   for z in range(low[1],high[1]+1)):
                rows.append(hits)
                continue
            selected=self.loading.corridor(a,b,0.)
            unknown=(set(selected.keys)-self.source_keys)|set(selected.missing)
            if not unknown:
                rows.append(hits)
                continue
            def entry(key):
                lo=np.array(list(map(int,key.split('_'))))*self.loading.size
                hi=lo+self.loading.size
                enter,leave=0.,1.
                for p,d,lower,upper in zip(a[[0,2]],(b-a)[[0,2]],lo,hi):
                    if d:
                        first,last=sorted(((lower-p)/d,(upper-p)/d))
                        enter=max(enter,first);leave=min(leave,last)
                return enter
            entries={key:entry(key) for key in unknown}
            gap=min(entries.values())
            direction=b-a
            length_squared=float(direction@direction)
            known=[hit for hit in hits if length_squared and
                   float((np.asarray(hit.position)-a)@direction)/length_squared < gap]
            rows.append(known)
            if not known:
                # The next absent source is sufficient to resume this ray.
                blocked={key for key,t in entries.items() if t==gap}
                self.coverage_requests.update(blocked-set(selected.missing))
                self.missing_blocks.update(blocked&set(selected.missing))
        return rows

    def capsules_clear(self,bottom,top,radius):
        if not self.require_segments(bottom,top,radius):return False
        return super().capsules_clear(bottom,top,radius)
