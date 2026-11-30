"""Endpoint-independent short-ledge layer on supported navmesh boundaries."""
from dataclasses import asdict
from time import perf_counter
import numpy as np

from mygi.movement import ledges
from mygi.movement.grounding import bridge
from mygi.movement.types import ActionSegment
from .route import Connection


class LedgeLayer:
    def __init__(self, document=None):
        row = document if document and document.get('revision') == ledges.REVISION else {}
        self.cursor = row.get('cursor', 0)
        self.completed = row.get('completed', False)
        self.connections = [Connection(c['source'], c['target'], ActionSegment.from_document(c['action']))
                            for c in row.get('connections', ())]
        self.work = None
        self.supports = {}
        self.checked_launches={}

    def at_launch(self,nav,boundaries,geometry,source,foot,outward,*,backward=False):
        """Online and offline discovery share one short-step primitive.

        The caller's goal does not enter this check. A reverse entrance only
        proposes the same forward jump from the neighbouring lower floor.
        """
        identity=(int(source),tuple(foot),tuple(outward),backward)
        if self.completed:return ()
        if identity in self.checked_launches:return self.checked_launches[identity]
        foot=np.asarray(foot);outward=np.asarray(outward)
        radius=float(np.hypot(ledges.boundary_reach(boundaries.profile),geometry.height/2))
        found=[]
        def support(point):
            key=tuple(point)
            if key not in self.supports:
                route=nav.route(point,point,horizontal_tolerance=.25,vertical_tolerance=.4)
                self.supports[key]=np.asarray(route.points[0]) if route.status=='complete' else None
            return self.supports[key]
        for _,target,landing in boundaries.nearby_landings(foot,radius):
            if source==target:continue
            delta=landing-foot;gap=np.linalg.norm(delta[[0,2]])
            rise=-delta[1] if backward else delta[1]
            if (gap<1e-6 or delta[[0,2]]@outward<=0 or
                    not -boundaries.profile['maxClimb']<=rise<=geometry.height/2):continue
            a,b=support(foot),support(landing)
            if a is None or b is None:continue
            if backward:a,b=b,a
            action=(bridge(geometry.scene,a,b,boundaries.profile,geometry.exclusions)
                    if abs(rise)<=boundaries.profile['maxClimb'] else
                    ledges.propose(geometry.scene,a,b,boundaries.profile,geometry.exclusions))
            if action is not None:
                connection=Connection(target,source,action) if backward else Connection(source,target,action)
                found.append(connection)
        known={(c.source,c.target,c.action.points) for c in self.connections}
        result=[]
        for c in found:
            key=(c.source,c.target,c.action.points)
            if key not in known:result.append(c);known.add(key)
        self.connections.extend(result)
        if found or not (getattr(geometry.scene,'coverage_requests',None) or getattr(geometry.scene,'missing_blocks',None)):
            self.checked_launches[identity]=tuple(found)
        return tuple(found)

    def document(self):
        return dict(revision=ledges.REVISION, cursor=self.cursor, completed=self.completed,
                    connections=[dict(source=c.source, target=c.target, action=asdict(c.action))
                                 for c in self.connections])

    def _launches(self, boundaries, spacing):
        for component in sorted(set(map(int, boundaries.labels))):
            for row in boundaries.launches(component, spacing=spacing):
                yield component, row[:3], row[3:]

    def prepare(self, nav, boundaries, geometry, deadline, *, check, progress):
        if self.completed:
            return
        if self.work is None:
            self.work = self._launches(boundaries, geometry.limits.spacing)
            # Cursor is meaningful only under the enclosing map fingerprint.
            for _ in range(self.cursor):
                next(self.work)
        reported = perf_counter()
        while perf_counter() < deadline:
            check()
            launch = next(self.work, None)
            if launch is None:
                self.completed = True
                return
            source, foot, outward = launch
            self.at_launch(nav,boundaries,geometry,source,foot,outward)
            self.cursor += 1
            if perf_counter()-reported >= 1.:
                progress(ledge_launches=self.cursor,ledge_connections=len(self.connections),
                         ledges_completed=False)
                reported = perf_counter()
