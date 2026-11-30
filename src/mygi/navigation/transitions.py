"""Local action geometry on the exact source used to build the ground mesh.

Air paths are geometric proposals; no gravity, glide speed, stamina or safe fall
height is invented here. Their physical executability always remains conditional.
"""
from time import perf_counter

import numpy as np

from mygi.world.body import excluded_path, swept_body_clear
from .limits import SearchLimits
from dataclasses import replace
from mygi.movement.flight import vertical_descent
from mygi.movement.types import ActionPhase


class TransitionGeometry:
    def __init__(self, scene, profile, exclusions=(), limits=SearchLimits(), *, resources=None, glide_dynamics=None):
        self.scene, self.limits = scene, limits
        self.radius, self.height = profile['radius'], profile['height']
        self.exclusions = exclusions
        self.resources=resources
        self.glide_dynamics=resources.glide if resources is not None else glide_dynamics
        self.cell_height=profile.get('cellHeight', .1)
        self.cell_size=profile.get('cellSize', .2)
        self.max_slope=profile.get('maxSlope',45.)
        self.max_step=profile.get('maxClimb',.5)

    @property
    def support_extent(self):
        # Association to a floor, not movement reach. Walkable stacked floors
        # require agent-height headroom. Half that height gives non-overlapping
        # association intervals; raster/detail heights are not source vertices.
        return self.height/2

    @property
    def drop_radius(self):
        # Recast erodes each support boundary by ceil(radius/cellSize) cells.
        # Include both endpoint insets and one raster cell of quantization.
        # This is a geometric join extent, not an airborne speed/drift limit.
        from math import ceil
        return 2 * (ceil(self.radius/self.cell_size)+1) * self.cell_size

    @property
    def bounds(self):
        return np.array([np.min([t['bounds'][0] for t in self.scene.index['tiles']],axis=0),
                         np.max([t['bounds'][1] for t in self.scene.index['tiles']],axis=0)])

    def air_radius(self, modes):
        """Spatial join coverage, intersected with sourced resource envelopes.

        The source bounds only bound this loaded model's possible endpoints;
        they never decide what a character can do in the rest of the world.
        """
        reach=self.drop_radius if 'drop' in modes else 0.
        if 'glide' in modes and self.glide_dynamics is not None:
            reach=max(reach,self.resources.glide_range_limit if self.resources is not None else float('inf'))
        return reach

    def kind(self, a, b, modes):
        value = self.kinds(a, np.asarray(b)[None, :], modes)[0]
        return str(value) or None

    def kinds(self, a, destinations, modes):
        """Cheap vectorized classification; no scene, navmesh or ray queries."""
        delta = np.asarray(destinations)-a
        rise = delta[:, 1]
        gap = np.linalg.norm(delta[:, [0, 2]], axis=1)
        result = np.full(len(delta), '', dtype='<U5')
        if 'drop' in modes:
            # Vertical descent is available at every loaded height. A nearby
            # ledge departure is checked exactly, not capped at five metres.
            result[(rise < 0) & (gap > 0) & (gap <= self.drop_radius)] = 'drop'
        if 'glide' in modes and self.glide_dynamics is not None:
            possible=(result == '') & (rise < 0) & (gap > 0)
            possible &= gap*self.glide_dynamics.descent_speed <= -rise*self.glide_dynamics.horizontal_speed
            if self.resources is not None:possible &= gap <= self.resources.glide_range_limit
            result[possible] = 'glide'
        return result

    def connect(self, a, b, mode, *, deadline=float('inf'), navigator=None):
        if perf_counter() >= deadline:
            return None
        a, b = np.asarray(a, float), np.asarray(b, float)
        gap = float(np.linalg.norm((b-a)[[0,2]]))
        if gap == 0:
            return None
        if mode not in ('drop', 'glide'):
            raise ValueError('Climbing is discovered by SurfaceClimbs, not endpoint connection')
        if mode=='glide':
            return self.glide(a,b,navigator)
        return self.drop(a, b,navigator)

    def departure(self, start, goal):
        """Follow source support to a real ledge, retaining its ground approach.

        A horizontal ray inside terrain mistakes every small undulation for a
        cliff. Follow the same slope/step profile as the ground mesh instead;
        loss of support, not an arbitrary back-facing triangle, starts air.
        """
        direction=(goal-start)[[0,2]]
        distance=float(np.linalg.norm(direction))
        if not distance:return None
        direction/=distance
        minimum_normal=np.cos(np.radians(self.max_slope))
        def floor_at(point,extent):
            hits=self.scene.segments([point+[0,extent,0]],[point-[0,extent,0]])[0]
            # First contact owns support: choosing the nearest height can
            # select the old floor inside a small obstacle and walk through it.
            return hits[0] if hits and hits[0].normal[1]>=minimum_normal else None
        support=floor_at(start,self.support_extent)
        if support is None:return None
        foot=np.asarray(support.position)
        path=[tuple(start),tuple(foot)]
        from math import ceil
        count=ceil(distance/self.cell_size)
        band=self.max_step+self.cell_height
        for offset in np.linspace(0,distance,count+1)[1:]:
            point=np.array([start[0]+direction[0]*offset,foot[1],start[2]+direction[1]*offset])
            support=floor_at(point,band)
            if support is None:
                # The body centre must clear the last supported edge. Radius
                # describes the existing collision envelope, not jump reach.
                launch=point.copy();launch[[0,2]]+=direction*self.radius
                if np.dot(goal[[0,2]]-launch[[0,2]],direction)<=0:return None
                return (*path,tuple(launch))
            next_foot=np.asarray(support.position)
            if abs(next_foot[1]-foot[1])>self.max_step:return None
            foot=next_foot;path.append(tuple(foot))
        return None

    def ground_join(self, start, end):
        """A motion endpoint joins only across supported, unobstructed source floor."""
        return self.ground_path_clear((start, end))

    def ground_path_clear(self, points):
        points = np.asarray(points, dtype=float)
        return (self.scene.ground_support_mask(points[:-1], points[1:],
                    self.support_extent, self.max_slope).all()
                and not excluded_path(points, self.exclusions, self.radius, self.height)
                and swept_body_clear(self.scene, points, self.radius, self.height))

    def _finish(self, approach, goal, action, navigator):
        """Attach first contact to its actual ground layer, ending this primitive.

        Only navigation can establish this ground attachment. The flight model
        neither chooses the landing Y nor invents the final horizontal segment.
        """
        start,launch=approach[0],approach[-1]
        if action is None:
            return None
        grounded = approach[:-1]
        if len(grounded) > 1 and not self.ground_path_clear(grounded):
            return None
        landing = np.asarray(action.points[-1])
        ground = ()
        if navigator is not None:
            # Detour's support floor is eroded by the rasterized body radius.
            # A collision landing may sit in that erased strip. Validate its
            # short connector on source triangles rather than rejecting it or
            # silently teleporting it onto a different platform.
            from math import ceil
            inset=(ceil(self.radius/self.cell_size)+1)*self.cell_size
            # Ground travel after landing belongs to search, not this flight.
            # Appending the whole landing-to-goal Detour route here hides the
            # first landing and prevents the planner from climbing a nearby
            # step instead of inheriting a long walking detour.
            result=navigator.route(landing,landing,horizontal_tolerance=inset,
                                   vertical_tolerance=self.support_extent)
            if result.status!='complete':return None
            ground = tuple(result.points)
            entry=np.asarray(ground[0])
            if not self.ground_join(landing,entry):
                return None
        elif np.linalg.norm(landing-goal) > 2*self.cell_height:
            return None
        points = (*approach[:-1], *action.points, *ground)
        # Ground corridors are already certified by the same-source Detour
        # mesh and its verified joins. Check the new motion and its eroded-strip
        # connector here, not every subsequent native ground corridor again.
        checked=(*approach[:-1],*action.points,*ground[:1])
        if excluded_path(checked, self.exclusions, self.radius, self.height):
            return None
        if not swept_body_clear(self.scene, checked, self.radius, self.height):
            return None
        phases = (ActionPhase('depart', tuple(approach)), *action.phases)
        if ground:
            phases += (ActionPhase('land', (tuple(landing), *ground)),)
        return replace(action, points=points, corners=points,
            length=float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()),
            conditions=(*action.conditions, 'Edge departure uses a geometric body envelope'),
            requirements=dict(action.requirements, body_radius=self.radius, body_height=self.height,
                              foot_clearance=.12), phases=phases)

    def drop(self, start, goal,navigator=None):
        approach = self.departure(start, goal)
        if approach is None:
            return None
        launch=np.asarray(approach[-1])
        action = vertical_descent(self.scene, launch, float(self.bounds[0,1]-self.cell_height))
        return self._finish(approach, goal, action,navigator)

    def glide(self, start, goal,navigator=None):
        if self.resources is None or self.glide_dynamics is None:
            return None
        approach = self.departure(start, goal)
        if approach is None:
            return None
        launch=np.asarray(approach[-1])
        direction = (goal-launch)[[0,2]]
        # Both branches propagate forward. A natural landing can be connected
        # by real ground navigation; attack descent bends at the requested XZ.
        proposals = (
            lambda: self.glide_dynamics.attack_descent(self.scene, launch, goal[[0,2]],
                self.resources.usable_stamina, float(self.bounds[0,1]-self.cell_height)),
            lambda: self.glide_dynamics.trajectory(self.scene, launch, direction, self.resources.usable_stamina),
        )
        accepted=[]
        requests=getattr(self.scene,'coverage_requests',set())
        missing=getattr(self.scene,'missing_blocks',set())
        prior_requests,prior_missing=set(requests),set(missing)
        unresolved_requests,unresolved_missing=set(),set()
        for propose in proposals:
            requests.clear();missing.clear()
            action=propose()
            result=self._finish(approach,goal,action,navigator)
            if not requests and not missing and result is not None:
                accepted.append(result)
            else:
                unresolved_requests.update(requests);unresolved_missing.update(missing)
        # An unexamined alternative cannot invalidate an established flight.
        # Only a query with no verified proposal needs more source geometry.
        requests.clear();missing.clear()
        requests.update(prior_requests);missing.update(prior_missing)
        if not accepted:
            requests.update(unresolved_requests);missing.update(unresolved_missing)
        return min(accepted, key=lambda action: action.length, default=None)
