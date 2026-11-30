"""Continuous model adapter over selected original sources.

Explicit keys have no size limit. Anchors remain an offline storage-batch
convenience. Search sees joined ground components and original triangles.
"""
from collections import OrderedDict
from contextlib import ExitStack
from copy import deepcopy
import hashlib
import json

import numpy as np

from mygi.world.geometry import TriangleScene
from .atlas import NavigationMap
from .boundaries import WalkBoundaries
from .ground import GroundNavigator, GroundRoute
from .route import Connection, walking_segment
from .ground_surface import GroundSurface
from .coverage import CoveredScene
from .limits import SearchLimits

REVISION='covered-continuous-surface-8'


def window_metadata(builds, seams=()):
    metadata=deepcopy(next(iter(builds.values())))
    for field in ('geometry_sha256','navmesh_sha256','exclusions_sha256'):
        metadata[field]=hashlib.sha256(json.dumps([REVISION,
            [(key,build[field]) for key,build in builds.items()],
            list(seams) if field=='navmesh_sha256' else []]).encode()).hexdigest()
    metadata['bounds']=[np.min([b['bounds'][0] for b in builds.values()],axis=0).tolist(),
                        np.max([b['bounds'][1] for b in builds.values()],axis=0).tolist()]
    metadata['exclusions']=[e for b in builds.values() for e in b.get('exclusions',[])]
    return metadata


def window_description(regions,region,anchor,keys=None):
    ground=regions.ground(region)
    available={b['key'] for b in ground['blocks'] if b['status']=='built_candidate'}
    builds={k:regions.layer_directory(region,k)[1] for k in (sorted(keys) if keys is not None else window_keys(anchor,available))}
    if not builds:raise ValueError('Empty movement-map window')
    seams=[s for s in ground['seams'] if all(k in builds for k in s['blocks'])]
    return builds,window_metadata(builds,seams)


def window_keys(anchor, available):
    x,z=map(int,anchor.split('_'))
    return tuple(k for i in range(x,x+2) for j in range(z,z+2)
                 if (k:=f'{i}_{j}') in available)


def covering_anchor(a,b):
    x,z=map(int,a.split('_'));u,v=map(int,b.split('_'))
    return f'{min(x,u)}_{min(z,v)}' if abs(x-u)<=1 and abs(z-v)<=1 else None


class WindowBoundaries(WalkBoundaries):
    def __init__(self, nav):
        super().__init__(nav)
        self.nav=nav
        self.component_cache={}
        self.local_component_cache={}
        self.local={key:WalkBoundaries(value) for key,value in nav.maps.items()}
        self.labels_by_block={}
        cursor=0
        for key,local in self.local.items():
            self.labels_by_block[key]={int(label):int(self.labels[cursor+i])
                for i,label in enumerate(local.labels)}
            cursor+=len(local.labels)

    def component(self, point):
        identity=tuple(point)
        if identity in self.component_cache:return self.component_cache[identity]
        key=self.nav.owner(point)
        label=self.labels_by_block[key][self.local[key].component(point)]
        self.component_cache[identity]=label
        return label

    def local_component(self,point):
        identity=tuple(point)
        if identity in self.local_component_cache:return self.local_component_cache[identity]
        key=self.nav.owner(point)
        label=self.local[key].component(point)
        self.local_component_cache[identity]=label
        return label

    def interior_samples(self):
        # Source overlap is retained for collision checks, but every floor
        # sample has one storage owner. Duplicate overlap polygons otherwise
        # introduce labels that disagree with the endpoint support query.
        indices=[i for i,p in enumerate(self.centers)
                 if self.nav.surface.rows[i]['owner']==self.nav.owner(p)]
        return self.centers[indices],self.labels[indices]

    def prime_components(self,points):
        groups={}
        for p in points:
            if tuple(p) not in self.local_component_cache:groups.setdefault(self.nav.owner(p),set()).add(tuple(p))
        for key,group in groups.items():
            rows=list(group);local=self.local[key]
            mesh,owners=local.surfaces
            _,_,faces=mesh.nearest.on_surface(np.asarray(rows))
            for p,face in zip(rows,faces):
                label=int(local.labels[owners[face]])
                self.local_component_cache[p]=label
                self.component_cache[p]=self.labels_by_block[key][label]

    def samples(self, component, spacing=1.):
        # Sample original per-block boundaries, retaining each block's stable
        # labels while discarding the overlap owned by its neighbour.
        found=[]
        for key,labels in self.labels_by_block.items():
            for local,global_label in labels.items():
                if global_label==component:
                    rows=self.local[key].samples(local,spacing)
                    found.extend(rows[np.asarray([self.nav.owner(p)==key for p in rows],dtype=bool)])
        return np.asarray(found).reshape(-1,3)

    def launches(self, component, spacing=1.):
        found=[]
        for key,labels in self.labels_by_block.items():
            for local,global_label in labels.items():
                if global_label==component:
                    rows=self.local[key].launches(local,spacing)
                    found.extend(rows[np.asarray([self.nav.owner(p[:3])==key for p in rows],dtype=bool)])
        return np.asarray(found).reshape(-1,5)

    def nearby_landings(self, point, radius):
        rows=super().nearby_landings(point,radius)
        self.prime_components([p for _,_,p in rows])
        return [(i,self.component(p),p) for i,_,p in rows]


class NeighborhoodNavigator:
    def __init__(self, regions, region, anchor, settings, *, navigation_map=None,keys=None):
        self.region=region
        self.stack=ExitStack()
        self.maps=OrderedDict()
        ground=regions.ground(region)
        blocks={b['key']:b for b in ground['blocks'] if b['status']=='built_candidate'}
        self.size=ground['scope']['block_size']
        self.keys=tuple(sorted(keys)) if keys is not None else window_keys(anchor,blocks)
        if not self.keys:raise ValueError('Empty movement-map window')
        try:
            for key in self.keys:
                directory,_=regions.layer_directory(region,key)
                self.maps[key]=self.stack.enter_context(GroundNavigator(directory,settings=settings))
            self.metadata=window_metadata({k:n.metadata for k,n in self.maps.items()},
                [s for s in ground['seams'] if all(k in self.maps for k in s['blocks'])])
            if any(n.metadata['profile']!=self.metadata['profile'] for n in self.maps.values()):
                raise ValueError('Movement window contains incompatible body profiles')
            if navigation_map is not None:
                self.scene=navigation_map.scene
                self.boundaries=navigation_map.boundaries
                self.boundaries.nav=self
                self.seams=tuple(c for c in navigation_map.seed_connections if c.action.mode=='walk')
                self.surface=navigation_map.surface
                self.surface.maps=self.maps
                self.coverage_frontiers=navigation_map.coverage_frontiers
                return
            self.scene=CoveredScene.__new__(CoveredScene)
            self.scene.configure_coverage(ground,self.keys)
            self.scene.kind='assembled_static_world'
            self.scene.index=dict(kind=self.scene.kind,activation='assembled_static_world',tiles=[])
            self.scene.loaded={}
            for key,nav in self.maps.items():
                scene=TriangleScene.from_navigation(nav.directory)
                for tile in scene.index['tiles']:
                    name=key+'/'+tile['file']
                    self.scene.loaded[name]=scene._tile(tile)
                    self.scene.index['tiles'].append(dict(tile,file=name))
            joins=[]
            for seam in ground['seams']:
                if seam['status']!='connected' or not all(k in self.maps for k in seam['blocks']):continue
                a,b=seam['blocks']
                for portal in seam['portals']:
                    p,q=list(portal['xyz']),list(portal['xyz'])
                    p[seam['axis']]-=.25;q[seam['axis']]+=.25
                    joins.append((a,b,p,q))
            self.surface=GroundSurface(self.maps,joins)
            self.boundaries=WindowBoundaries(self)
            pending=[]
            for seam in ground['seams']:
                if seam['status']!='connected':continue
                a,b=seam['blocks']
                if (a in self.maps)==(b in self.maps):continue
                owner,missing=(a,b) if a in self.maps else (b,a)
                for portal in seam['portals']:
                    point=list(portal['xyz'])
                    point[seam['axis']]+=-.25 if owner==a else .25
                    pending.append((tuple(point),missing))
            self.boundaries.prime_components([p for _,_,a,b in joins for p in (a,b)]+[p for p,_ in pending])
            self.coverage_frontiers=[(self.boundaries.component(p),p,key) for p,key in pending]
            self.seams=[]
            for a,b,p,q in joins:
                    for first,last in ((p,q),(q,p)):
                        action=walking_segment(GroundRoute('complete',(tuple(first),tuple(last)),0.,
                            float(np.linalg.norm(np.asarray(first)-last)),corners=(tuple(first),tuple(last))))
                        self.seams.append(Connection(self.boundaries.component(first),self.boundaries.component(last),action))
        except BaseException:
            self.close();raise

    def owner(self,p):
        key=f'{int(p[0]//self.size)}_{int(p[2]//self.size)}'
        if key in self.maps:return key
        return min(self.maps,key=lambda k:np.linalg.norm(np.maximum(np.maximum(
            np.asarray(self.maps[k].metadata['bounds'][0])-p,
            np.asarray(p)-self.maps[k].metadata['bounds'][1]),0)))

    def topology(self):
        return self.surface.topology()

    def route(self,a,b,**kwargs):
        first,last=self.owner(a),self.owner(b)
        return self.surface.route(first,last,a,b,**kwargs)

    def routes(self,pairs,**kwargs):
        pairs=list(pairs);result=[None]*len(pairs);groups={}
        for i,(a,b) in enumerate(pairs):
            key=self.owner(a)
            if key!=self.owner(b):result[i]=self.route(a,b,**kwargs)
            else:groups.setdefault(key,[]).append((i,a,b))
        for key,rows in groups.items():
            for (i,a,b),route in zip(rows,self.maps[key].routes([(a,b) for _,a,b in rows],**kwargs)):
                if route.status!='complete' and len(self.maps)>1:
                    route=self.surface.route(key,key,a,b,**kwargs)
                result[i]=route
        return tuple(result)

    def support_layers(self,xz):
        key=self.owner([xz[0],0.,xz[1]])
        return self.maps[key].support_layers(xz)

    def surface_medium(self,p):return self.maps[self.owner(p)].surface_medium(p)

    def follow_ground(self,previous,xz,**kwargs):
        key=self.owner([xz[0],previous[1],xz[1]])
        return self.maps[key].follow_ground(previous,xz,**kwargs)

    def close(self):self.stack.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()

    def fact_signature(self,limits,cache,resources=None):
        paths=[cache/(NavigationMap.fingerprint(nav.metadata,SearchLimits(),resources)+'.json') for nav in self.maps.values()]
        paths.extend(sorted((cache.parent/'motion-facts').glob(self.region+'-*.json')))
        return tuple((str(p),p.stat().st_mtime_ns,p.stat().st_size) for p in paths if p.exists())

    def seed_connections(self,limits,cache,resources=None):
        """Import current block facts, including discoveries after window creation."""
        seeds=list(self.seams)
        from .facts import load_facts
        imported=[Connection(0,0,action) for action in load_facts(cache.parent/'motion-facts',
            self.region,NavigationMap.fact_revision(resources),self.maps,self.size)]
        for key,nav in self.maps.items():
            connections,_=NavigationMap.prepared_connections(nav.metadata,SearchLimits(),cache,resources)
            imported.extend(connections)
        imported=list({(c.action.mode,c.action.points):c for c in imported}.values())
        points=list(dict.fromkeys(p for c in imported for p in (c.action.points[0],c.action.points[-1])))
        supports=dict(zip(points,self.routes([(p,p) for p in points],
                             horizontal_tolerance=.25,vertical_tolerance=.4)))
        self.boundaries.prime_components(points)
        for i,c in enumerate(imported):
            # Local maps include an overlap. A completed action in that
            # band stays valid; only its floor ownership is remapped.
            first,last=c.action.points[0],c.action.points[-1]
            if any(supports[p].status!='complete' for p in (first,last)):continue
            seeds.append(Connection(self.boundaries.component(first),self.boundaries.component(last),c.action))
        return tuple(seeds)

    def atlas(self,limits,cache,resources=None):
        atlas=NavigationMap(self,limits,cache,boundaries=self.boundaries,scene=self.scene,
                            connections=self.seed_connections(limits,cache,resources),resources=resources)
        atlas.surface=self.surface
        atlas.coverage_frontiers=self.coverage_frontiers
        return atlas
