"""Legacy continuous ground queries over polygon topology and verified joins.

Storage ownership is confined here. A polygon corridor is found once, then
refined by the original native funnel in each contiguous source passage.
No Cartesian product of ground entrances is constructed.
"""
from heapq import heappop, heappush
from itertools import count
from time import perf_counter

import numpy as np
import trimesh
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .ground import GroundRoute


class GroundSurface:
    def __init__(self, maps, joins):
        self.maps=maps
        self.rows=[];self.offsets={};self.lookup={}
        self.meshes={}
        self.locations={}
        for key,nav in maps.items():
            rows=nav.topology();self.offsets[key]=len(self.rows)
            vertices=[];owners=[]
            for row in rows:
                i=len(self.rows);self.lookup[key,row['reference']]=i
                self.rows.append(dict(row,owner=key))
                poly=np.asarray(row['vertices'])
                for j in range(1,len(poly)-1):
                    vertices.extend(poly[[0,j,j+1]]);owners.append(i)
            vertices=np.asarray(vertices)
            self.meshes[key]=(trimesh.Trimesh(vertices,np.arange(len(vertices)).reshape(-1,3),process=False),np.array(owners))
        self.centers=np.array([np.mean(r['vertices'],axis=0) for r in self.rows])
        self.adjacency=[{} for _ in self.rows]
        for i,row in enumerate(self.rows):
            for ref in row['neighbours']:
                self.adjacency[i][self.lookup[row['owner'],ref]]=None
        self.joins=[]
        # Resolve all seam endpoints together. Thousands of independent
        # nearest-surface calls otherwise dominate a cold model query.
        grouped={}
        for first,last,p,q in joins:
            grouped.setdefault(first,[]).append(p);grouped.setdefault(last,[]).append(q)
        for key,points in grouped.items():
            mesh,owners=self.meshes[key]
            _,_,faces=mesh.nearest.on_surface(np.asarray(points))
            self.locations.update(((key,tuple(p)),int(owners[face])) for p,face in zip(points,faces))
        for first,last,p,q in joins:
            i,j=self.locate(first,p),self.locate(last,q)
            self.adjacency[i][j]=(tuple(p),tuple(q))
            self.adjacency[j][i]=(tuple(q),tuple(p))
            self.joins.append((i,j,tuple(p),tuple(q)))
        self.cache={}
        edges=[(i,j) for i,row in enumerate(self.adjacency) for j in row]
        indices=np.asarray(edges,dtype=int).reshape(-1,2)
        graph=csr_matrix((np.ones(len(indices)),(indices[:,0],indices[:,1])),shape=(len(self.rows),len(self.rows)))
        _,self.components=connected_components(graph,directed=False)

    def locate(self,key,point):
        identity=(key,tuple(point))
        if identity in self.locations:return self.locations[identity]
        mesh,owners=self.meshes[key]
        _,_,faces=mesh.nearest.on_surface(np.asarray(point).reshape(1,3))
        result=int(owners[faces[0]])
        self.locations[identity]=result
        return result

    def topology(self):
        return [dict(row,reference=i,neighbours=list(self.adjacency[i])) for i,row in enumerate(self.rows)]

    def route(self,first,last,a,b,**tolerances):
        identity=(tuple(a),tuple(b),tuple(sorted(tolerances.items())))
        if identity in self.cache:return self.cache[identity]
        began=perf_counter()
        if first==last:
            result=self.maps[first].route(a,b,**tolerances)
            if result.status=='complete':
                self.cache[identity]=result;return result
        # Ground endpoints must be on their actual supporting surfaces.
        sa=self.maps[first].route(a,a,**tolerances)
        sb=self.maps[last].route(b,b,**tolerances)
        if sa.status!='complete' or sb.status!='complete':return GroundRoute('endpoint_not_on_surface',(),0.)
        a,b=np.asarray(sa.points[0]),np.asarray(sb.points[0])
        source,target=self.locate(first,a),self.locate(last,b)
        if self.components[source]!=self.components[target]:
            result=GroundRoute('disconnected',(),(perf_counter()-began)*1000)
            self.cache[identity]=result;return result
        serial=count();queue=[(0.,next(serial),source)];best={source:0.};previous={}
        while queue:
            _,_,node=heappop(queue)
            if node==target:break
            for other in self.adjacency[node]:
                cost=best[node]+float(np.linalg.norm(self.centers[node]-self.centers[other]))
                if cost<best.get(other,float('inf')):
                    best[other]=cost;previous[other]=node
                    heappush(queue,(cost+float(np.linalg.norm(self.centers[other]-self.centers[target])),next(serial),other))
        else:
            result=GroundRoute('disconnected',(),(perf_counter()-began)*1000)
            self.cache[identity]=result;return result
        nodes=[target]
        while nodes[-1]!=source:nodes.append(previous[nodes[-1]])
        nodes.reverse();points=[];corners=[];length=0.;foot=a;owner=first
        def append(route):
            nonlocal length
            if route.status!='complete':raise ValueError('Verified ground corridor failed native refinement')
            points.extend(route.points if not points else route.points[1:])
            corners.extend(route.corners if not corners else route.corners[1:])
            length+=route.length
        for i,j in zip(nodes,nodes[1:]):
            join=self.adjacency[i][j]
            if join is None:continue
            p,q=join
            append(self.maps[owner].route(foot,p,**tolerances))
            points.append(q);corners.append(q);length+=float(np.linalg.norm(np.asarray(q)-p))
            owner=self.rows[j]['owner'];foot=q
        append(self.maps[owner].route(foot,b,**tolerances))
        result=GroundRoute('complete',tuple(points),(perf_counter()-began)*1000,length,
                           corners=tuple(corners))
        self.cache[identity]=result
        return result
