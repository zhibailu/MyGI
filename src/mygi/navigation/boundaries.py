"""Ground topology and continuous boundary queries."""
from collections import defaultdict
from functools import cached_property
import numpy as np
from scipy.spatial import cKDTree
import trimesh


class WalkBoundaries:
    def __init__(self, body):
        self.profile=body.metadata['profile']
        topology=body.topology()
        self.polygons=[np.array(p['vertices'],dtype=float) for p in topology]
        parent=list(range(len(self.polygons)))

        def root(i):
            while parent[i]!=i:
                parent[i]=parent[parent[i]];i=parent[i]
            return i

        references={p['reference']:i for i,p in enumerate(topology)}
        edges=defaultdict(list)
        for i,row in enumerate(topology):
            for ref in row['neighbours']:
                parent[root(i)]=root(references[ref])
            poly=self.polygons[i]
            for edge in row['boundaries']:
                a,b=poly[edge],poly[(edge+1)%len(poly)]
                edges[(tuple(a),tuple(b))].append(i)
        self.labels=np.array([root(i) for i in range(len(parent))])
        self.centers=np.array([p.mean(axis=0) for p in self.polygons])
        self.tree=cKDTree(self.centers)
        self.edges=edges
        self._samples={}
        self.component_cache={}

    @cached_property
    def component_edges(self):
        groups=defaultdict(list)
        for (a,b),ids in self.edges.items():
            if len(ids)==1:
                groups[int(self.labels[ids[0]])].append((a,b,ids[0]))
        return groups

    @cached_property
    def surfaces(self):
        triangles=[];owners=[]
        for i,poly in enumerate(self.polygons):
            for j in range(1,len(poly)-1):
                triangles.append(poly[[0,j,j+1]]);owners.append(i)
        vertices=np.array(triangles).reshape(-1,3)
        return (trimesh.Trimesh(vertices,np.arange(len(vertices)).reshape(-1,3),process=False),
                np.array(owners))

    def component(self, point):
        self.prime_components([point])
        return self.component_cache[tuple(point)]

    def prime_components(self,points):
        points=list(dict.fromkeys(tuple(p) for p in points if tuple(p) not in self.component_cache))
        if not points:return
        mesh,owners=self.surfaces
        _,_,faces=mesh.nearest.on_surface(np.asarray(points))
        self.component_cache.update((p,int(self.labels[owners[f]])) for p,f in zip(points,faces))

    def interior_samples(self):
        return self.centers,self.labels

    def samples(self, component, spacing=1.):
        key=(int(component),float(spacing))
        if key in self._samples:return self._samples[key]
        points=[]
        for a,b,owner in self.component_edges[component]:
            a,b=np.array(a),np.array(b)
            center=self.centers[owner]
            for t in np.linspace(0,1,max(2,int(np.linalg.norm((b-a)[[0,2]])/spacing)+1)):
                point=a+t*(b-a)
                inward=center-point
                point+=inward*min(1.,.15/max(.001,np.linalg.norm(inward)))
                points.append(point)
        self._samples[key]=np.unique(np.round(points,5),axis=0)
        return self._samples[key]

    def launches(self, component, spacing=1.):
        """Boundary feet and outward directions, independent of any destination.

        Recast erodes floors by the body radius. The edge normal points from
        that supported floor into the wall/air to inspect, not toward a guessed
        landing. Keep distinct corners even when their feet coincide.
        """
        rows=[]
        for a,b,owner in self.component_edges[component]:
            a,b=np.asarray(a),np.asarray(b)
            edge=(b-a)[[0,2]]
            length=np.linalg.norm(edge)
            if length<1e-6:continue
            outward=np.array([-edge[1],edge[0]])/length
            center=self.centers[owner]
            if np.dot(outward,(center-(a+b)/2)[[0,2]])>0:outward=-outward
            for t in np.linspace(0,1,max(2,int(np.ceil(length/spacing))+1)):
                foot=a+t*(b-a)
                foot[[0,2]]-=outward*.15
                rows.append(np.r_[foot,outward])
        return np.unique(np.round(rows,5),axis=0) if rows else np.empty((0,5))

    def heading_launches(self,component,start,goal):
        """Exact floor-boundary crossings of the requested XZ sight line.

        These add query-specific entrances between regular samples. They are
        proposals only: ground approach, contact and body clearance still apply.
        The inward offset is the same existing navigation-edge erosion nudge.
        """
        edges=self.component_edges[component]
        if not edges:return np.empty((0,5))
        starts=np.asarray([a for a,b,owner in edges]);ends=np.asarray([b for a,b,owner in edges])
        delta=(ends-starts)[:,[0,2]]
        origin=np.asarray(start)[[0,2]];heading=np.asarray(goal)[[0,2]]-origin
        cross=lambda a,b:a[...,0]*b[...,1]-a[...,1]*b[...,0]
        denominator=cross(heading,delta)
        valid=np.abs(denominator)>1e-12
        safe=np.where(valid,denominator,1.)
        relative=starts[:,[0,2]]-origin
        t=cross(relative,delta)/safe;u=cross(relative,heading)/safe
        valid&=(t>=0)&(t<=1)&(u>=0)&(u<=1)
        ids=np.flatnonzero(valid)
        if not len(ids):return np.empty((0,5))
        feet=starts[ids]+u[ids,None]*(ends-starts)[ids]
        outward=np.column_stack([delta[ids,1],-delta[ids,0]])
        outward/=np.linalg.norm(outward,axis=1)[:,None]
        centers=self.centers[[edges[i][2] for i in ids]]
        inward=(centers-feet)[:,[0,2]]
        outward[np.einsum('ij,ij->i',outward,inward)>0]*=-1
        feet[:,[0,2]]-=outward*.15
        return np.column_stack([feet,outward])

    @cached_property
    def landing_spans(self):
        """Continuous ground boundary intervals, not sparse landing targets."""
        segments=[];centers=[];labels=[]
        for (a,b),ids in self.edges.items():
            if len(ids)!=1:continue
            segments.append([a,b]);centers.append(self.centers[ids[0]])
            labels.append(int(self.labels[ids[0]]))
        segments=np.asarray(segments).reshape(-1,2,3)
        bounds=np.stack([segments.min(axis=1)-.15,segments.max(axis=1)+.15],axis=1)
        tree=trimesh.util.bounds_tree(bounds) if len(bounds) else None
        return segments,np.asarray(centers),np.asarray(labels),tree

    def nearby_landings(self, point, radius):
        """Project onto nearby boundary spans and nudge into supported ground.

        A wall trace between two 3m-spaced samples must not lose a usable rim.
        Detour still confirms exact support before a connector is accepted.
        """
        segments,centers,labels,tree=self.landing_spans
        if tree is None:return []
        ids=np.asarray(list(tree.intersection(np.r_[point-radius,point+radius])),dtype=int)
        if not len(ids):return []
        a=segments[ids,0];delta=segments[ids,1]-a
        length2=np.einsum('ij,ij->i',delta,delta)
        t=np.clip(np.einsum('ij,ij->i',point-a,delta)/np.maximum(length2,1e-12),0.,1.)
        feet=a+t[:,None]*delta
        inward=centers[ids]-feet
        feet+=inward*np.minimum(1.,.15/np.maximum(np.linalg.norm(inward,axis=1),.001))[:,None]
        distance=np.linalg.norm(feet-point,axis=1)
        return [(int(ids[i]),int(labels[ids[i]]),feet[i])
                for i in np.argsort(distance,kind='stable') if distance[i]<=radius]
