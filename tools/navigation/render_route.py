"""Render a saved production route against its checksum-verified source mesh.

Usage: python tools/navigation/render_route.py PLAN.json NAV_DIRECTORY OUTPUT_DIRECTORY
The renderer never repairs geometry, changes a route or acquires the game.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from mygi.world.geometry import TriangleScene


COLORS = dict(walk='#1464d2', climb='#df520d', drop='#9452c4', glide='#019979')
PHASE_COLORS=dict(attach='#148d65',ascend='#df520d',mantle='#9137bd',
                  depart='#1464d2',glide='#019979',attack_descent='#9452c4',land='#1464d2')


def crop_triangles(triangles, bounds):
    """Clip drawing polygons only; preserve surfaces and leave the crop open."""
    inside=np.all((triangles>=bounds[0]) & (triangles<=bounds[1]),axis=(1,2))
    result=list(triangles[inside])
    for triangle in triangles[~inside]:
        polygon=list(triangle)
        for axis in range(3):
            for level,sign in ((bounds[0,axis],1),(bounds[1,axis],-1)):
                clipped=[]
                for a,b in zip(polygon,polygon[1:]+polygon[:1]):
                    da,db=sign*(a[axis]-level),sign*(b[axis]-level)
                    if da>=0:clipped.append(a)
                    if (da>=0)!=(db>=0):clipped.append(a+(b-a)*da/(da-db))
                polygon=clipped
                if not polygon:break
            if not polygon:break
        for j in range(1,len(polygon)-1):
            result.append([polygon[0],polygon[j],polygon[j+1]])
    return np.asarray(result).reshape(-1,3,3)


def draw(ax, scene, segments, bounds, elevation, azimuth):
    region = scene.region(bounds)
    # Crop intersecting triangles at the view box without adding caps or
    # synthesizing missing ground. Large terrain faces must not cover labels.
    triangles = crop_triangles(region.vertices[region.faces],bounds)[:, :, [0, 2, 1]]
    # Keep every source face in the crop; normals only control illumination.
    normals = np.cross(triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,0])
    normals /= np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-12)
    shade = .45+.45*np.abs(normals@np.array([.25,-.5,.83]))
    rgba = np.column_stack([shade*.92,shade*.96,shade,np.full(len(shade),.65)])
    ax.add_collection3d(Poly3DCollection(triangles,facecolors=rgba,linewidths=0,
                                       rasterized=True,zsort='average',zorder=1))
    labels = set()
    for segment in segments:
        p = np.asarray(segment['points'])[:,[0,2,1]]
        label = segment['mode'] if segment['mode'] not in labels else None
        labels.add(segment['mode'])
        # Small display-only lift prevents coincident floor z-fighting.
        ax.plot(p[:,0],p[:,1],p[:,2]+.08,color=COLORS[segment['mode']],
                linewidth=2.8,label=label,zorder=3)
        for phase in segment.get('phases',[]):
            q=np.asarray(phase['points'])[:,[0,2,1]]
            ax.scatter(*q[[0,-1]].T,color=COLORS[segment['mode']],s=10,zorder=3)
            if len(segments)==1 or phase['kind']=='attack_descent':
                label=phase['kind'] if phase['kind'] not in labels else None
                labels.add(phase['kind'])
                ax.plot(q[:,0],q[:,1],q[:,2]+.08,color=PHASE_COLORS[phase['kind']],
                        linewidth=3.3,zorder=4,label=label)
        if segment['mode']=='climb':
            # Upright body axes make overhang/head clearance directly visible.
            distance=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
            chosen=np.unique(np.searchsorted(distance,np.arange(0.,distance[-1],2.)))
            for point in p[chosen]:
                ax.plot([point[0]]*2,[point[1]]*2,[point[2],point[2]+1.8],
                        color='#ffcd35',linewidth=1.2,zorder=3)
    if segments:
        for point,label,color,marker in ((segments[0]['points'][0],'Teleport start','#111111','o'),
                (segments[-1]['points'][-1],'Goal','#8b228d','*')):
            x,y,z=point
            ax.scatter(x,z,y+.2,color=color,marker=marker,s=55,zorder=5)
            ax.text(x,z,y+1.5,label,color=color,zorder=5,fontsize=9)
    ax.set(xlim=bounds[:,0],ylim=bounds[:,2],zlim=bounds[:,1],
           xlabel='World X',ylabel='World Z',zlabel='Height Y')
    extent=(bounds[1]-bounds[0])[[0,2,1]]
    ax.set_box_aspect(extent)
    ax.view_init(elev=elevation,azim=azimuth)
    ax.set_proj_type('ortho')
    ax.legend(loc='upper left')


def render(plan_path, nav_directory, output, verdict):
    plan=json.loads(plan_path.read_text(encoding='utf-8'))
    metadata=json.loads((nav_directory/'build.json').read_text(encoding='utf-8'))
    if plan['scene']['navmesh_sha256']!=metadata['navmesh_sha256']:
        raise ValueError('Plan and drawing source have different navigation fingerprints')
    segments=plan['route']['segments']
    if not segments:
        raise ValueError('Plan contains no route to render')
    scene=TriangleScene.from_navigation(nav_directory)
    output.mkdir(parents=True,exist_ok=True)
    points=np.asarray([p for s in segments for p in s['points']])
    bounds=np.array([points.min(axis=0)-[7,4,7],points.max(axis=0)+[7,5,7]])
    fig=plt.figure(figsize=(17,8),layout='constrained')
    for i,(elevation,azimuth) in enumerate(((35,-125),(90,-90))):
        ax=fig.add_subplot(1,2,i+1,projection='3d',computed_zorder=False)
        draw(ax,scene,segments,bounds,elevation,azimuth)
        ax.set_title(('Source mesh + automatic route','Top view')[i])
        if i==1:
            ax.set_zticks([])
            ax.set_zlabel('')
    fig.suptitle(verdict+' | X-ray route overlay | not game-verified')
    fig.savefig(output/'overview.png',dpi=160);plt.close(fig)
    climbs=[s for s in segments if s['mode']=='climb']
    for i,segment in enumerate(climbs):
        p=np.asarray(segment['points'])
        bounds=np.array([p.min(axis=0)-[4,2,4],p.max(axis=0)+[4,3,4]])
        fig=plt.figure(figsize=(16,8),layout='constrained')
        for j,(elevation,azimuth) in enumerate(((12,-125),(12,-35))):
            ax=fig.add_subplot(1,2,j+1,projection='3d',computed_zorder=False)
            draw(ax,scene,[segment],bounds,elevation,azimuth)
            ax.set_title(f'Climb {i+1} | attach / ascend / mantle | view {j+1}')
        fig.suptitle(verdict+' | X-ray route overlay | not game-verified')
        fig.savefig(output/f'climb-{i+1}.png',dpi=160);plt.close(fig)
    (output/'source.json').write_text(json.dumps(dict(plan=str(plan_path.resolve()),
        navigation=str(nav_directory.resolve()),geometry_sha256=metadata['geometry_sha256'],verdict=verdict,
        note='Source triangles clipped at crop bounds, no caps or simplification. X-ray line overlay lifted 0.08m.'),
        indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan',type=Path)
    parser.add_argument('navigation',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--verdict',default='Conditional geometry candidate')
    args=parser.parse_args()
    render(args.plan,args.navigation,args.output,args.verdict)
