"""Draw saved regional API results on their original movement-window meshes.

Usage: python tools/navigation/render_regional_review.py RESULTS.json OUTPUT
Drawing never changes routes, map facts or game state.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from render_route import plt, draw
from mygi.config import load_settings
from mygi.world.regions import RegionalScenes
from mygi.world.landmarks import load_teleports
from mygi.navigation.neighborhood import NeighborhoodNavigator, covering_anchor


def render(results, output):
    settings=load_settings()
    regions=RegionalScenes(settings)
    output.mkdir(parents=True,exist_ok=True)
    evidence=[]
    for entry in results:
        case,result=entry['case'],entry['result']
        route=result['route'];segments=route['segments']
        if result['origin'] is None:
            portal=next(p for p in load_teleports(settings.data/'teleports.json') if p.id==case['portal_id'])
            origin=np.asarray([portal.arrival_x,portal.arrival_y,portal.arrival_z])
        else:
            origin=np.asarray(result['origin']['xyz'])
        goal=np.asarray(result['requested_goal'])
        size=regions.ground(result['region'])['scope']['block_size']
        key=lambda p:f'{int(p[0]//size)}_{int(p[2]//size)}'
        anchor=covering_anchor(key(origin),key(goal))
        points=np.array([origin,goal]+[p for s in segments for p in s['points']])
        bounds=np.array([points.min(axis=0)-[7,4,7],points.max(axis=0)+[7,5,7]])
        with NeighborhoodNavigator(regions,result['region'],anchor,settings,keys=result['blocks']) as nav:
            fig=plt.figure(figsize=(14,7),layout='constrained')
            for i,(elevation,azimuth) in enumerate(((32,-125),(90,-90))):
                ax=fig.add_subplot(1,2,i+1,projection='3d',computed_zorder=False)
                draw(ax,nav.scene,segments,bounds,elevation,azimuth)
                if not segments:
                    for p,label,color in ((origin,'Teleport start','black'),(goal,'Goal','purple')):
                        ax.scatter(p[0],p[2],p[1],color=color,s=65)
                        ax.text(p[0],p[2],p[1]+1,label,color=color)
                ax.set_title(('Source collision mesh','Top view')[i])
                if i:
                    ax.set_zticks([]);ax.set_zlabel('')
            length='NO ROUTE' if route['length'] is None else f"{route['length']:.1f} m"
            fig.suptitle(f"{case['name']} | {length} | {route['query_ms']/1000:.2f} s\n"
                         'Automatic endpoint-only query | model preview, not game-verified')
            filename=output/(case['name']+'.png')
            fig.savefig(filename,dpi=130,bbox_inches='tight');plt.close(fig)
            evidence.append(dict(case=case['name'],record=result['id'],image=str(filename.resolve()),
                window=anchor,geometry_sha256=nav.metadata['geometry_sha256'],
                navmesh_sha256=nav.metadata['navmesh_sha256'],
                note='Original triangles; clipped without caps. Route overlay lifted 0.08m for visibility.'))
    (output/'source.json').write_text(json.dumps(evidence,indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    render(json.loads(args.results.read_text(encoding='utf-8')),args.output)
