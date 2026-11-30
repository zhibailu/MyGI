"""Shared window assembly for source preparation and sealed runtime blocks."""
from functools import lru_cache


class DisplayWindows:
    @lru_cache(maxsize=2)
    def assembled(self,region,keys,fingerprint):
        """In-memory display manifest; source meshes are shared, never copied."""
        if not keys or len(keys)!=len(set(keys)):
            raise ValueError('A display window requires distinct block keys')
        windows=[self.prepared_window(region,key) for key in keys]
        bounds=[[min(w[0]['bounds'][0][i] for w in windows) for i in range(3)],
                [max(w[0]['bounds'][1][i] for w in windows) for i in range(3)]]
        meshes={};objects={};assets={};issues=[]
        for key,(doc,rows,files,_) in zip(keys,windows):
            issues.extend(doc['issues'])
            for obj in rows:
                # Original pN identifiers are stable across local windows.
                unique=f'{key}-{obj["id"]}' if obj['layer']=='terrain' else obj['id']
                mesh_id=f'{key}-{obj["mesh"]}' if obj['layer']=='terrain' else obj['mesh']
                objects[unique]=dict(obj,id=unique,mesh=mesh_id)
                meshes[mesh_id]=doc['meshes'][obj['mesh']]
                assets[mesh_id]=files[obj['mesh']]
        summary=dict(objects=len(objects),meshes=len(meshes),chunks=1,
            rendered_instances=sum(o['layer']=='render' for o in objects.values()),
            triangles=sum(meshes[o['mesh']]['triangles'] for o in objects.values()))
        ref=dict(id='~'.join(keys),title=f'蒙德 · 路线窗口 · {len(keys)} 块',
            bounds=bounds,kind='prepared_world_window',metadata_sha256=fingerprint,
            geometry_sha256=fingerprint,navmesh_sha256=fingerprint,sources=[],
            execution_blockers=['区域路线预览'],profile=windows[0][3]['profile'],
            navigation_ready=True,summary=summary)
        doc=dict(schema=1,id=ref['id'],title=ref['title'],bounds=bounds,
            focus=[(bounds[0][i]+bounds[1][i])/2 for i in range(3)],meshes=meshes,
            chunks=dict(window=dict(bounds=bounds,objects=len(objects))),issues=issues,
            coverage=[w[0]['bounds'] for w in windows],summary=summary)
        return doc,list(objects.values()),assets,ref

    def display_window(self,region,selection):
        return self.assembled(region,tuple(selection.split('~')),self.display_fingerprint(region))
