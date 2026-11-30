"""Place resolved collision prefabs using actual sector instance transforms.

This is an explicit experimental snapshot of serialized placements. Activation
flags remain in the provenance; this cache is never labelled constant world.
"""

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import struct

import numpy as np

from mygi.world.geometry import ClientGeometryAssets


from mygi.world.transforms import placement_matrix


def build(resources: Path, output: Path, *, omitted_rotation='reject'):
    if omitted_rotation not in ('reject','identity_candidate'):
        raise ValueError('Unknown omitted rotation policy')
    request=json.loads((resources/'resources.json').read_text(encoding='utf-8'))
    assets=ClientGeometryAssets([resources/e['directory'] for e in request['exports']])
    templates={}
    rejected={}
    for resource_hash,target in request['targets'].items():
        key=target['cab'].lower()
        cab=assets.cabs[key]
        objects={o['id']:o for o in cab['objects']}
        pieces=[]
        try:
            if objects.get(target['path'],{}).get('type')!='GameObject':
                raise ValueError('Resource target is not a collision prefab GameObject')
            root=assets.transform_for_go(key,target['path'])
            for component in cab['objects']:
                if component['type']!='MeshCollider':continue
                raw=(assets.directories[key]/cab['fileName']/f"{component['id']}.raw").read_bytes()
                fid,gid=struct.unpack_from('<iq',raw)
                if fid!=0:raise ValueError('External collider GameObject')
                transform=assets.transform_for_go(key,gid)
                ancestor=transform
                seen=set()
                while ancestor['id']!=root['id']:
                    if ancestor['id'] in seen:raise ValueError('Prefab transform cycle')
                    seen.add(ancestor['id'])
                    p=ancestor['parent']
                    if p['m_FileID']!=0 or not p['m_PathID']:
                        raise ValueError('Collider outside resource root')
                    ancestor=assets.transforms(key)[p['m_PathID']]
                pieces.append(assets.piece(key,objects[gid]['name'],(0,0),'collision',placement='prefab_local'))
            if not pieces:raise ValueError('No supported mesh colliders')
            templates[int(resource_hash)]=pieces
        except (ValueError,KeyError) as error:
            rejected[resource_hash]=str(error)
    vertices,faces,pieces=[],[],[]
    skipped=Counter()
    count=0
    for instance in request['instances']:
        recipe=request['recipes'].get(str(instance['resource_key32']))
        resource_hashes={recipe['tail_references'][0]} if recipe else set()
        if recipe:resource_hashes.update(recipe['references'])
        if instance['resource_key64'] and instance['reference_flags']&2:
            resource_hashes.add(instance['resource_key64'])
        resource_hashes.intersection_update(templates)
        if not resource_hashes:
            skipped['no_supported_collision_prefab']+=1;continue
        rotation=instance['rotation_euler']
        rotation_source='explicit'
        if rotation is None and omitted_rotation=='identity_candidate' and not instance['fields']&32:
            rotation=[0.,0.,0.]
            rotation_source='omitted_identity_candidate'
        if rotation is None or any(instance[k] is None for k in ('position','scale')):
            skipped['incomplete_explicit_transform']+=1;continue
        matrix=placement_matrix(instance['position'],rotation,instance['scale'])
        for resource,piece in ((r,p) for r in resource_hashes for p in templates[r]):
            v=piece.vertices@matrix[:3,:3].T+matrix[:3,3]
            f=piece.faces.copy()
            if np.linalg.det(matrix[:3,:3])<0:f=f[:,::-1]
            vertices.append(v);faces.append(f+count);count+=len(v)
            pieces.append(dict(name=f"{piece.name} instance:{instance['instance_key']} group:{instance['group_key']}",
                triangles=len(f),resource_hash=resource,instance=instance,mesh_cab=piece.mesh_cab,
                mesh_id=piece.mesh_id,component_cab=piece.component_cab,component_id=piece.component_id,
                reference_offset=piece.reference_offset,scene_group=str(instance['group_key']),
                placement_rotation_euler=rotation,rotation_source=rotation_source))
    if not vertices:raise ValueError('No fully resolved instance collision triangles')
    output.mkdir(parents=True,exist_ok=False)
    vertices=np.concatenate(vertices);faces=np.concatenate(faces)
    np.savez_compressed(output/'instances.npz',vertices=vertices,faces=faces)
    index=dict(kind='instance_collision',activation='explicit_candidate_snapshot',
        frame='Unity Teyvat XYZ; Y up',resources=str(resources.resolve()),
        activation_resolved=False,omitted_rotation=omitted_rotation,tiles=[dict(file='instances.npz',
            bounds=[vertices.min(axis=0).tolist(),vertices.max(axis=0).tolist()],pieces=pieces)],
        skipped=dict(skipped),rejected_prefabs=rejected)
    (output/'index.json').write_text(json.dumps(index),encoding='utf-8')
    return dict(instances=len({p['instance']['byte_offset'] for p in pieces}),
        pieces=len(pieces),triangles=len(faces),prefabs=len(templates),
        skipped=dict(skipped),rejected_prefabs=rejected)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('resources',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--omitted-rotation',choices=('reject','identity_candidate'),default='reject')
    args=parser.parse_args()
    print(json.dumps(build(args.resources,args.output,omitted_rotation=args.omitted_rotation),indent=2))
