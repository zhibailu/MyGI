"""Import display sidecars for explicitly selected source objects, without rebaking geometry."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import struct

import numpy as np
from PIL import Image

from mygi.config import load_settings
from mygi.world.regions import RegionalScenes
from mygi.world.importers.client_exports import ClientExports
from mygi.world.importers.restore_scene import Assets
from mygi.world.importers.physics_components import decode_game_object, UNITY_VERSION


def address(ref):
    return f'{ref[0].lower()}:{ref[1]}'


def resolve(index, wanted):
    """Resolve exact asset addresses, never CABs merely mentioned as externals."""
    wanted={(cab.lower(), int(pid)) for cab,pid in wanted}
    result={}
    needles={str(pid) for _,pid in wanted}
    for line in index.open(encoding='utf-8'):
        if not any(pid in line for pid in needles):continue
        row=json.loads(line)
        for bundle in row['bundles']:
            for entry in bundle['containers']:
                cab=(bundle['externals'][entry['file']-1].rsplit('/',1)[-1]
                     if entry['file'] else bundle['cab']).lower()
                ref=(cab,int(entry['path']))
                if ref not in wanted:continue
                value=dict(source=row['source'],sha256=row['sha256'],cab=cab)
                if ref in result and result[ref]!=value:raise ValueError(f'Ambiguous asset: {ref}')
                result[ref]=value
    if wanted-result.keys():raise ValueError(f'Unresolved assets: {wanted-result.keys()}')
    return list(result.values())


def visibility(assets, renderer, go):
    cab,pid=renderer
    if assets.cabs[cab]['unityVersion']!=UNITY_VERSION:raise ValueError('Unsupported renderer build')
    raw=(assets.folders[cab]/f'{pid}.raw').read_bytes()
    if len(raw)<13 or raw[12] not in (0,1):raise ValueError('Invalid renderer enabled flag')
    owner=assets.pointer(cab,dict(zip(('m_FileID','m_PathID'),struct.unpack_from('<iq',raw))))
    if owner!=go:raise ValueError('Renderer owner mismatch')
    chain=[];seen=set();transform=assets.go_transforms[go]
    while transform[1]:
        if transform in seen:raise ValueError('Transform cycle')
        seen.add(transform)
        data=assets.transforms[transform]
        owner=assets.pointer(transform[0],data['gameObject'])
        facts=decode_game_object((assets.folders[owner[0]]/f'{owner[1]}.raw').read_bytes())
        chain.append(dict(game_object=address(owner),active_self=facts['active_self']))
        transform=assets.pointer(transform[0],data['parent'])
    return dict(renderer=address(renderer),renderer_enabled=bool(raw[12]),hierarchy=chain,
                serialized_visible=bool(raw[12]) and all(x['active_self'] for x in chain),
                runtime_activation='unknown')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--blocks',nargs='+',required=True)
    parser.add_argument('--names',required=True,help='Explicit object-name regular expression')
    args=parser.parse_args();settings=load_settings();regions=RegionalScenes(settings)
    exports_root=settings.preparation_resources/'client-data/display-dependencies-01'
    exports=ClientExports(exports_root,settings,resume=(exports_root/'exports.json').is_file())
    destination=settings.preparation_resources/'world-display/mondstadt-01'
    destination.mkdir(parents=True,exist_ok=True)
    index=settings.preparation_resources/'client-data/client-bundle-index-01/bundles.jsonl'
    objects={};meshes={};targets=[]
    for key in args.blocks:
        doc,rows,_,_=regions.prepared_window('mondstadt',key)
        for row in rows:
            if row['layer']!='render' or not re.search(args.names,row['name']):continue
            component=row['source']['component'];ref=(component[0].lower(),int(component[1]))
            objects[ref]=row
            source=doc['meshes'][row['mesh']]['source'];mesh=(source['cab'].lower(),int(source['path_id']))
            meshes[mesh]=doc['meshes'][row['mesh']]
            prefab=row['source']['prefab']
            targets.extend([dict(source=prefab['source'],sha256=prefab['sha256'],cab=component[0]),
                            dict(source=source['source'],sha256=source['sha256'],cab=source['cab'])])
    if not objects:raise ValueError('No matching source render objects')
    exports.extract(targets,display_details=True)
    assets=Assets(exports);components={};materials=set()
    for ref,row in objects.items():
        filter=assets.json(ref,'filter');go=assets.pointer(ref[0],filter['gameObject'])
        candidates=[assets.pointer(go[0],p) for p in assets.json(go,'gameobject')['components']]
        renderers=[p for p in candidates if assets.objects[p]['type']=='MeshRenderer']
        if len(renderers)!=1:raise ValueError(f'Expected one MeshRenderer for {ref}')
        renderer=renderers[0];data=assets.json(renderer,'renderer')
        refs=[assets.pointer(renderer[0],p) for p in data['materials']]
        materials.update(refs)
        components[address(ref)]=dict(visibility=visibility(assets,renderer,go),materials=[address(p) for p in refs])
    exports.extract(resolve(index,materials),display_details=True)
    assets=Assets(exports);textures=set();material_facts={}
    for ref in materials:
        facts=assets.json(ref,'material')
        for texture in facts['textures']:
            ptr=assets.pointer(ref[0],texture['texture'])
            texture['asset']=address(ptr)
            if ptr[1]:textures.add(ptr)
        material_facts[address(ref)]=dict(source=dict(assets.sources[ref[0]],cab=ref[0],path_id=str(ref[1])),facts=facts)
    exports.extract(resolve(index,textures),display_details=True)
    assets=Assets(exports);texture_facts={}
    texture_dir=destination/'textures';texture_dir.mkdir(exist_ok=True)
    for ref in textures:
        path=assets.folders[ref[0]]/f'{ref[1]}.png'
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        output=texture_dir/f'{digest}.png'
        if not output.exists():shutil.copyfile(path,output)
        texture_facts[address(ref)]=dict(sha256=digest,metadata=assets.json(ref,'texture'),
            source=dict(assets.sources[ref[0]],cab=ref[0],path_id=str(ref[1])))
        # Preserve the white-model view while cutting away the source alpha.
        # Keep both the original RGBA and this deterministic display derivative.
        with Image.open(path) as image:
            mask=Image.new('RGBA',image.size,(255,255,255,255))
            mask.putalpha(image.convert('RGBA').getchannel('A'))
            temporary=texture_dir/'alpha.tmp.png';mask.save(temporary)
        mask_digest=hashlib.sha256(temporary.read_bytes()).hexdigest()
        mask_path=texture_dir/f'{mask_digest}.png'
        temporary.replace(mask_path)
        texture_facts[address(ref)]['white_alpha_sha256']=mask_digest
        texture_facts[address(ref)+'#white-alpha']=dict(sha256=mask_digest,
            derived_from=digest,operation='RGB=255; A=source diffuse alpha')
    geometry={}
    for ref,entry in meshes.items():
        folder=assets.folders[ref[0]];raw=(folder/f'{ref[1]}.meshbin').read_bytes()
        source=entry['source']
        if hashlib.sha256(raw).hexdigest()!=source['original_meshbin_sha256']:raise ValueError('Source vertex order changed')
        uv=assets.json(ref,'uv0');nv=struct.unpack_from('<i',raw)[0]
        if len(uv)!=nv*2 or not np.isfinite(uv).all():raise ValueError('Invalid source UV0')
        geometry[entry['sha256']]=dict(uv=uv,source=source,submeshes=assets.json(ref,'submeshes'))
    ready=0
    for component in components.values():
        refs=component['materials']
        if len(refs)!=1:
            component['unsupported']='multiple_material_slots';continue
        material=material_facts[refs[0]];facts=material['facts']
        diffuse=next((x for x in facts['textures'] if x['name']=='_DiffuseTex'),None)
        floats={p['Key']:p['Value'] for p in facts['floats']}
        if not diffuse or diffuse['asset'] not in texture_facts or '_Cutoff' not in floats:
            component['unsupported']='missing_diffuse_or_cutoff';continue
        # A limited preview of the exported material, not an emulation of the game shader.
        component['preview']=dict(material=refs[0],texture=texture_facts[diffuse['asset']]['white_alpha_sha256'],
            alpha_test=floats['_Cutoff'],scale=diffuse['scale'],offset=diffuse['offset'],
            approximation='white_model_with_diffuse_alpha_and_source_Cutoff; game_shader_not_emulated')
        ready+=1
    manifest=destination/'manifest.json'
    result=json.loads(manifest.read_text(encoding='utf-8')) if manifest.exists() else dict(schema=1,components={},meshes={},materials={},textures={})
    for name,rows in [('components',components),('meshes',geometry),('materials',material_facts),('textures',texture_facts)]:
        result[name].update(rows)
    result['source_exports']=str(exports_root)
    temporary=destination/'manifest.tmp'
    temporary.write_text(json.dumps(result,ensure_ascii=False,separators=(',',':')),encoding='utf-8')
    temporary.replace(manifest)
    print(json.dumps(dict(components=len(components),meshes=len(geometry),materials=len(material_facts),textures=len(texture_facts),preview_ready=ready)),flush=True)


if __name__=='__main__':main()
