"""Source display coverage must follow asset identity and preserve unknown activation."""
import hashlib
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

from mygi.world.build_runtime import compile_world
from mygi.world.display import DisplayResources


class DisplayResourcesTests(TestCase):
    def test_world_compilation_packages_the_preview_texture_reference(self):
        with TemporaryDirectory() as tmp:
            resources=Path(tmp)/'resources';root=resources/'world-display/mondstadt-01'
            (root/'textures').mkdir(parents=True)
            data=b'texture fixture';digest=hashlib.sha256(data).hexdigest()
            texture=root/'textures'/f'{digest}.png';texture.write_bytes(data)
            preview=dict(material='material',texture=digest,alpha_test=.5)
            manifest=dict(schema=1,components={'cab:1':dict(preview=preview)},
                meshes={'mesh-sha':dict(uv=[0,0,1,0,0,1],submeshes=[{}])},
                textures={'source-texture':dict(sha256=digest)})
            (root/'manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
            doc=dict(meshes={'mesh':dict(sha256='mesh-sha')})
            objects=[dict(id='object',layer='render',mesh='mesh',source=dict(component=['cab','1']))]
            regions=SimpleNamespace(settings=SimpleNamespace(preparation_resources=resources),
                index=lambda region: {},prepared_window=lambda region,key:(doc,objects,{},{}),
                display_texture=DisplayResources(resources).texture,
                holding_surfaces=lambda region,key:dict(surfaces={}),detail=lambda region,key:{},
                navigation_polygons=lambda region,key:{},list=lambda:[],display_fingerprint=lambda region:'display')
            output=Path(tmp)/'runtime'
            result=compile_world(regions,['block'],output,progress=lambda *a,**k:None)
            self.assertEqual((output/result['textures'][digest]).read_bytes(),data)
            world=json.loads(gzip.decompress((output/result['blocks']['block']).read_bytes()))
            self.assertEqual(world['display']['objects']['object']['preview'],preview)

    def test_source_component_and_mesh_identity_control_material_and_uv(self):
        with TemporaryDirectory() as tmp:
            resources=Path(tmp);root=resources/'world-display/mondstadt-01';root.mkdir(parents=True)
            visible=dict(serialized_visible=True,renderer_enabled=True,runtime_activation='unknown')
            manifest=dict(schema=1,components={'cab-a:1234567890123456789':dict(visibility=visible,
                preview=dict(material='source-material',texture='texture'))},
                meshes={'original-sha':dict(uv=[0,0,1,0,0,1],submeshes=[{}])},textures={})
            (root/'manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
            obj=dict(id='first',layer='render',mesh='mesh',source=dict(component=['CAB-A','1234567890123456789']))
            other=dict(obj,id='other',source=dict(component=['CAB-A','different']))
            doc=dict(meshes={'mesh':dict(sha256='original-sha')})
            display=DisplayResources(resources)
            result=display.for_scene(doc,[obj,other])
            self.assertEqual(set(result['objects']),{'first'})
            self.assertEqual(result['objects']['first']['visibility']['runtime_activation'],'unknown')
            self.assertIn('mesh',result['meshes'])
            self.assertEqual(result['coverage'],dict(render_objects=2,source_facts=1,textured=1))
            doc['meshes']['mesh']['sha256']='changed-sha'
            changed=display.for_scene(doc,[obj])
            self.assertFalse(changed['meshes'])
            self.assertIsNone(changed['objects']['first']['preview'])

    def test_multisubmesh_is_explicitly_unsupported_and_texture_integrity_is_checked(self):
        with TemporaryDirectory() as tmp:
            resources=Path(tmp);root=resources/'world-display/mondstadt-01';(root/'textures').mkdir(parents=True)
            data=b'fixture';digest=hashlib.sha256(data).hexdigest();texture=root/'textures'/f'{digest}.png'
            texture.write_bytes(data)
            manifest=dict(schema=1,components={'cab:1':dict(visibility=dict(serialized_visible=False),preview={})},
                meshes={'sha':dict(uv=[],submeshes=[{},{}])},textures={'tex':dict(sha256=digest)})
            (root/'manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
            display=DisplayResources(resources)
            result=display.for_scene(dict(meshes={'m':dict(sha256='sha')}),
                [dict(id='o',layer='render',mesh='m',source=dict(component=['cab','1']))])
            self.assertIsNone(result['objects']['o']['preview'])
            self.assertEqual(result['objects']['o']['unsupported'],'multiple_submeshes')
            self.assertFalse(result['meshes'])
            self.assertEqual(display.texture(digest),texture)
            with self.assertRaises(FileNotFoundError):display.texture('../escape')
            with self.assertRaises(FileNotFoundError):display.texture('0'*64)
            texture.write_bytes(b'changed')
            with self.assertRaises(ValueError):display.texture(digest)

    def test_no_sidecar_means_explicit_zero_coverage(self):
        with TemporaryDirectory() as tmp:
            result=DisplayResources(Path(tmp)).for_scene(dict(meshes={}),[])
            self.assertEqual(result['objects'],{})
            self.assertEqual(result['coverage']['source_facts'],0)
