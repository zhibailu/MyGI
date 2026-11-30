"""Original prefab hierarchy, region boundaries and display-only API contracts."""
from dataclasses import replace
import json
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
from fastapi.testclient import TestClient

from mygi.app import create_app
from planning_fixture import install_planning_resources
from mygi.config import load_settings
from mygi.world.importers.restore_scene import Assets, write_json
from mygi.world.importers.scene_package import PackageBuilder, safe_ids, transformed_bounds, overlaps, part_geometry, build
from mygi.world.importers.physics_components import UNITY_VERSION
from mygi.world.resources import decode_finmap, load_recipes


class ScenePackageChecks(unittest.TestCase):
    def test_invalid_instance_transform_is_reported_without_aborting_sector(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            instance=dict(group_index=0,resource_key32=None,resource_key64=42,
                position=[10,20,30],rotation_euler=[0,0,0],instance_key=1)
            write_json(root/'resource-plan.json',dict(recipes={},instances=dict(sector='fixture',instances=[
                dict(instance,record_index=0,scale=[0,1,1]),
                dict(instance,record_index=1,scale=[1,1,1]) ])))
            write_json(root/'templates.json',dict(templates={'42':dict(parts=[],missing=[])}))
            result=build(SimpleNamespace(output=root),root,root/'package',scene_id='fixture',
                center=[10,20,30],span=10,include_terrain=False,assets=SimpleNamespace())
            survey=json.loads((root/'package/survey.json').read_text(encoding='utf-8'))
            self.assertIn('invalid_instance_transform:Degenerate instance scale',survey[0]['reasons'])
            self.assertEqual(len(survey),2)
            self.assertFalse(any(r.startswith('invalid_instance_transform:') for r in survey[1]['reasons']))
            self.assertEqual(result['summary']['objects'],0)

    def test_direct_resource_with_zero_flags_imports_boxes_and_keeps_triggers_separate(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp); folder=root/'export/CAB-A'; folder.mkdir(parents=True)
            objects=[dict(id=1,type='GameObject',name='box'),dict(id=11,type='Transform',name='')]
            components=[dict(m_FileID=0,m_PathID=i) for i in [11,21,22]]
            raw=bytes.fromhex('00000000c356add25f32cc3200000000000000000000000000010000'
                              '080000000800000001000000000000000000803f0000803f0000803f'
                              '000000000000000000000000000000000000000000000000')
            raw=struct.pack('<iq',0,1)+raw[12:]
            for pid,trigger in [(21,False),(22,True)]:
                data=bytearray(raw); data[24]=int(trigger); data[25]=0
                (folder/f'{pid}.raw').write_bytes(data)
                objects.append(dict(id=pid,type='BoxCollider',name=''))
            write_json(folder/'1.gameobject.json',dict(components=components))
            write_json(folder/'11.transform.json',dict(gameObject=dict(m_FileID=0,m_PathID=1),
                parent=dict(m_FileID=0,m_PathID=0),m_LocalPosition=dict(X=0,Y=0,Z=0),
                m_LocalRotation=dict(X=0,Y=0,Z=0,W=1),m_LocalScale=dict(X=1,Y=1,Z=1)))
            write_json(root/'export/index.json',dict(files=[dict(fileName='CAB-A',
                unityVersion=UNITY_VERSION,objects=objects,externals=[])]))
            exports=SimpleNamespace(output=root,records=[dict(directory='export',source='fixture.blk',sha256='fixture')])
            assets=Assets(exports); target=dict(cab='CAB-A',path=1)
            parts,missing=assets.components(target,set()); self.assertFalse(missing)
            write_json(root/'templates.json',dict(templates={'42':dict(parts=parts,missing=[],target=target)}))
            write_json(root/'resource-plan.json',dict(recipes={},instances=dict(sector='fixture',instances=[
                dict(group_index=0,record_index=0,resource_key32=None,resource_key64=42,reference_flags=0,
                     position=[10,20,30],rotation_euler=[0,0,0],scale=[1,1,1],instance_key=1)])))
            result=build(exports,root,root/'package',scene_id='fixture',center=[10,20,30],span=10,
                         include_terrain=False,assets=assets)
            self.assertEqual(result['summary']['layers'],dict(collision=1,trigger=1))
            imported=json.loads((root/'package/objects.json').read_text(encoding='utf-8'))['objects']
            self.assertTrue(all(not obj['collider']['enabled'] for obj in imported))
            self.assertTrue(all(np.allclose(obj['bounds'],[[9.5,19.5,29.5],[10.5,20.5,30.5]]) for obj in imported))

    def test_box_collision_uses_official_shape_and_outward_faces(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'9.raw').write_bytes(b'official-component-fixture')
            assets = SimpleNamespace(folders={'cab':root}, sources={'cab':dict(source='fixture',sha256='fixture')})
            part = dict(mesh=None, component=['cab',9], collider=dict(kind='BoxCollider',
                size=[2.,4.,6.], center=[1.,2.,3.], local_angle=[0.,90.,0.]))
            vertices, faces, _, source = part_geometry(assets,part)
            np.testing.assert_allclose(vertices.min(axis=0),[-2.,0.,2.],atol=1e-12)
            np.testing.assert_allclose(vertices.max(axis=0),[4.,4.,4.],atol=1e-12)
            triangles=vertices[faces]
            normals=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
            self.assertTrue(np.all(np.sum(normals*(triangles.mean(axis=1)-[1,2,3]),axis=1)>0))
            self.assertEqual(source['kind'],'BoxCollider')
            self.assertEqual(source['collider'],part['collider'])

    def test_recipe_metadata_words_are_retained_without_becoming_resource_hashes(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            folder=root/'export/CAB-A'
            folder.mkdir(parents=True)
            path=folder/'1.raw'
            name=b'fixture'
            raw=b'\0'*28+struct.pack('<i',len(name))+name
            raw+=b'\0'*(-len(raw)%4)
            raw+=struct.pack('<i7Q',1,42,4294967296,99,1234567890123,8765432101234,1,1056964608)
            raw+=struct.pack('<i4Qi',1,43,4294967296,77,0,1)
            raw+=struct.pack('<iQi2f2Q',0,999999999999,0,1,1,888888888888,0)
            path.write_bytes(raw)
            _,_,lods=decode_finmap(path)
            self.assertEqual(lods[0].references,())
            self.assertEqual(lods[0].opaque_fields,((1,4294967296),(2,77),(3,0)))
            (root/'export/assets.jsonl').write_text(json.dumps(dict(cab='CAB-A',entries=[
                dict(kind='script',id=9,name='SECTR_FinMap'),
                dict(kind='behaviour',id=1,scriptFile=0,scriptPath=9)]))+'\n',encoding='utf-8')
            recipes,_=load_recipes(root,{42,43})
            self.assertEqual(recipes[42].references,(1234567890123,8765432101234))
            self.assertEqual(recipes[42].opaque_fields,((1,4294967296),(2,99),(5,1),(6,1056964608)))

    def test_prefab_uses_component_identity_and_real_child_transforms(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/'export/CAB-A'
            folder.mkdir(parents=True)
            objects = []
            for go, transform, parent, pos in ((1, 11, 0, [2, 0, 0]), (2, 12, 11, [0, 3, 0]), (3, 13, 11, [0, 0, 4])):
                objects.extend([dict(id=go, type='GameObject', name='same-name'), dict(id=transform, type='Transform', name='')])
                components = [dict(m_FileID=0, m_PathID=transform)]
                if go != 1:
                    components.append(dict(m_FileID=0, m_PathID=go+20))
                    objects.append(dict(id=go+20, type='MeshFilter', name=''))
                    write_json(folder/f'{go+20}.filter.json', dict(gameObject=dict(m_FileID=0,m_PathID=go), mesh=dict(m_FileID=1,m_PathID=99)))
                write_json(folder/f'{go}.gameobject.json', dict(components=components))
                write_json(folder/f'{transform}.transform.json', dict(id=transform,
                    gameObject=dict(m_FileID=0,m_PathID=go), parent=dict(m_FileID=0,m_PathID=parent),
                    m_LocalPosition=dict(zip('XYZ',pos)),m_LocalRotation=dict(X=0,Y=0,Z=0,W=1),m_LocalScale=dict(X=1,Y=1,Z=1)))
            write_json(root/'export/index.json', dict(files=[dict(fileName='CAB-A',objects=objects,externals=['archive:/CAB-B/CAB-B'])]))
            assets = Assets(SimpleNamespace(output=root, records=[dict(directory='export',source='fixture.blk',sha256='fixture')]))
            parts, missing = assets.components(dict(cab='CAB-A',path=1), {('cab-b',99)})
            self.assertFalse(missing)
            self.assertEqual(len(parts), 2)  # Equal GO names cannot collapse two components.
            self.assertEqual({tuple(np.array(p['local_matrix'])[:3,3]) for p in parts}, {(2,3,0),(2,0,4)})
            self.assertTrue(all(p['mesh']==['cab-b',99] for p in parts))
            data = assets.transforms['cab-a',11]
            data['parent'] = dict(m_FileID=0,m_PathID=12)
            with self.assertRaisesRegex(ValueError,'cycle'):
                assets.matrix(('cab-a',12))

    def test_original_package_is_visible_without_navigation_and_assets_are_verified(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'config').mkdir()
            (root/'scenarios').mkdir()
            (root/'config/scenes.toml').write_text('[scenes.sample]\npackage="sample"\n',encoding='utf-8')
            builder = PackageBuilder(root/'resources/scenes/sample')
            vertices = np.array([[-2,0,0],[2,0,0],[0,1,1]],dtype=float)
            faces = np.array([[0,1,2]])
            matrix = np.eye(4); matrix[0,3] = 63
            bounds = transformed_bounds(vertices,matrix)
            self.assertTrue(overlaps(bounds,[[64,-1,-1],[66,2,2]]))  # Origin is outside this window.
            key=builder.mesh('original',vertices,faces,dict(cab='CAB-B',path_id=2**63-1))
            builder.objects.append(dict(id='one',instance_id='one',name='original',layer='render',
                mesh=key,matrix=matrix.tolist(),bounds=bounds.tolist()))
            builder.finish('sample',[[60,-1,-1],[68,2,2]],[63,0,0],[],['fixture'])
            settings=replace(load_settings(),preparation=None,project=root,resources=root/'resources',runs=root/'runs')
            install_planning_resources(root)
            app=create_app(settings)
            app.state.manager.session_factory=Mock(side_effect=AssertionError('Acquired game'))
            with TestClient(app) as client:
                headers={'x-mygi-token':client.get('/api/session').json()['token']}
                scene=client.get('/api/scenes').json()[0]
                self.assertFalse(scene['navigation_ready'])
                doc=client.get('/api/scenes/sample/document').json()
                self.assertEqual(doc['meshes'][key]['source']['path_id'],str(2**63-1))
                self.assertEqual(client.get('/api/scenes/sample/meshes/original').status_code,200)
                self.assertEqual(client.get('/api/scenes/sample/meshes/unknown').status_code,404)
                self.assertGreater(len(doc['chunks']),1)
                self.assertEqual(client.get('/api/scenes/sample/mesh').status_code,400)
                self.assertEqual(client.post('/api/routes',headers=headers,json=dict(scene_id='sample',start=[0,0,0],goal=[1,0,0])).status_code,400)
                self.assertEqual(client.post('/api/navigate',headers=headers,json=dict(owner='test-owner',command='test-command',scene_id='sample',goal=[1,0,0],reference_y=0)).status_code,422)
                app.state.manager.session_factory.assert_not_called()
                asset=builder.output/'meshes/original.meshbin'
                asset.write_bytes(asset.read_bytes()+b'corrupted')
                self.assertEqual(client.get('/api/scenes/sample/meshes/original').status_code,400)

    def test_large_signed_client_ids_survive_json_without_float_rounding(self):
        value=safe_ids(dict(path_id=-(2**63)+17,children=[2**63-1],flags=477))
        self.assertEqual(value,dict(path_id=str(-(2**63)+17),children=[str(2**63-1)],flags=477))


if __name__ == '__main__':
    unittest.main()
