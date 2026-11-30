from mygi.config import load_settings
from mygi.world.holding import HoldingModel
"""Disabled leaf colliders must neither support nor obstruct stationary poses."""
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch as mock_patch

import numpy as np
import trimesh

from mygi.world.collision_policy import physical_collider
from mygi.world.holding_surfaces import build, standing_patches
from mygi.world.water import WaterTile
from mygi.world.prepared import digest


class HoldingSurfaceChecks(unittest.TestCase):
    def test_builder_uses_underwater_ground_for_shallow_clearance(self):
        with TemporaryDirectory() as tmp:
            mesh=trimesh.creation.box([1.,.1,1.]);mesh.apply_translation([.5,-.05,.5])
            path=Path(tmp)/'floor.meshbin'
            path.write_bytes(struct.pack('<iii',0x314e4947,len(mesh.vertices),len(mesh.faces))
                +np.asarray(mesh.vertices,'<f4').tobytes()+np.asarray(mesh.faces,'<u4').tobytes())
            obj=dict(id='floor',name='floor',mesh='floor',layer='collision',
                     collider=dict(enabled=True),matrix=np.eye(4).tolist())
            masks=np.zeros((128,128),dtype=np.uint64);masks[0,0]=1
            tile=WaterTile('water',(0.,0.),masks,np.array([.5]),'fixture')
            with mock_patch('mygi.world.holding_surfaces.load_water_exports',return_value=([tile],[])):
                result=build(dict(bounds=[[0,-1,0],[1,2,1]]),[obj],{'floor':(path,digest(path))},{},['fixture'],model=HoldingModel.load(load_settings().project))
            self.assertTrue(result['surfaces']['shallow'])
            self.assertEqual(result['surfaces']['stand'],[])
            self.assertEqual(result['surfaces']['float'],[])
            self.assertTrue(np.allclose(np.asarray(result['surfaces']['shallow'])[:,:,1],.5))
            self.assertTrue(all(row[0]=='floor' for row in result['provenance']['shallow']))

    def test_shallow_support_is_projected_to_water_without_coloring_dry_bank(self):
        masks=np.zeros((128,128),dtype=np.uint64);masks[0,0]=1
        tile=WaterTile('water',(0.,0.),masks,np.array([.5]),'fixture')
        # One triangle crosses the native shoreline at x=1.
        patch=np.array([[.25,0.,.25],[1.75,0.,.25],[.25,0.,.75]])
        result=list(standing_patches(patch,[tile],1.092))
        self.assertEqual({mode for mode,_ in result},{'stand','shallow'})
        for mode,triangle in result:
            self.assertTrue(np.allclose(triangle[:,1],.5 if mode=='shallow' else 0.))
            if mode=='shallow':self.assertTrue(np.all(triangle[:,0]<=1.))
            else:self.assertTrue(np.all(triangle[:,0]>=1.))
        area=lambda t:np.linalg.norm(np.cross(t[1]-t[0],t[2]-t[0]))/2
        self.assertAlmostEqual(sum(area(t) for _,t in result),area(patch))
        # Deep submerged support must not become shallow or dry standing.
        self.assertEqual(list(standing_patches(patch-[0,2,0],[tile],1.092))[0][0],'stand')
        inside=patch.copy();inside[:,0]*=.5
        self.assertEqual(list(standing_patches(inside-[0,2,0],[tile],1.092)),[])

    def test_sloped_shallow_support_is_cut_at_depth_limit(self):
        masks=np.zeros((128,128),dtype=np.uint64);masks[0,0]=1
        tile=WaterTile('water',(0.,0.),masks,np.array([1.]),'fixture')
        patch=np.array([[.1,0.,.1],[.9,1.5,.1],[.1,0.,.9]])
        result=list(standing_patches(patch,[tile],.5))
        shallow=[t for mode,t in result if mode=='shallow']
        self.assertTrue(shallow)
        self.assertTrue(all(np.allclose(t[:,1],1.) for t in shallow))
        # Ground y=.5 and y=1 intersect this slope at these x coordinates.
        self.assertTrue(all(np.all(t[:,0]>=.1+.8/3-1e-9) for t in shallow))
        self.assertTrue(all(np.all(t[:,0]<=.1+1.6/3+1e-9) for t in shallow))

    def test_disabled_canopy_does_not_block_floor_or_generate_patches(self):
        with TemporaryDirectory() as tmp:
            assets={};objects=[]
            for name,enabled,y in [('floor',True,0.),('canopy',False,.8)]:
                mesh=trimesh.creation.box([4,.1,4]);mesh.apply_translation([0,y-.05,0])
                path=Path(tmp)/(name+'.meshbin')
                path.write_bytes(struct.pack('<iii',0x314e4947,len(mesh.vertices),len(mesh.faces))
                    +np.asarray(mesh.vertices,'<f4').tobytes()+np.asarray(mesh.faces,'<u4').tobytes())
                assets[name]=(path,digest(path))
                objects.append(dict(id=name,name=name,mesh=name,layer='collision',
                    collider=dict(enabled=enabled,is_trigger=False),matrix=np.eye(4).tolist(),activation='unknown'))
            doc=dict(bounds=[[-2,-1,-2],[2,3,2]])
            result=build(doc,objects,assets,{},[],spacing=1,model=HoldingModel.load(load_settings().project))
            self.assertGreater(len(result['surfaces']['stand']),0)
            self.assertTrue(all(row[0]=='floor' for rows in result['provenance'].values() for row in rows))
            # The same canopy enabled really does obstruct poses on the floor.
            objects[1]['collider']['enabled']=True
            blocked=build(doc,objects,assets,{},[],spacing=1,model=HoldingModel.load(load_settings().project))
            floor_stands=sum(row[0]=='floor' for row in blocked['provenance']['stand'])
            self.assertLess(floor_stands,len(result['surfaces']['stand']))

    def test_component_flags_are_independent_of_instance_activation(self):
        for activation in ('unknown','conditional','enabled'):
            obj=dict(layer='collision',activation=activation,collider=dict(enabled=False))
            self.assertFalse(physical_collider(obj))
            obj['collider']=dict(enabled=True,is_trigger=True)
            self.assertFalse(physical_collider(obj))
            obj['collider']=dict(enabled=True,is_trigger=False)
            self.assertTrue(physical_collider(obj))
