import unittest
import numpy as np
from mygi.world.water_support import WaterSurface
from mygi.preprocessing.actions.water_flight import contact
from types import SimpleNamespace
from unittest.mock import patch
from mygi.world.water_support import air_water_supported
from mygi.preprocessing.actions import water_flight
from mygi.preprocessing.actions.swimming import geometry
from mygi.navigation.surface.contracts import NAMES,GROUND,AIR,AIR_WATER,WATER


class WaterContacts(unittest.TestCase):
    def test_simple_water_flights_are_partition_invariant_and_have_no_phantom_modes(self):
        water=WaterSurface(np.array([(x,z) for x in range(8) for z in range(2)]),np.zeros(16))
        body=SimpleNamespace(height=1.6,swim_height_ratio=.5)
        starts=np.array([[.5,4.,.5],[1.5,3.,.5]])
        floating=np.array([[x+.5,-.8,.5] for x in range(8)])
        local=dict(points=np.concatenate([starts,floating]),modes=np.r_[np.zeros(2,int),np.full(8,2)])
        flight=dict(launches=dict(starts=starts,owners=np.arange(2),approaches=starts,
            directions=np.tile([1.,0.,0.],(2,1))),bounds=np.array([[0.,-2.,0.],[8.,5.,2.]]),
            resources=SimpleNamespace(usable_stamina=10.,glide=SimpleNamespace(stamina_per_second=1.,
                velocity=lambda directions:np.tile([1.,-1.,0.],(len(directions),1)))))
        for action,absent in [('glide_water','drop'),('drop_water','glide')]:
            rows=list(water_flight._rows(local,action,water,body,flight,2.))
            self.assertGreater(len(rows),2)
            points=np.array([p for _,p in rows])
            original=geometry([e for e,_ in rows],np.stack([points[:,:-1],points[:,1:]],axis=2),
                [0,0,5,4,NAMES.index('enter_water'),NAMES.index('swim')],[GROUND,AIR,AIR,AIR,AIR_WATER,WATER])
            original['missing'][original['phase_modes']==4]=1
            for budget in (1,2,65536):
                with patch.object(water_flight,'BATCH_EDGES',budget):
                    result=water_flight.generate(local,action,water,body,flight,2.)
                self.assertNotIn(NAMES.index(absent),result['phase_modes'])
                self.assertEqual(set(result),set(original))
                for key in result:
                    np.testing.assert_array_equal(result[key],original[key],err_msg=f'{action}:{budget}:{key}')

    def test_batched_swimming_matches_scalar_intervals_holes_levels_and_tolerances(self):
        rng=np.random.default_rng(61429)
        cells=np.array([(x,z) for x in range(-4,5) for z in range(-4,5) if rng.random()>.2])
        water=WaterSurface(cells,rng.integers(2,5,len(cells)).astype(float))
        body=SimpleNamespace(height=1.56,swim_height_ratio=.5)
        paths=rng.uniform([-6,1,-6],[6,5,6],(384,2,3))
        for i,cell in enumerate(cells):
            paths[i,:,:]=np.array([cell[0]+.1,water.levels[i]-.78,cell[1]+.5])
            paths[i,1,0]+=.8
        boundary=np.array([[[0,2.22,0],[1,2.22,0]],[[1,2.22,0],[0,2.22,0]],
            [[.9999999999999,2.22,.5],[1.0000000000001,2.22,.5]],
            [[.5,2.22,.5],[.5,2.220001,.5]],[[.5,2.22,.5],[.5,2.220001000001,.5]]])
        paths=np.concatenate([paths,boundary])
        expected=[water.supported(a,b,body) for a,b in paths]
        self.assertTrue(any(expected));self.assertFalse(all(expected))
        for budget in (1,37,65536):
            np.testing.assert_array_equal(water.supported_many(paths,body,interval_batch=budget),expected)
        empty=WaterSurface(np.empty((0,2),int),np.empty(0))
        self.assertFalse(empty.supported_many(paths,body).any())
        self.assertEqual(len(water.supported_many([],body)),0)

    def test_batched_air_water_handoffs_match_scalar_pose_checks(self):
        rng=np.random.default_rng(938)
        water=WaterSurface(np.array([[0,0],[-1,0],[0,1]]),np.array([3.,4.,5.]))
        body=SimpleNamespace(height=1.56,swim_height_ratio=.5)
        paths=rng.uniform([-2,0,-2],[2,6,2],(500,2,3))
        for i in range(40):
            paths[i]=[[.5,3.,.5],[.5,2.22,.5]]
            paths[i,1,0]+=(0,1e-8,1.0000001e-8,-1e-8)[i%4]
            paths[i,1,1]+=(0,1e-6,1.000001e-6)[i%3]
            if i%2:paths[i]=paths[i,::-1]
        expected=[]
        for a,b in paths:
            h=water.height((a+b)/2)
            expected.append(h is not None and np.allclose(a[[0,2]],b[[0,2]],rtol=0,atol=1e-8)
                and np.allclose(sorted([a[1],b[1]]),[h-.78,h],rtol=0,atol=1e-6))
        with patch.object(WaterSurface,'load',return_value=water):
            np.testing.assert_array_equal(air_water_supported(SimpleNamespace(fact_files={'water.npz':'unused'}),paths,body),expected)

    def compare(self,water,a,b):
        expected=np.full_like(a,np.nan)
        for i,(start,end) in enumerate(zip(a,b)):
            hit=contact(water,start,end)
            if hit is not None:expected[i]=hit
        for budget in (1,37,65536):
            actual=water.contacts(a,b,interval_batch=budget)
            np.testing.assert_array_equal(np.isnan(actual),np.isnan(expected))
            np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-12,equal_nan=True)

    def test_sparse_variable_levels_dry_holes_and_both_directions(self):
        rng=np.random.default_rng(2911)
        cells=np.array([(x,z) for x in range(-7,8) for z in range(-7,8) if rng.random()>.25])
        water=WaterSurface(cells,rng.integers(-2,3,len(cells)).astype(float))
        a=rng.uniform([-12,-3,-12],[12,9,12],(2000,3))
        b=rng.uniform([-12,-3,-12],[12,9,12],(2000,3))
        self.compare(water,a,b)

    def test_boundaries_vertical_paths_tiny_intervals_and_submerged_starts(self):
        water=WaterSurface(np.array([[0,0],[1,0],[1,1],[-1,0]]),np.array([2.,3.,1.,4.]))
        a=np.array([[0,5,0],[1,5,0],[2,5,1],[-1,5,0],[.5,1,.5],[0,5,0],[0,5,0]],float)
        b=np.array([[0,-5,0],[1,-5,0],[0,-5,1],[-1,-5,0],[1.5,-1,.5],[2,-5,2+1e-14],[2,-5,2]],float)
        self.compare(water,a,b)

    def test_empty_water_and_upward_motion(self):
        water=WaterSurface(np.empty((0,2),int),np.empty(0))
        self.compare(water,np.array([[0,3,0.]]),np.array([[0,0,0.]]))
