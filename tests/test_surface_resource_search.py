from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
import json
import numpy as np
from mygi.navigation.surface.query import resource_path,peak_stamina,route_nodes
from mygi.preprocessing.source import SurfaceGraph


def graph(edges,seconds,stamina,modes):
    edges=np.asarray(edges,dtype=int)
    return SimpleNamespace(edges=edges,seconds=np.asarray(seconds),stamina=np.asarray(stamina),modes=np.asarray(modes),
        kinds=np.ones(len(edges),dtype=int),meta={'usable_stamina':10},out_order=np.argsort(edges[:,0],kind='stable'),
        out_offsets=np.r_[0,np.cumsum(np.bincount(edges[:,0],minlength=len(modes)))])


class SurfaceResourceSearchChecks(TestCase):
    def test_slower_low_resource_arrival_can_be_the_only_complete_route(self):
        g=graph([(0,1),(0,2),(2,1),(1,3)],[1,2,2,1],[9,2,2,5],[0,1,1,0])
        nodes,edges=resource_path(g,[0],[0],[3],[0],None)
        self.assertEqual(nodes,[0,2,1,3]);self.assertEqual(peak_stamina(g,edges),9)

    def test_ground_restores_budget_and_repeated_climb_steps_have_no_quota(self):
        g=graph([(0,1),(1,2),(2,3),(3,4)],[1,1,1,1],[5,5,5,5],[0,1,0,1,0])
        nodes,edges=resource_path(g,[0],[0],[4],[0],None)
        self.assertEqual(nodes,[0,1,2,3,4]);self.assertEqual(peak_stamina(g,edges),10)

    def test_parallel_actions_compete_without_sparse_cost_summing(self):
        with TemporaryDirectory() as temp:
            p=Path(temp)
            (p/'manifest.json').write_text(json.dumps({'run_mps':5}),encoding='utf-8')
            np.savez(p/'graph.npz',points=[[0.,0,0],[1.,0,0]],modes=[0,0],edges=[[0,1],[0,1]],
                seconds=[7.,2.],kinds=[0,5],paths=[[[0.,0,0],[1.,0,0]]]*2,unknown=[0,0])
            g=SurfaceGraph(p)
            self.assertEqual(g.matrix[0,1],2)
            self.assertEqual(route_nodes(g,0,1)['actions'][0]['mode'],'glide')
            self.assertEqual(route_nodes(g,0,1,['walk'])['known_seconds'],7)

    def test_resource_search_matches_finite_reference_with_parallel_edges_and_rests(self):
        from heapq import heappush, heappop
        rng=np.random.default_rng(7419)
        for trial in range(60):
            n=7
            edges=rng.integers(0,n,(24,2))
            seconds=rng.integers(1,8,len(edges))
            stamina=rng.integers(0,9,len(edges))
            modes=rng.choice([0,1,2],n)
            g=graph(edges,seconds,stamina,modes)
            initial=int(rng.integers(0,5));final=int(rng.integers(0,5))
            queue=[(0,0,initial)];seen={};expected=np.inf
            while queue:
                elapsed,node,used=heappop(queue)
                if (node,used) in seen:continue
                seen[node,used]=elapsed
                if node==n-1 and used+final<=10:
                    expected=elapsed;break
                for i in np.flatnonzero(edges[:,0]==node):
                    total=used+int(stamina[i]);target=int(edges[i,1])
                    if total<=10:
                        heappush(queue,(elapsed+int(seconds[i]),target,0 if modes[target]==0 else total))
            answer=resource_path(g,[0],[0],[n-1],[0],None,[initial],[final])
            actual=np.inf if answer is None else float(g.seconds[answer[1]].sum())
            self.assertEqual(actual,expected,trial)

    def test_node_query_obeys_the_same_resource_contract(self):
        with TemporaryDirectory() as temp:
            p=Path(temp)
            (p/'manifest.json').write_text(json.dumps({'run_mps':5,'usable_stamina':10}),encoding='utf-8')
            edges=np.array([(0,1),(0,2),(2,1),(1,3)])
            points=np.array([[0.,0,0],[1.,0,0],[0.,1,0],[2.,0,0]])
            np.savez(p/'graph.npz',points=points,modes=[0,1,1,0],edges=edges,
                seconds=[1.,2.,2.,1.],stamina=[9.,2.,2.,5.],kinds=[1]*4,paths=points[edges],unknown=[0]*4)
            answer=route_nodes(SurfaceGraph(p),0,3)
            self.assertEqual(answer['known_seconds'],5.)
            self.assertEqual(answer['peak_stamina'],9.)
