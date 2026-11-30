"""Preparation-only readers for layered artifacts and historical imports."""
import json
from functools import cached_property
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from mygi.navigation.surface.graph import EdgeLookup
from mygi.preprocessing.storage import load
from mygi.navigation.surface.contracts import describe_phases
from .store import verify_stage, audited
from .baseline import BaselineGraph


class LayerPayloads:
    """Verified paths decode only when phases are actually consumed."""
    def __init__(self):self.references=[];self.loaded={}
    def add(self,geometry,costs):self.references.append((geometry,costs))
    def __len__(self):return len(self.references)
    def __getitem__(self,index):
        if index not in self.loaded:
            geometry,costs=self.references[index]
            g=load(geometry)
            with np.load(costs,allow_pickle=False) as f:c=dict(f)
            for value in (*g.values(),*c.values()):value.flags.writeable=False
            self.loaded[index]=(g,c)
        return self.loaded[index]
    def __iter__(self):
        for i in range(len(self)):yield self[i]


def require_certified(meta):
    """Historical readability does not grant permission to publish a source."""
    if meta.get('format') not in ('phase-layers-v1','certified-actions-v1') or meta.get('geometry_ready') is not True or meta.get('pending') != 0:
        raise ValueError('Only fully certified phase graphs can be published: '+str(meta.get('selection', '?')))


class SurfaceGraph(BaselineGraph):
    @audited
    def __init__(self,directory):
        self.directory=Path(directory)
        self.meta=json.loads((self.directory/'manifest.json').read_text(encoding='utf-8'))
        if self.meta.get('format')=='certified-actions-v1':
            super().__init__(directory)
            return
        self.layers=LayerPayloads();self.world_directory=self.directory
        if self.meta.get('format')=='phase-layers-v1':
            if not self.meta.get('geometry_ready') or self.meta.get('pending')!=0:
                raise ValueError('Surface preprocessing is not ready')
            sealed=verify_stage(self.directory)
            if sealed['inputs']['layers']!=self.meta['layers']:
                raise ValueError('Layer selection differs from assembly inputs')
            root=self.directory.parent.parent
            def reference(relative):
                path=(root/relative).resolve()
                if not path.is_relative_to(root.resolve()):raise ValueError('Layer reference escaped block')
                return path
            self.world_directory=reference(self.meta['world_ref'])
            def completed(directory):
                return verify_stage(directory)
            completed(self.world_directory)
            self.fact_files={name:reference(path) for name,path in self.meta.get('fact_refs',{}).items()}
            for path in self.fact_files.values():completed(path.parent)
            completed(reference(self.meta['states_ref']))
            for value in self.meta.get('state_partitions',{}).values():completed(reference(value))
            for name,value in load(reference(self.meta['states_ref'])/'graph.npz').items():
                if name!='paths':setattr(self,name,value)
            for layer in self.meta['layers']:
                if layer['pending']!=0 or layer['generated']!=layer['passed']+layer['rejected']:
                    raise ValueError('Incomplete action certificate')
                certificate=completed(reference(layer['checks']))
                if 'physical' in certificate['inputs']:
                    physical=completed(reference(certificate['inputs']['physical']))
                    if physical['inputs']['geometry']!=certificate['inputs']['geometry']:
                        raise ValueError('Medium proof differs from solid geometry certificate')
                from .store import file_digest
                if any(name not in self.fact_files or file_digest(self.fact_files[name])!=checksum
                       for name,checksum in certificate['inputs'].get('facts',{}).items()):
                    raise ValueError('Action fact snapshot differs from certificate')
                if (certificate.get('pending')!=0 or any(certificate.get(key)!=layer[key]
                    for key in ('generated','passed','rejected'))):
                    raise ValueError('Referenced certificate is incomplete')
                geometry_stage=completed(reference(layer['geometry']))
                cost_stage=completed(reference(layer['costs']))
                if (certificate['inputs']['geometry']!=geometry_stage['identity']
                    or cost_stage['inputs']['geometry']!=certificate['identity']):
                    raise ValueError('Action dependency identities differ')
                self.layers.add(reference(layer['checks'])/'graph.npz',reference(layer['costs'])/'costs.npz')
            with np.load(self.directory/'index.npz',allow_pickle=False) as f:index=dict(f)
            for name in ('edges','kinds','seconds','stamina','unknown','layer_ids','layer_edges','out_order','out_offsets'):
                setattr(self,name,index[name])
            self.matrix=csr_matrix((index['matrix_data'],index['matrix_indices'],index['matrix_indptr']),shape=(len(self.points),)*2)
            self.edge_lookup=EdgeLookup(self.matrix,index['winner_edges']);self.geometry_ready=True
        else:
            # Historical data remains readable for migration and inspection.
            for name,value in load(self.directory/'graph.npz').items():setattr(self,name,value)
            self.geometry_ready=not hasattr(self,'air_status') or bool(np.all(self.air_status==1))
            self.matrix,self.edge_lookup=self.search_matrix()
            self.out_order=np.argsort(self.edges[:,0],kind='stable')
            self.out_offsets=np.r_[0,np.cumsum(np.bincount(self.edges[:,0],minlength=len(self.points)))]
        self._finish()

    @cached_property
    def ground_areas(self):
        triangles=self.triangles[self.ground_ids]
        area=np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]),axis=1)
        area.flags.writeable=False
        return area

    def phases(self, edge):
        if self.layers:
            geometry,costs=self.layers[int(self.layer_ids[edge])]
            yield from describe_phases(geometry,costs,int(self.layer_edges[edge]))
        else:
            yield int(self.kinds[edge]),self.paths[edge],float(self.seconds[edge]),int(self.unknown[edge])
