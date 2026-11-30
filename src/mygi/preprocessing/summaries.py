"""Sealed array summaries let cache planning avoid decoding unchanged graphs."""
import json
import numpy as np
from .store import digest, reusable, complete, write_json, function_rules, verify_stage
from .storage import load


def summarize(g):
    return dict(constraints=np.unique(g['constraints']).tolist(),
                modes=np.unique(g['phase_modes']).tolist(),
                metrics=np.any(g['metrics']!=0,axis=0).astype(int).tolist(),
                resources=bool(np.any(g['resource_metrics'])),
                spans=len(g['paths']),edges=len(g['edges']))


def geometry_info(project, root, directory, geometry=None):
    sealed=verify_stage(directory)
    inputs=dict(graph=sealed['files']['graph.npz'],summary=function_rules(project,'preprocessing/summaries.py','summarize'))
    output=root/'summaries'/digest(inputs)
    if not reusable(output,inputs):
        info=summarize(load(directory/'graph.npz') if geometry is None else geometry)
        output.mkdir(parents=True,exist_ok=True);write_json(output/'summary.json',info)
        complete(output,inputs,['summary.json'])
    return json.loads((output/'summary.json').read_text(encoding='utf-8'))


def pricing_basis(info):
    return dict(metrics=np.array([info['metrics']]),resource_metrics=np.array([[info['resources'],0,0]]))
