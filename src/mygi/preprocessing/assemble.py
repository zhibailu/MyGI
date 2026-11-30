"""Select independent layers and assign consumer IDs only at assembly."""
from collections import Counter
from pathlib import Path
import numpy as np
from .partitions import FIELDS
from .index import search_arrays
from .storage import save
from .store import digest, reusable, complete, write_json, rules


def assemble(settings, root, meta, world_key, partitions, layers, payloads, target,
             timing, resources, candidate_inputs, example, elapsed, *, facts=None):
    state_inputs = dict(partitions={name:p.directory.name for name,p in partitions.items()})
    state_key = digest(state_inputs)
    states = root/'states/assemblies'/state_key
    state_new = not reusable(states,state_inputs)
    arrays = {field:np.concatenate([p.arrays[field] for p in partitions.values()]) for field in FIELDS}
    if state_new:
        states.mkdir(parents=True,exist_ok=True)
        save(states/'graph.npz',arrays)
        complete(states,state_inputs,['graph.npz'])
    offsets = {};base = 0
    for name,p in partitions.items():
        offsets[name] = base;base += len(p.arrays['points'])
    inputs = dict(states=state_key,world=world_key,layers=layers,target=target.document(),
                  candidate_inputs=candidate_inputs,example=example,
                  run_mps=timing.speeds['run'],usable_stamina=resources.usable_stamina,
                  rules=rules(settings.project,'preprocessing/assemble.py','preprocessing/index.py',
                              'navigation/surface/search_index.py'))
    if facts:
        inputs['facts']={name:Path(path).relative_to(root).as_posix() for name,path in facts.items()}
    if 'float' in partitions:
        from mygi.movement.swimming import SwimmingModel
        model=SwimmingModel.load(settings.project)
        inputs.update(swim_mps=timing.speeds['swim'],
                      swim_stamina_per_second=model.stamina_per_second)
    output = root/'indexes'/digest(inputs)
    index_new = not reusable(output,inputs)
    if index_new:
        rows=[]
        for i,(layer,payload) in enumerate(zip(layers,payloads)):
            g,c=payload()
            mapping = np.concatenate([np.arange(len(partitions[name].arrays['points']))+offsets[name]
                                      for name in layer['states']])
            n = len(g['edges'])
            rows.append(dict(edges=mapping[g['edges']],kinds=np.full(n,layer['kind'],np.uint8),
                seconds=c['seconds'],stamina=c['stamina'],unknown=c['unknown'],
                layer_ids=np.full(n,i,np.uint16),layer_edges=np.arange(n,dtype=np.int32)))
        payload = {key:np.concatenate([row[key] for row in rows]) for key in rows[0]}
        payload.update(search_arrays(payload['edges'],payload['seconds'],base))
        output.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(output/'index.npz',**payload)
        if example is not None:write_json(output/'air-demo.json',dict(input=example))
        counts = Counter()
        for layer in layers:counts[layer['name']] += layer['passed']
        # Capability metadata belongs to this assembly, not to the source target.
        base_meta={k:v for k,v in meta.items() if not k.startswith(('swim_','dash_'))}
        final = dict(base_meta,schema=3,format='phase-layers-v1',identity=output.name,
            states_ref=states.relative_to(root).as_posix(),world_ref='worlds/'+world_key,
            state_partitions={name:p.directory.relative_to(root).as_posix() for name,p in partitions.items()},
            layers=layers,target=target.document(),states=base,edges=len(payload['edges']),
            geometry_ready=True,pending=0,actions=dict(counts),
            run_mps=timing.speeds['run'],usable_stamina=resources.usable_stamina,
            offline_seconds=elapsed,source_candidates=meta['source_candidates'],candidate_inputs=candidate_inputs,
            limits=[s for s in meta.get('limits',[]) if 'lazily' not in s and 'attach/mantle timing unknown' not in s])
        if facts:final['fact_refs']=inputs['facts']
        if 'float' in partitions:
            final.update(swim_mps=inputs['swim_mps'],swim_stamina_per_second=inputs['swim_stamina_per_second'])
        record = complete(output,inputs,['index.npz']+(['air-demo.json'] if example is not None else []))
        record.update(final);write_json(output/'manifest.json',record)
    return output,dict(states_built=state_new,index_built=index_new)
