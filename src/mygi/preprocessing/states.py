"""Stationary state sampling, independent of action generation and pricing."""
import numpy as np
from mygi.world.holding import surface_pose,pose_roots
from mygi.world.holding_surfaces import patch_batches


def canonical(states):
    """Keep stable domain-local IDs at every candidate-generation entrance."""
    order=np.argsort(states['modes'],kind='stable')
    return {name:value[order] for name,value in states.items()}


def poses(points, normals, body):
    """Vector form of holding.surface_pose, with identical capsule placement."""
    return pose_roots(points,normals,body,normals[:,1]>=np.cos(np.radians(body.stand_slope)))


def sample(world, model, spacing=2., progress=print):
    scene,mesh,tags,bounds,water,_=world
    body=model.body
    def report(stage,done,total):
        if done==total or done%4096<512:progress(f'{stage} {done}/{total}',flush=True)
    faces=[];face_modes=[]
    for i,t in enumerate(mesh.triangles):
        n=mesh.face_normals[i]
        mode,root=surface_pose(t.mean(axis=0),n,body,
            climbable=tags[i] in model.permissions.climb_tags)
        if mode not in ('stand','climb'):continue
        faces.append(i);face_modes.append(0 if mode=='stand' else 1)
    faces=np.asarray(faces,np.int64);face_modes=np.asarray(face_modes,np.uint8)
    parts=[];owner_parts=[];checked=0
    for ids,patches in patch_batches(mesh.triangles[faces],spacing,scene.query_batch_size(4096)):
        p=patches.mean(axis=1);keep=np.all((p>=bounds[0])&(p<=bounds[1]),axis=1)
        patches=patches[keep];ids=ids[keep]
        roots=poses(p[keep],mesh.face_normals[faces[ids]],body)
        clear=np.ones(len(roots),bool)
        for tile in water:
            heights=tile.heights_at(roots[:,[0,2]])
            clear &= ~(np.isfinite(heights)&(heights-roots[:,1]>body.height*body.stop_swim_height_ratio))
        # Submit a ready batch immediately. Do not construct the whole host
        # sample set before allowing the device to start checking it.
        clear &= scene.capsules_clear_mask(roots+[0,body.radius,0],roots+[0,body.height-body.radius,0],body.radius,tolerance=1e-6)
        parts.append(patches[clear]);owner_parts.append(ids[clear]);checked+=len(roots)
        report('states',checked,checked)
    triangles=np.concatenate(parts) if parts else np.empty((0,3,3))
    owners=np.concatenate(owner_parts) if owner_parts else np.empty(0,np.int64)
    normals=mesh.face_normals[faces[owners]];modes=face_modes[owners]
    contacts=triangles.mean(axis=1);points=poses(contacts,normals,body)
    progress(f'valid states {len(points)} walk {sum(modes==0)} climb {sum(modes==1)}',flush=True)
    return dict(triangles=triangles,normals=normals,modes=modes,contacts=contacts,points=points)
