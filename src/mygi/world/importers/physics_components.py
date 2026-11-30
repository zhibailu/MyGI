"""Exact serialized component facts for the inspected CN 7.2 custom Unity build.

Field names/order are cross-checked against the offline executable's transfer
descriptors AND binary readers. This does not establish runtime initialization,
scene conditions, contact response, or movement eligibility. Unknown layouts fail.
Evidence: native executable SHA256 8b014f64b5dc12fbc476e0c362b053abfdd7a1378cd282e4ad81057621dbd6b5.
Common descriptor/read: RVA 15610e0/15615a0 (read tail checked in disassembly).
Box: 156a720/156a9d0; capsule: 156bb30/156be50;
sphere: 15255a0/1525720; mesh: 1559ff0/155a3c0;
terrain: 117c2d0/117e300. RVAs are hexadecimal.
"""
import math
import struct


LAYOUT = 'cn72-custom-unity2017-physics-v1'
UNITY_VERSION = '2017.4.30f1\n2'
KINDS = frozenset(('MeshCollider', 'BoxCollider', 'SphereCollider', 'CapsuleCollider', 'TerrainCollider'))


class Reader:
    def __init__(self, raw):
        self.raw, self.at = raw, 0

    def values(self, fmt):
        size = struct.calcsize('<'+fmt)
        if self.at+size > len(self.raw):
            raise ValueError('Truncated physics component')
        result = struct.unpack_from('<'+fmt, self.raw, self.at)
        self.at += size
        return result

    def integer(self):
        return self.values('i')[0]

    def pointer(self):
        file_id, path_id = self.values('iq')
        if file_id < 0:
            raise ValueError('Negative physics PPtr file index')
        return dict(m_FileID=file_id, m_PathID=path_id)

    def boolean(self):
        value = self.values('B')[0]
        if value not in (0, 1):
            raise ValueError('Invalid serialized physics boolean')
        return bool(value)

    def floats(self, count):
        values = self.values('f'*count)
        if not all(math.isfinite(value) for value in values):
            raise ValueError('Nonfinite physics component')
        return list(values)

    def align(self):
        self.at = (self.at+3)&~3
        if self.at > len(self.raw):
            raise ValueError('Truncated physics alignment')

    def finish(self):
        if self.at != len(self.raw):
            raise ValueError('Unsupported physics component tail')


def decode_game_object(raw):
    reader = Reader(raw)
    count = reader.integer()
    if not 0 <= count <= (len(raw)-15)//12:
        raise ValueError('Invalid GameObject component count')
    components = [reader.pointer() for _ in range(count)]
    layer, size = reader.values('ii')
    if not 0 <= layer < 32 or not 0 <= size <= len(raw)-reader.at:
        raise ValueError('Invalid GameObject layer/name')
    name = raw[reader.at:reader.at+size].decode('utf-8', errors='strict')
    reader.at += size
    reader.align()
    tag = reader.values('H')[0]
    active = reader.boolean()
    reader.finish()
    return dict(name=name, components=components, layer=layer, tag=tag, active_self=active)


def decode_collider(raw, kind, *, unity_version):
    if unity_version != UNITY_VERSION or kind not in KINDS:
        raise ValueError('Unsupported physics build or component kind')
    reader = Reader(raw)
    result = dict(layout=LAYOUT, kind=kind, game_object=reader.pointer(), material=reader.pointer())
    # TerrainCollider's native virtual capability excludes the trigger field.
    result['is_trigger'] = False if kind == 'TerrainCollider' else reader.boolean()
    result['enabled'] = reader.boolean()
    reader.align()
    result['walk_run_surface_type'], result['climb_surface_type'] = reader.values('ii')
    reader.align()
    result['is_scene_query'] = reader.boolean()
    reader.align()
    result['is_local_pose_convertibility'] = reader.boolean()
    reader.align()
    if reader.at != 44:
        raise ValueError('Unsupported common physics header')
    if kind == 'MeshCollider':
        result['convex'] = reader.boolean()
        reader.align()
        result['cooking_options'] = reader.integer()
        result['skin_width'] = reader.floats(1)[0]
        result['mesh'] = reader.pointer()
        result['use_range_infos'] = reader.boolean()
        reader.align()
        count = reader.integer()
        if not 0 <= count <= (len(raw)-reader.at)//16:
            raise ValueError('Invalid MeshCollider range count')
        result['range_infos'] = [dict(zip(('range_end', 'walk_run_surface_type', 'climb_surface_type', 'tag'),
                                               reader.values('4i'))) for _ in range(count)]
        reader.align()
    elif kind == 'BoxCollider':
        result['size'], result['center'], result['local_angle'] = (reader.floats(3) for _ in range(3))
    elif kind == 'CapsuleCollider':
        result['radius'], result['height'] = reader.floats(2)
        result['direction'] = reader.integer()
        if result['direction'] not in (0, 1, 2):
            raise ValueError('Invalid capsule axis')
        result['center'], result['local_angle'] = reader.floats(3), reader.floats(3)
    elif kind == 'SphereCollider':
        result['radius'], result['center'] = reader.floats(1)[0], reader.floats(3)
    elif kind == 'TerrainCollider':
        result['terrain_data'], result['enable_tree_colliders'] = reader.pointer(), reader.boolean()
    reader.finish()
    return result
