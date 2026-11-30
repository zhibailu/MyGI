"""Legacy sector resource tables and their actual AssetBundle target pointers.

Unknown flags stay opaque. Resource resolution does not imply scene activation.
"""
from dataclasses import dataclass
import json
from pathlib import Path
import struct


@dataclass(frozen=True)
class ResourceRecipe:
    key: int
    references: tuple[int, ...]
    lods: tuple[tuple[int, int, int], ...]
    factors: tuple[float, float] | None
    tail_references: tuple[int, int]
    form: str = 'lod_recipe'
    # Word positions in the serialized fixed record, retained without assigning
    # resource semantics. Nonzero values here are NOT missing prefab hashes.
    opaque_fields: tuple[tuple[int, int], ...] = ()


def decode_finmap(path: Path):
    data = path.read_bytes()
    at = 28

    def read(fmt):
        nonlocal at
        size = struct.calcsize('<'+fmt)
        if at+size > len(data):
            raise ValueError('Truncated SECTR_FinMap')
        value = struct.unpack_from('<'+fmt, data, at)
        at += size
        return value

    length, = read('i')
    if not 0 < length <= 128 or at+length > len(data):
        raise ValueError('Invalid SECTR_FinMap name')
    name = data[at:at+length].decode('utf-8', errors='strict')
    at = (at+length+3)//4*4

    def count():
        n, = read('i')
        if not 0 <= n <= len(data)//4:
            raise ValueError('Invalid SECTR_FinMap count')
        return n

    first = [read('7Q') for _ in range(count())]
    second = []
    for _ in range(count()):
        key, *opaque = read('4Q')
        lods = tuple(read('iQi') for _ in range(count()))
        a, b, c, d = read('2f2Q')
        second.append(ResourceRecipe(key, (), lods, (a,b), (c,d),
            opaque_fields=tuple(enumerate(opaque, 1))))
    if at != len(data):
        raise ValueError('Unconsumed SECTR_FinMap bytes')
    return name, first, second


def finmap_paths(directory: Path):
    """Use the actual MonoScript pointer, never numeric behaviour-name guesses."""
    for index in sorted(directory.glob('*/assets.jsonl')):
        with index.open(encoding='utf-8') as stream:
            for line in stream:
                cab = json.loads(line)
                scripts = {e['id']: e['name'] for e in cab['entries'] if e['kind']=='script'}
                for e in cab['entries']:
                    if (e['kind']=='behaviour' and e['scriptFile']==0 and
                            scripts.get(e['scriptPath'])=='SECTR_FinMap'):
                        yield index.parent/cab['cab']/f"{e['id']}.raw"


def load_recipes(directory: Path, keys: set[int]):
    recipes, evidence = {}, {}
    for path in finmap_paths(directory):
        _, first, records = decode_finmap(path)
        records = [ResourceRecipe(r[0],tuple(r[3:5]),(),None,(0,0),'prefab_references',
                       tuple((i,r[i]) for i in (1,2,5,6)))
                   for r in first]+records
        for recipe in records:
            key = recipe.key & 0xffffffff
            if key not in keys:
                continue
            if key in recipes and recipes[key] != recipe:
                raise ValueError(f'Ambiguous sector resource key {key}')
            recipes[key] = recipe
            evidence.setdefault(key, []).append(str(path))
    return recipes, evidence


@dataclass(frozen=True)
class BundleReferences:
    targets: dict
    ambiguous: dict


def resolve_bundle_references(index: Path, hashes: set[int]) -> BundleReferences:
    # GI container names hold AssetIndex.Last: the middle 32 bits of its hash.
    # Reject collisions rather than choosing whichever bundle was read first.
    wanted = {(h >> 8) & 0xffffffff for h in hashes if h}
    candidates = {}
    with index.open(encoding='utf-8') as reader:
        for line in reader:
            row = json.loads(line)
            for bundle in row['bundles']:
                for entry in bundle['containers']:
                    try:
                        last = int(entry['name']) & 0xffffffff
                    except ValueError:
                        continue
                    if last not in wanted:
                        continue
                    file_id = entry['file']
                    if not 0 <= file_id <= len(bundle['externals']):
                        raise ValueError('Invalid resource target PPtr')
                    cab = (bundle['externals'][file_id-1].rsplit('/',1)[-1]
                           if file_id else bundle['cab'])
                    target = dict(source=row['source'],sha256=row['sha256'],
                                  cab=cab,path=entry['path'])
                    identity = (cab.lower(),entry['path'])
                    candidates.setdefault(last,{})[identity] = target
    result, ambiguous = {}, {}
    for value in hashes:
        entries = candidates.get((value >> 8) & 0xffffffff,{})
        if len(entries)>1:
            ambiguous[value] = list(entries.values())
        elif entries:
            result[value] = next(iter(entries.values()))
    return BundleReferences(result, ambiguous)


def resolve_bundle_targets(index: Path, hashes: set[int]):
    references = resolve_bundle_references(index, hashes)
    if references.ambiguous:
        raise ValueError(f'Ambiguous AssetIndex.Last for {next(iter(references.ambiguous))}')
    return references.targets
