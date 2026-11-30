"""Offline projection of the world browser contract into installed block data."""
import gzip
import json
import shutil

from .regions import verified
from .holding_data import save_surfaces


def write_payload(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')
    path.write_bytes(gzip.compress(raw, compresslevel=9, mtime=0))


def compile_world(regions, keys, output, region='mondstadt', *, display_step=.01, progress=print):
    """Seal exact consumer responses; share referenced binary assets by content."""
    blocks = {}; textures = {}
    shared = output/'shared'; shared.mkdir(parents=True, exist_ok=True)

    def asset(path, expected, suffix):
        source = verified(path, expected)
        target = shared/(expected+suffix)
        if not target.exists():
            shutil.copyfile(source, target)
        return target.relative_to(output).as_posix()

    write_payload(output/'region.json.gz', regions.index(region))
    for key in keys:
        progress('compiling world '+key, flush=True)
        doc, objects, assets, ref = regions.prepared_window(region, key)
        files = {name: dict(file=asset(path, expected, '.meshbin'), sha256=expected)
                 for name, (path, expected) in assets.items()}
        # Store the single-block appearance contract before window assembly.
        from .display import DisplayResources
        display = DisplayResources(regions.settings.preparation_resources).for_scene(doc, objects)
        for row in display['objects'].values():
            if row.get('preview'):
                digest = row['preview']['texture']
                textures[digest] = asset(regions.display_texture(digest), digest, '.png')
        target = output/'blocks'/key/'world.json.gz'
        target.parent.mkdir(parents=True,exist_ok=True)
        holding=regions.holding_surfaces(region,key)
        save_surfaces(target.with_name('holding.npz'),holding.pop('surfaces'),display_step)
        holding['file']=target.with_name('holding.npz').relative_to(output).as_posix()
        row = dict(document=doc, objects=objects, assets=files, ref=ref,
                   detail=regions.detail(region, key), display=display,
                   holding=holding,
                   navigation_surface=regions.navigation_polygons(region, key))
        write_payload(target, row)
        blocks[key] = target.relative_to(output).as_posix()
    return dict(region=region, regions=regions.list(), blocks=blocks, textures=textures,
                display_fingerprint=regions.display_fingerprint(region),display_coordinate_step=display_step)
