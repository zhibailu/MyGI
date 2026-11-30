"""Move meaningful library regressions without importing experiment orchestration."""
import ast
from pathlib import Path
from migrate_sources import translate

ROOT = Path(__file__).resolve().parents[2]
SELECT = {
    'modules-base': ['test_camera_sector.py', 'test_scene_coordinates.py', 'test_routing.py', 'test_visits.py'],
    'terrain-lab': ['test_geometry.py', 'test_core.py', 'test_ground_navigation.py',
                    'test_scene_instances.py', 'test_scene_resources.py', 'test_climbing.py',
                    'test_position_recovery.py', 'test_flower_vision.py'],
}


def main():
    if (ROOT/"tests").exists():
        raise FileExistsError("Migration already completed; maintained regressions must not be overwritten")
    (ROOT/'tests/__init__.py').write_text('',encoding='utf-8')
    for folder,names in SELECT.items():
        key = 'base' if folder=='modules-base' else 'terrain'
        target=ROOT/'tests'/key
        target.mkdir(exist_ok=True)
        (target/'__init__.py').write_text('',encoding='utf-8')
        for name in names:
            source=ROOT/folder/'tests'/name
            text=translate(source.read_text(encoding='utf-8'),'modules_base' if key=='base' else 'terrain_lab')
            text=text.replace('ROOT = Path(__file__).resolve().parents[2]',
                              'ROOT = Path(__file__).resolve().parents[2]')
            text=text.replace('ROOT/"tests/fixtures','ROOT/"tests/fixtures/'+key)
            text=text.replace("ROOT/'tests/fixtures", "ROOT/'tests/fixtures/"+key)
            text=text.replace("ROOT/'runs'", "ROOT/'artifacts/test-runs'")
            text=text.replace('ROOT/"runs"', 'ROOT/"artifacts/test-runs"')
            text=text.replace("ROOT/'assets/", "load_settings().resources/'")
            text=text.replace('ROOT/"assets/', 'load_settings().resources/"')
            if 'load_settings()' in text:
                # Place after any future import, before the other declarations.
                lines=text.splitlines(keepends=True); module=ast.parse(text)
                index=1 if not module.body or not isinstance(module.body[0],ast.Expr) else module.body[0].end_lineno
                for node in module.body:
                    if isinstance(node,ast.ImportFrom) and node.module=='__future__':index=node.end_lineno
                lines.insert(index,'\nfrom mygi.config import load_settings\n')
                text=''.join(lines)
            (target/name).write_text(text,encoding='utf-8')
    (ROOT/'artifacts/test-runs').mkdir(parents=True,exist_ok=True)


if __name__=='__main__':main()
