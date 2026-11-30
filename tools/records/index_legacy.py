"""Index historical evidence without moving, deleting or reclassifying it."""
import json
import hashlib
from pathlib import Path

from mygi.config import load_settings
from mygi.records import RunRecord


def index_legacy(settings):
    record = RunRecord(settings.runs, settings.project, 'legacy-index',
                       {'purpose':'historical evidence inventory; acceptance not inferred'})
    try:
        entries = []
        for name in ('verification', 'research', 'runs', 'legacy'):
            root = settings.project/'artifacts'/name
            if not root.exists(): continue
            for path in root.rglob('*'):
                if not path.is_file() or any(part in {'.git','node_modules','bin','obj','frames','upstream'}
                                            for part in path.relative_to(root).parts):
                    continue
                # Original run frames stay reachable through their run record.
                with path.open('rb') as source:
                    digest = hashlib.file_digest(source,'sha256').hexdigest()
                entries.append(dict(path=path.relative_to(settings.project).as_posix(),
                                    bytes=path.stat().st_size, sha256=digest))
        record.output('historical-evidence', {'entries':entries, 'acceptance':'unknown',
                                             'original_paths_preserved':True})
        record.finish('succeeded')
        return dict(record_id=record.id, files=len(entries))
    except Exception as error:
        record.finish('failed',str(error))
        raise


if __name__ == '__main__':
    print(json.dumps(index_legacy(load_settings()),ensure_ascii=False))
