"""Verified, append-only extraction of explicitly addressed client CABs."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from uuid import uuid4

from mygi.config import Settings


class ClientExports:
    def __init__(self, output: Path, settings: Settings, *, resume=False, check=None):
        output = settings.preparation_source(output)
        self.output, self.settings = output, settings
        self.check = check or (lambda: None)
        output.mkdir(parents=True, exist_ok=resume)
        self.records = json.loads((output/'exports.json').read_text(encoding='utf-8')) if resume else []
        self.records = [dict(record, directory=str(settings.preparation_source(record['directory'])))
                        if Path(record['directory']).is_absolute() else record for record in self.records]
        if not resume:
            (output/'exports.json').write_text('[]\n', encoding='utf-8')
        self.cabs = set()
        self.display_cabs = set()
        for record in self.records:
            index = json.loads((output/record['directory']/'index.json').read_text(encoding='utf-8'))
            self.cabs.update(cab['fileName'].lower() for cab in index['files'])
            if record.get('display_details'):
                self.display_cabs.update(cab['fileName'].lower() for cab in index['files'])

    def extract(self, targets, *, display_details=False):
        grouped = {}
        for row in targets:
            if row['cab'].lower() in (self.display_cabs if display_details else self.cabs):
                continue
            key = (row['source'], row['sha256'].lower())
            grouped.setdefault(key, set()).add(row['cab'])
        for (source, expected), cabs in grouped.items():
            self.check()
            if (self.output/'STOP').exists():
                raise InterruptedError('Extraction stopped')
            scratch = self.output/'scratch.blk'
            selection = self.output/'scratch-cabs.json'
            destination = self.output/f'export-{len(self.records):04d}-{Path(source).stem}-{uuid4().hex[:8]}'
            try:
                shutil.copyfile(self.settings.preparation_source(source), scratch)
                with scratch.open('rb') as stream:
                    digest = hashlib.file_digest(stream, 'sha256').hexdigest()
                if digest != expected:
                    raise ValueError(f'Client source changed: {source}')
                # File-based selection avoids Windows' command-line size limit
                # without repeatedly parsing the same archive in tiny batches.
                selection.write_text(json.dumps(sorted(cabs)), encoding='utf-8')
                result = subprocess.run([str(self.settings.dotnet), str(self.settings.client_probe),
                    *(['--display'] if display_details else []),
                    '--cabs-file', str(selection.resolve()), str(scratch.resolve()), str(destination.resolve())],
                    capture_output=True, text=True, encoding='utf-8')
                (self.output/f'{destination.name}.log').write_text(result.stdout+'\n'+result.stderr, encoding='utf-8')
                result.check_returncode()
                index = json.loads((destination/'index.json').read_text(encoding='utf-8'))
                actual = {cab['fileName'].lower() for cab in index['files']}
                if actual != {cab.lower() for cab in cabs}:
                    raise ValueError(f'CAB selection incomplete: {cabs}, got {actual}')
                self.cabs.update(actual)
                if display_details:self.display_cabs.update(actual)
                self.records.append(dict(directory=destination.name, source=source, sha256=digest,
                                         display_details=display_details))
                (self.output/'exports.json').write_text(json.dumps(self.records, indent=2), encoding='utf-8')
                print(f'Exported {destination.name}: {len(cabs)} CABs', flush=True)
            finally:
                scratch.unlink(missing_ok=True)
                selection.unlink(missing_ok=True)
