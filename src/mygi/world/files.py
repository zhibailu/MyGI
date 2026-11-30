"""Containment and integrity of prepared files, independent of source readers."""
import hashlib
from pathlib import Path


def contained(root, path):
    path=Path(path).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('Prepared resource escaped its root')
    return path


def verified(path, expected):
    with path.open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=expected:
            raise ValueError('Prepared resource fingerprint mismatch: '+path.name)
    return path
