"""Shared lab paths, HTTP download and file hashing helpers."""
import hashlib
from pathlib import Path
from urllib.request import Request, urlopen




def request(url):
    return urlopen(Request(url, headers={'User-Agent': 'MyGI-Terrain-Lab/0.1'}), timeout=60)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as reader:
        for block in iter(lambda: reader.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()
