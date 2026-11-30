"""Compile the current scene catalogue; activation is an explicit final step."""
import argparse
import json
from pathlib import Path

from mygi.config import load_settings
from mygi.preprocessing.package import compile_package, activate_package


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path)
    parser.add_argument('--source-directory', type=Path, help='Override one preparation source from config/surface-build.json')
    parser.add_argument('--activate', action='store_true')
    args = parser.parse_args()
    settings = load_settings(args.project)
    output = compile_package(settings, settings.data/'runtime/mondstadt', source_directory=args.source_directory)
    if args.activate:
        activate_package(settings,output,source_directory=args.source_directory)
    print(json.dumps(dict(package=str(output), bytes=sum(p.stat().st_size for p in output.rglob('*') if p.is_file())), indent=2))


if __name__ == '__main__':main()
