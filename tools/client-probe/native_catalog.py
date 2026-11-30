"""Portable SQLite catalog of an existing native-metadata record; queries need no client."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def build(record: Path, literals: Path, destination: Path, *, bodies: Path | None = None):
    manifest = read(record / 'manifest.json')
    if manifest['kind'] != 'native-metadata' or manifest['status'] != 'succeeded':
        raise ValueError('Catalog requires a successful native-metadata record')
    if hashlib.sha256(literals.read_bytes()).hexdigest() != manifest['configuration']['literals_sha256']:
        raise ValueError('Literal input differs from the extraction record')
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    db = sqlite3.connect(destination)
    try:
        db.executescript('''
            CREATE TABLE provenance(key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE types(id INTEGER PRIMARY KEY, namespace TEXT, name TEXT, record_offset INTEGER);
            CREATE TABLE methods(id INTEGER PRIMARY KEY, type_id INTEGER NOT NULL REFERENCES types(id),
                                 name TEXT, rva INTEGER, record_offset INTEGER);
            CREATE TABLE literals(id INTEGER PRIMARY KEY, value TEXT);
            CREATE TABLE refs(instruction_rva INTEGER, function_rva INTEGER, literal_id INTEGER REFERENCES literals(id));
            CREATE TABLE annotations(rva INTEGER PRIMARY KEY, role TEXT, evidence TEXT, scope TEXT);
            CREATE TABLE bodies(rva INTEGER PRIMARY KEY, pseudocode TEXT, sha256 TEXT);
        ''')
        db.executemany('INSERT INTO provenance VALUES(?,?)',
                       ((k, json.dumps(v, ensure_ascii=False)) for k, v in manifest['configuration'].items()))
        types = read(record / manifest['outputs']['types'])
        methods = read(record / manifest['outputs']['method-names'])
        db.executemany('INSERT INTO types VALUES(?,?,?,?)',
                       ((t['index'], t['namespace'], t['name'], t['record_offset']) for t in types))
        db.executemany('INSERT INTO methods VALUES(?,?,?,?,?)',
                       ((m['index'], t['index'], m['name'], m['code_rva'], m['record_offset'])
                        for t in types for m in methods[t['method_start']:t['method_start']+t['method_count']]))
        db.executemany('INSERT INTO literals VALUES(?,?)', ((r['index'], r['value']) for r in read(literals)))
        db.executemany('INSERT INTO refs VALUES(?,?,?)',
                       ((r['instruction_rva'], r['function_rva'], r['literal']['index'])
                        for r in read(record / manifest['outputs']['climbing-code-references'])))
        annotations = read(Path(__file__).with_name('native_annotations.json'))
        db.executemany('INSERT INTO annotations VALUES(?,?,?,?)',
                       ((int(a['rva'], 0), a['role'], a['evidence'], a['scope']) for a in annotations))
        if bodies is not None:
            for path in sorted(bodies.glob('*.c')):
                content = path.read_bytes()
                db.execute('INSERT INTO bodies VALUES(?,?,?)',
                           (int(path.stem, 16), content.decode('utf-8'), hashlib.sha256(content).hexdigest()))
        db.executescript('''
            CREATE INDEX method_name ON methods(name);
            CREATE INDEX method_rva ON methods(rva);
            CREATE INDEX method_type ON methods(type_id);
            CREATE INDEX ref_literal ON refs(literal_id);
            CREATE VIRTUAL TABLE search USING fts5(kind UNINDEXED, id UNINDEXED, name, tokenize='trigram');
            INSERT INTO search SELECT 'type',id,namespace||'.'||name FROM types;
            INSERT INTO search SELECT 'method',id,name FROM methods;
            INSERT INTO search SELECT 'literal',id,value FROM literals;
        ''')
        db.commit()
    finally:
        db.close()


def query(database: Path, *, search=None, type_id=None, rva=None):
    with closing(sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        db.row_factory = sqlite3.Row
        if search is not None:
            # Bind a quoted FTS phrase; user text never becomes SQL or FTS operators.
            sql, args = 'SELECT kind,id,name FROM search WHERE search MATCH ? LIMIT 40', ('"'+search.replace('"','""')+'"',)
        elif type_id is not None:
            sql, args = '''SELECT m.*,t.namespace,t.name AS type_name FROM methods m
                            JOIN types t ON t.id=m.type_id WHERE t.id=? ORDER BY m.id''', (type_id,)
        else:
            rows = [dict(r) for r in db.execute('''SELECT m.*,t.namespace,t.name AS type_name FROM methods m
                JOIN types t ON t.id=m.type_id WHERE m.rva=?''', (rva,))]
            refs = [dict(r) for r in db.execute('''SELECT r.instruction_rva,l.value FROM refs r
                JOIN literals l ON l.id=r.literal_id WHERE r.function_rva=?''', (rva,))]
            notes = [dict(r) for r in db.execute('SELECT * FROM annotations WHERE rva=?', (rva,))]
            body = db.execute('SELECT * FROM bodies WHERE rva=?', (rva,)).fetchone()
            return dict(methods=rows, literals=refs, annotations=notes, body=dict(body) if body else None)
        return [dict(r) for r in db.execute(sql, args)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    export = sub.add_parser('build')
    export.add_argument('--record', type=Path, required=True)
    export.add_argument('--literals', type=Path, required=True)
    export.add_argument('--output', type=Path)
    export.add_argument('--bodies', type=Path)
    lookup = sub.add_parser('query')
    lookup.add_argument('database', type=Path)
    group = lookup.add_mutually_exclusive_group(required=True)
    group.add_argument('--search')
    group.add_argument('--type', type=int, dest='type_id')
    group.add_argument('--rva', type=lambda v: int(v, 0))
    args = parser.parse_args()
    if args.command == 'build':
        if args.output is not None:
            build(args.record, args.literals, args.output, bodies=args.bodies)
            print(args.output.resolve())
        else:
            # Project exports have one owner and retain the original extraction.
            from mygi.config import load_settings
            from mygi.records import RunRecord
            settings = load_settings()
            source = read(args.record / 'manifest.json')
            run = RunRecord(settings.runs, settings.project, 'native-catalog',
                            source['configuration'], parent_id=source['id'])
            try:
                destination = run.path / 'outputs/native-catalog.sqlite'
                build(args.record, args.literals, destination, bodies=args.bodies)
                run.output('catalog', dict(file='outputs/native-catalog.sqlite',
                    sha256=hashlib.sha256(destination.read_bytes()).hexdigest()))
                run.finish('succeeded')
                print(destination.resolve())
            except Exception as error:
                run.finish('failed', str(error))
                raise
    else:
        print(json.dumps(query(args.database, search=args.search, type_id=args.type_id, rva=args.rva), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
