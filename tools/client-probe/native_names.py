"""Offline name recovery for the fingerprinted CN 7.2 client; no game process access.

Formulas were read from local native RVAs 0x518f30 and 0x1a4d6b60.
Recovery approach: https://github.com/portra400nc/genshin-il2cpp-re (7.2).
Constants and record layout here belong to the CN executable, not that upstream build.
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
from pathlib import Path
import re
import struct

EXE_SHA256 = '8b014f64b5dc12fbc476e0c362b053abfdd7a1378cd282e4ad81057621dbd6b5'
METADATA_SHA256 = '45dc7a44dc9fc187146c52f6c33de57e2d1c1dcfec57f8736431553460f6ef2a'
MASK64 = (1 << 64) - 1
TYPE_COUNT = 89748
METHOD_COUNT = 741021
ANCHORS = {28: ('Mono.Globalization.Unicode', 'CodePointIndexer'),
           204: ('System', 'Enum'), 314: ('System', 'Type'),
           371: ('System', 'Object'), 405: ('System', 'ValueType'),
           545: ('System.Reflection', 'FieldInfo')}


def checked(data: bytes, offset: int, size: int) -> bytes:
    if offset < 0 or size < 0 or offset + size > len(data):
        raise ValueError('Native metadata read extends outside input')
    return data[offset:offset + size]


def u32(data: bytes, offset: int) -> int:
    return struct.unpack('<I', checked(data, offset, 4))[0]


def decode_name(metadata: bytes, section: int, index: int) -> str:
    if not 0 <= index <= 0xffffffff:
        raise ValueError('Name index must be an unsigned 32-bit value')
    if index == 0xffffffff:
        return ''
    offset, length = index & 0xffffff, index >> 24
    key = (((offset * 0x3eeed96861341169 & MASK64) ^ 0x30f39d3f643e5c2d)
           * 0xdd6acdb15078b176 + 0x34847bce8197a491) & MASK64
    encoded = checked(metadata, section + offset, (length + 7) // 8 * 8)
    decoded = bytearray()
    for (word,) in struct.iter_unpack('<Q', encoded):
        decoded.extend((word ^ key).to_bytes(8, 'little'))
        key = (key + 0x11e1a912269f936d) & MASK64
    return decoded[:length].split(b'\0', 1)[0].decode('utf-8', errors='strict')


class Executable:
    def __init__(self, data: bytes):
        self.data = data
        pe = u32(data, 0x3c)
        if checked(data, pe, 4) != b'PE\0\0':
            raise ValueError('Missing PE signature')
        count = struct.unpack('<H', checked(data, pe + 6, 2))[0]
        table = pe + 24 + struct.unpack('<H', checked(data, pe + 20, 2))[0]
        self.sections = {}
        for j in range(count):
            name, size, rva, raw_size, raw = struct.unpack(
                '<8sIIII', checked(data, table + j * 40, 24))
            checked(data, raw, raw_size)
            self.sections[name.rstrip(b'\0').decode('ascii')] = (rva, size, raw, raw_size)
        exception_rva, exception_size = struct.unpack(
            '<II', checked(data, pe + 24 + 112 + 8 * 3, 8))
        records = checked(data, self.offset(exception_rva), exception_size)
        functions = sorted((a, z) for a, z, _ in struct.iter_unpack('<III', records))
        self.starts = [a for a, _ in functions]
        self.ends = [z for _, z in functions]

    def offset(self, address: int) -> int:
        for rva, _, raw, size in self.sections.values():
            if rva <= address < rva + size:
                return raw + address - rva
        raise ValueError(f'RVA {address:#x} has no file bytes')

    def owner(self, address: int) -> int | None:
        j = bisect.bisect_right(self.starts, address) - 1
        return self.starts[j] if j >= 0 and address < self.ends[j] else None

    def literal_references(self, literals: list[dict]) -> list[dict]:
        slots = {0x5ac9e20 + item['index'] * 8: item for item in literals
                 if re.search('climb|jumpupwall', item['value'], re.I)}
        result = []
        for name in ('.text', 'il2cpp', '.upx0'):
            rva, _, raw, size = self.sections[name]
            code = self.data[raw:raw + size]
            for match in re.finditer(rb'[\x48\x4c]\x8b[\x05\x0d\x15\x1d\x25\x2d\x35\x3d](....)', code, re.S):
                address = rva + match.start()
                target = address + 7 + struct.unpack('<i', match[1])[0]
                if target in slots:
                    result.append(dict(instruction_rva=address, function_rva=self.owner(address),
                                       literal=slots[target], evidence='RIP-load candidate; inspect function body'))
        return result


def recover(exe: bytes, metadata: bytes) -> tuple[list[dict], dict]:
    if hashlib.sha256(exe).hexdigest() != EXE_SHA256 or hashlib.sha256(metadata).hexdigest() != METADATA_SHA256:
        raise ValueError('Inputs do not match the inspected CN 7.2 build')
    header = checked(exe, 0x2805080, 0x210)
    if header[:4] != b'MHY\0':
        raise ValueError('Missing embedded metadata header')
    strings = 0x210 + (u32(header, 0x70) ^ 0x18202ccc)
    types = 0x210 + ((u32(header, 0x64) + 0xa7932555) & 0xffffffff)
    if decode_name(metadata, strings, 0x08000000) != 'mscorlib':
        raise ValueError('Core library name anchor failed')
    checked(metadata, types, TYPE_COUNT * 70)
    rows = []
    method_total = 0
    for j in range(TYPE_COUNT):
        start = types + j * 70
        namespace = decode_name(metadata, strings, u32(metadata, start + 0x14) ^ 0x149e96f1)
        name = decode_name(metadata, strings, (u32(metadata, start + 0x18) + 0xa285a06d) & 0xffffffff)
        if j in ANCHORS and (namespace, name) != ANCHORS[j]:
            raise ValueError(f'Type anchor failed: {j}')
        method_start = u32(metadata, start + 0x0c) ^ 0x5abb91bd
        method_count = (struct.unpack('<H', checked(metadata, start + 0x3a, 2))[0] - 0x40e6) & 0xffff
        # Start-key recovered from table ordering, independently checked against all counts.
        if method_start != (method_total if method_count else 0xffffffff):
            raise ValueError(f'Non-contiguous method ownership at type {j}')
        rows.append(dict(index=j, namespace=namespace, name=name, record_offset=start,
                         method_start=method_start, method_count=method_count))
        method_total += method_count
    if method_total != METHOD_COUNT:
        raise ValueError('Method counts do not cover the inspected method table')
    return rows, dict(strings_file_offset=strings, types_file_offset=types,
                      types_count=len(rows), checked_anchors=len(ANCHORS) + 1,
                      name_decoder_rva=0x518f30, type_resolver_rva=0x1a4d6b60)


def recover_method_names(exe: bytes, metadata: bytes, strings: int) -> list[dict]:
    """Name-index formula from the local method-name fallback at RVA 0x531d30.

    Call only after recover() validates the input fingerprints and name anchors.
    Native method pointers are checked with independent Object method instructions.
    """
    header = checked(exe, 0x2805080, 0x210)
    section = 0x210 + (u32(header, 0xb0) ^ 0x51324a1f)
    checked(metadata, section, METHOD_COUNT * 26)
    rows = []
    executable = Executable(exe)
    for j in range(METHOD_COUNT):
        start = section + j * 26
        key = ((((j * 0x1639) & 0xffffffff) ^ 0x5e01c03b) * 0xe80cb335) & 0xffffffff
        index = (u32(metadata, start + 8) + key + 0xfbe8c94d) & 0xffffffff
        pointer = struct.unpack('<Q', checked(exe, 0x28a3ad0 + j * 8, 8))[0]
        rva = pointer - 0x140000000 if pointer else None
        if rva is not None:
            executable.offset(rva)
        rows.append(dict(index=j, name=decode_name(metadata, strings, index),
                         record_offset=start, code_rva=rva))
    for j, name, instructions in [(3869, '.ctor', b'\xc3'),
                                   (3870, 'Equals', bytes.fromhex('48 39 d1 0f 94 c0 c3')),
                                   (3874, 'GetType', bytes.fromhex('48 8b 09 48 83 c1 10'))]:
        row = rows[j]
        if row['name'] != name or row['code_rva'] is None or checked(
                exe, executable.offset(row['code_rva']), len(instructions)) != instructions:
            raise ValueError(f'Native method pointer anchor failed: Object.{name}')
    return rows


def main():
    from mygi.config import load_settings
    from mygi.records import RunRecord
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--client', required=True, type=Path)
    parser.add_argument('--literals', required=True, type=Path)
    args = parser.parse_args()
    exe = (args.client / 'YuanShen.exe').read_bytes()
    metadata = (args.client / 'YuanShen_Data/Native/Data/Metadata/global-metadata.dat').read_bytes()
    literal_bytes = args.literals.read_bytes()
    settings = load_settings()
    record = RunRecord(settings.runs, settings.project, 'native-metadata', dict(
        client=str(args.client), exe_sha256=EXE_SHA256, metadata_sha256=METADATA_SHA256,
        literals_source=str(args.literals), literals_sha256=hashlib.sha256(literal_bytes).hexdigest()))
    try:
        rows, evidence = recover(exe, metadata)
        methods = recover_method_names(exe, metadata, evidence['strings_file_offset'])
        references = Executable(exe).literal_references(json.loads(literal_bytes))
        owners = {}
        for row in rows:
            for j in range(row['method_start'], row['method_start'] + row['method_count']):
                method = methods[j]
                if method['code_rva'] is not None:
                    owners.setdefault(method['code_rva'], []).append(dict(
                        type_index=row['index'], namespace=row['namespace'], type_name=row['name'],
                        method_index=j, method_name=method['name']))
        for reference in references:
            reference['owners'] = owners.get(reference['function_rva'], [])
        record.output('types', rows)
        record.output('method-names', methods)
        record.output('climbing-code-references', references)
        record.output('findings', dict(**evidence, native_motion_algorithm_recovered=False,
            reference_count=len(references), method_names_count=len(methods),
            sources=['https://github.com/portra400nc/genshin-il2cpp-re/tree/7.2',
                     'https://github.com/kuma-dayo/gi-stringliteral'],
            next_step='Identify mixed-name FSM types through native code references; inspect wall input and collision functions.'))
        record.finish('succeeded')
        print(json.dumps(dict(record_id=record.id, **evidence, reference_count=len(references))))
    except Exception as error:
        record.finish('failed', str(error))
        raise


if __name__ == '__main__':
    main()
