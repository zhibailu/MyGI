"""Read copied client Lua chunks offline; never connect them to a game runtime.

Input is MotionDataExport's payloads.bin/jsonl. The observed client format
omits size_t from the Lua 5.3 header and permutes opcodes. Unknown opcodes
remain explicitly numbered; this is a structural disassembler, not source.
"""

from __future__ import annotations


import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess


HEADER = bytes.fromhex(
    "1b4c7561530119930d0a1a0a0404080878560000000000000000000000287740"
)
# Confirmed against operand shapes and literal call sites in this client.
# Do not silently treat the remaining numbers as standard Lua opcodes.
OPS = {
    **dict(enumerate("ADD SUB MUL MOD POW DIV IDIV BAND BOR BXOR SHL SHR UNM BNOT NOT LEN CONCAT JMP EQ LT LE".split())),
    21: "MOVE", 22: "LOADK", 24: "LOADBOOL", 25: "RETURN",
    26: "GETUPVAL", 27: "SETLIST", 29: "SELF", 30: "FORLOOP",
    31: "SETTABLE", 32: "TAILCALL", 33: "TFORLOOP", 34: "SETTABUP",
    35: "TESTSET", 36: "GETTABUP", 37: "VARARG", 38: "LOADNIL",
    39: "TFORCALL", 40: "SETUPVAL", 41: "GETTABLE", 42: "FORPREP",
    43: "NEWTABLE", 44: "CALL", 45: "CLOSURE", 46: "TEST",
}
STANDARD_OPS = "MOVE LOADK LOADKX LOADBOOL LOADNIL GETUPVAL GETTABUP GETTABLE SETTABUP SETUPVAL SETTABLE NEWTABLE SELF ADD SUB MUL MOD POW DIV IDIV BAND BOR BXOR SHL SHR UNM BNOT NOT LEN CONCAT JMP EQ LT LE TEST TESTSET CALL TAILCALL RETURN FORLOOP FORPREP TFORCALL TFORLOOP SETLIST CLOSURE VARARG EXTRAARG".split()
INTEREST = re.compile(
    r"stamina|climb|glid|swim|fall|jump|fly|GetAvatarPos|RequestInteraction|"
    r"EnableInteraction|GetAvatar.*(?:State|Motion)|SetAvatar.*(?:Pos|Motion)",
    re.I,
)


class Chunk:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0
        self.instruction_offsets = []

    def read(self, fmt: str):
        size = struct.calcsize("<" + fmt)
        if self.pos + size > len(self.data):
            raise ValueError(f"Truncated at {self.pos}")
        result = struct.unpack_from("<" + fmt, self.data, self.pos)
        self.pos += size
        return result[0] if len(result) == 1 else result

    def count(self) -> int:
        count = self.read("I")
        if count > len(self.data):
            raise ValueError(f"Invalid list length {count} at {self.pos}")
        return count

    def string(self):
        size = self.read("B")
        if size == 255:
            size = self.read("I")
        if not size:
            return None
        size -= 1
        end = self.pos + size
        if end > len(self.data):
            raise ValueError("String exceeds chunk")
        value = self.data[self.pos:end].decode("utf-8", "strict")
        self.pos = end
        return value

    def function(self, path="0") -> dict:
        source = self.string()
        first, last = self.read("II")
        params, vararg, stack = self.read("BBB")
        count = self.count()
        self.instruction_offsets.extend(range(self.pos, self.pos + count * 4, 4))
        instructions = [self.read("I") for _ in range(count)]
        constants = []
        for _ in range(self.count()):
            kind = self.read("B")
            if kind == 0:
                value = None
            elif kind == 1:
                value = bool(self.read("B"))
            elif kind == 3:
                value = self.read("d")
            elif kind == 19:
                value = self.read("q")
            elif kind in (4, 20):
                value = self.string()
            else:
                raise ValueError(f"Unknown constant tag {kind} at {self.pos}")
            constants.append(value)
        upvalues = [self.read("BB") for _ in range(self.count())]
        children = [self.function(f"{path}.{i}") for i in range(self.count())]
        lines = [self.read("I") for _ in range(self.count())]
        locals_ = [
            (self.string(), self.read("I"), self.read("I"))
            for _ in range(self.count())
        ]
        upnames = [self.string() for _ in range(self.count())]
        return dict(
            path=path, source=source, lineStart=first, lineEnd=last,
            params=params, vararg=vararg, stack=stack, instructions=instructions,
            constants=constants, upvalues=upvalues, children=children,
            lines=lines, locals=locals_, upnames=upnames,
        )

    def parse(self) -> dict:
        if not self.data.startswith(HEADER):
            raise ValueError("Unsupported client Lua header")
        self.pos = len(HEADER)
        upvalues = self.read("B")
        function = self.function()
        if self.pos != len(self.data):
            raise ValueError(f"Trailing bytes: {len(self.data) - self.pos}")
        if upvalues != len(function["upvalues"]):
            raise ValueError("Root upvalue count disagrees with header")
        return function

    def standard_bytes(self) -> bytes:
        """Adapt observed header/opcodes for an ordinary Lua 5.3 decompiler."""
        data = bytearray(self.data)
        for offset in self.instruction_offsets:
            word = struct.unpack_from("<I", data, offset)[0]
            name = OPS.get(word & 63)
            if name is None:
                raise ValueError(f"Unverified opcode {word & 63}")
            struct.pack_into("<I", data, offset, (word & ~63) | STANDARD_OPS.index(name))
        data[5] = 0  # standard format
        data[13:13] = b"\x04"  # omitted size_t header; observed long strings use u32
        return bytes(data)


def walk(function):
    yield function
    for child in function["children"]:
        yield from walk(child)


def literal(value):
    return json.dumps(value, ensure_ascii=False)


class NotLiteralTable(ValueError):
    pass


def literal_tables(function):
    """Fold literal table construction only. No branches, calls or game APIs."""
    allowed = {21, 22, 24, 25, 27, 31, 34, 36, 38, 41, 43}
    if function["children"] or any((w & 63) not in allowed for w in function["instructions"]):
        raise NotLiteralTable("Contains executable logic")
    regs, exports, k = {}, {}, function["constants"]

    def rk(n):
        return k[n - 256] if n >= 256 else regs[n]

    def assign(table, key, value):
        if key is None or isinstance(key, bool):
            raise NotLiteralTable("Unsupported literal key")
        if value is None:
            table.pop(key, None)  # Lua nil removes a field.
        else:
            table[key] = value

    for word in function["instructions"]:
        op = word & 63
        a, b, c = (word >> 6) & 255, (word >> 23) & 511, (word >> 14) & 511
        if op == 43: regs[a] = {}
        elif op == 21: regs[a] = regs[b]
        elif op == 22: regs[a] = k[word >> 14]
        elif op == 24:
            if c: raise NotLiteralTable("Conditional skip")
            regs[a] = bool(b)
        elif op == 38:
            for i in range(a, a + b + 1): regs[i] = None
        elif op == 31: assign(regs[a], rk(b), rk(c))
        elif op == 34:
            if a != 0: raise NotLiteralTable("Non-environment upvalue")
            assign(exports, rk(b), rk(c))
        elif op == 36:
            if b != 0: raise NotLiteralTable("Non-environment upvalue")
            regs[a] = exports[rk(c)]
        elif op == 41: regs[a] = regs[b].get(rk(c))
        elif op == 27:
            if not b or not c: raise NotLiteralTable("Variable SETLIST")
            for i in range(1, b + 1): assign(regs[a], (c - 1) * 50 + i, regs[a + i])
        elif op == 25:
            if b == 2: exports["$return"] = regs[a]
            elif b != 1: raise NotLiteralTable("Variable or multiple return")
            break
    return exports


class LiteralVerifier:
    """Check closed literal chunks against an independent stock Lua 5.3 VM.

    Called only after the no-calls/no-branches/no-closures whitelist succeeds.
    The supplied environment is empty: no game bindings or OS libraries.
    """

    def __init__(self):
        from lupa.lua53 import LuaRuntime
        self.vm = LuaRuntime(encoding=None, register_eval=False, register_builtins=False)
        self.load = self.vm.eval(
            b'function(blob, env) local f,e=load(blob,"literal-check","b",env); '
            b'assert(f,e); return f() end'
        )
        self.table_type = type(self.vm.table())

    def convert(self, value):
        if isinstance(value, self.table_type):
            return {self.convert(k): self.convert(v) for k, v in value.items()}
        if isinstance(value, bytes):
            return value.decode("utf-8", "strict")
        return value

    def check(self, chunk, root, expected):
        strings = [s for s in root["constants"] if isinstance(s, str)]
        strings += [root["source"] or "", *root["upnames"]]
        strings += [item[0] for item in root["locals"]]
        if any(len(s.encode("utf-8")) >= 254 for s in strings if s is not None):
            return False  # The native VM uses 64-bit size_t; do not fake long strings.
        data = bytearray(chunk.standard_bytes())
        data[13] = 8  # size_t width only; every string above is in the short form.
        env = self.vm.table()
        result = self.load(bytes(data), env)
        actual = self.convert(env)
        if "$return" in expected:
            actual["$return"] = self.convert(result)
        if actual != expected:
            raise ValueError("Literal fold disagrees with independent Lua VM")
        return True


def disassemble(function):
    k = function["constants"]

    def rk(n):
        return literal(k[n - 256]) if n >= 256 else f"R{n}"

    yield (
        f"function {function['path']} lines {function['lineStart']}.."
        f"{function['lineEnd']} params={function['params']} stack={function['stack']}"
    )
    yield "constants: " + literal(k)
    yield "upvalues: " + literal(function["upvalues"])
    for pc, word in enumerate(function["instructions"]):
        op = word & 63
        a, b, c = (word >> 6) & 255, (word >> 23) & 511, (word >> 14) & 511
        bx = word >> 14
        name = OPS.get(op, f"UNKNOWN_{op}")
        meaning = ""
        if name == "MOVE": meaning = f"R{a} = R{b}"
        elif name == "LOADK": meaning = f"R{a} = {literal(k[bx])}"
        elif name == "LOADBOOL": meaning = f"R{a} = {bool(b)}; skip_next={bool(c)}"
        elif name == "GETTABUP": meaning = f"R{a} = U{b}[{rk(c)}]"
        elif name == "GETTABLE": meaning = f"R{a} = R{b}[{rk(c)}]"
        elif name == "SETTABLE": meaning = f"R{a}[{rk(b)}] = {rk(c)}"
        elif name == "SELF": meaning = f"R{a+1}=R{b}; R{a}=R{b}[{rk(c)}]"
        elif name == "SUB": meaning = f"R{a} = {rk(b)} - {rk(c)}"
        elif name in ("ADD", "MUL", "DIV", "LT", "LE", "EQ"):
            meaning = f"RK(B)={rk(b)} RK(C)={rk(c)}"
        elif name == "GETUPVAL": meaning = f"R{a} = U{b}"
        elif name == "SETUPVAL": meaning = f"U{b} = R{a}"
        elif name == "SETTABUP": meaning = f"U{a}[{rk(b)}] = {rk(c)}"
        elif name == "JMP": meaning = f"goto {pc + 1 + bx - 131071}"
        elif name == "NEWTABLE": meaning = f"R{a} = {{}}"
        elif name == "CLOSURE": meaning = f"R{a} = function {function['path']}.{bx}"
        elif name == "RETURN": meaning = f"return R{a}..R{a+b-2}" if b else f"return R{a}..top"
        elif name == "CALL":
            args = ", ".join(f"R{i}" for i in range(a + 1, a + b)) if b else "...top"
            result = f"R{a}..R{a+c-2} = " if c > 1 else ("... = " if c == 0 else "")
            meaning = f"{result}R{a}({args})"
        yield f"  {pc:04} {word:08x} {name:12} A={a} B={b} C={c} Bx={bx} {meaning}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--select", default="16,193,17086,17088,15858,20140,21045,25203,28434")
    parser.add_argument("--verify-literals", action="store_true", help="Validate closed literal data using optional lupa.lua53")
    parser.add_argument("--decompile", action="store_true", help="Use the locally built unluac on selected normalized copies")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.mkdir(parents=True)
    normalized = args.out / "normalized"
    normalized.mkdir()
    selected = {int(x) for x in args.select.split(",")}
    verifier = LiteralVerifier() if args.verify_literals else None
    counts, ops, tags = Counter(), Counter(), Counter()
    failures = []
    table_keys = Counter()
    table_path = args.out / "literal-tables.jsonl"
    tables_output = table_path.open("w", encoding="utf-8")
    with (args.archive / "payloads.bin").open("rb") as payload, (args.archive / "payloads.jsonl").open(encoding="utf-8") as index, (args.out / "functions.jsonl").open("w", encoding="utf-8") as output, (args.out / "selected.disasm.txt").open("w", encoding="utf-8") as detail:
        for line in index:
            entry = json.loads(line)
            payload.seek(entry["offset"])
            data = payload.read(entry["bytes"])
            if hashlib.sha256(data).hexdigest().upper() != entry["sha256"]:
                raise ValueError(f"Payload SHA256 mismatch {entry['id']}")
            counts["verifiedPayloads"] += 1
            try:
                chunk = Chunk(data)
                root = chunk.parse()
            except (ValueError, UnicodeError, struct.error, RecursionError) as exc:
                failures.append(dict(id=entry["id"], error=str(exc)))
                continue
            counts["parsedChunks"] += 1
            try:
                tables = literal_tables(root)
            except (NotLiteralTable, KeyError, TypeError):
                tables = None
            if tables is not None:
                counts["literalChunks"] += 1
                if verifier is not None:
                    counts["vmVerifiedLiterals" if verifier.check(chunk, root, tables) else "vmSkippedLongStrings"] += 1
                table_keys.update(str(x) for x in tables)
                interesting = {"dummy_points", "routes", "routes_config", "scene_config", "ActionPanelState", "MoveType", "StateCameraType"}
                if interesting.intersection(tables):
                    tables_output.write(json.dumps(dict(asset=entry, tables=tables), ensure_ascii=False, allow_nan=False) + "\n")
                    counts["exportedTableChunks"] += 1
            if entry["id"] in selected:
                (normalized / f"{entry['id']}.luac").write_bytes(chunk.standard_bytes())
            for fn in walk(root):
                counts["functions"] += 1
                ops.update(word & 63 for word in fn["instructions"])
                strings = [s for s in fn["constants"] if isinstance(s, str)]
                hits = [s for s in strings if INTEREST.search(s)]
                for s in hits: tags[s] += 1
                # The constants are preserved verbatim, not assigned invented field names.
                if hits or entry["id"] in selected:
                    output.write(json.dumps(dict(asset=entry, **{key: value for key, value in fn.items() if key != "children"}), ensure_ascii=False) + "\n")
                if entry["id"] in selected:
                    detail.write(f"\nASSET {entry['id']} aliases={entry['aliases']} sha256={entry['sha256']}\n")
                    detail.write("\n".join(disassemble(fn)) + "\n")
    tables_output.close()
    if args.decompile:
        from mygi.config import load_settings
        tools = load_settings().resources / "tools"
        java = next((tools / "java17-portable").rglob("java.exe"))
        classpath = tools / "unluac-classes"
        results = []
        for path in sorted(normalized.glob("*.luac")):
            target = path.with_suffix(".lua")
            result = subprocess.run(
                [str(java), "-Dfile.encoding=UTF-8", "-cp", str(classpath), "unluac.Main", "--output", str(target.resolve()), str(path.resolve())],
                capture_output=True, text=True, encoding="utf-8", errors="backslashreplace", timeout=40,
            )
            results.append(dict(id=int(path.stem), exit=result.returncode, stderr=result.stderr[-1600:]))
            if result.returncode:
                target.unlink(missing_ok=True)  # Discard this known partial output only.
            else:
                counts["decompiledSelected"] += 1
        (args.out / "decompiler-validation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    summary = dict(counts=counts, opcodes=ops, matchingConstants=tags.most_common(), literalTableKeys=table_keys.most_common(), failures=failures)
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(counts=counts, failures=len(failures), common=tags.most_common(18)), ensure_ascii=False))


if __name__ == "__main__":
    main()
