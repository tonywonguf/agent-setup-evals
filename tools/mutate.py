#!/usr/bin/env python3
"""Mutation run for this repository. Only the standard library is necessary.

A mutant is a copy of one source file with one small fault, for example `<=` in the place
of `<`. A test kills a mutant when the test fails on that copy. A mutant that no test kills
is a survivor. The score is the killed mutants divided by the valid mutants.

  tools/mutate.py gen FILE[:FUNCTION,FUNCTION] ... > mutants.jsonl
  tools/mutate.py run --mutants mutants.jsonl --tests "MODULE ..." --out report.json
  tools/mutate.py show report.json
  tools/mutate.py survivors report.json > mutants.jsonl

`gen` makes one mutant for each of these places in a file:
  cmp    a comparison: `<` and `<=`, `>` and `>=`, `==` and `!=`, `in` and `not in`
  bool   `and` and `or`, `True` and `False`
  not    a `not` that goes away
  arith  `+` and `-`, `*` and `/`, also in `+=` and `-=`
  num    a number that becomes one larger
It makes no mutant in the functions `add_parsers` and `main` (the definition of the command
line), and no mutant for a number that is a bound of a slice (the length of a text). A number
in a call or in an index in a bound gets its mutant.
A file can also have mutants that a person wrote, with the keys `find` and `replace`.

`run` copies the repository to a scratch folder for each job. It puts one mutant into the
copy, starts the tests there, and puts the original file back. The working tree does not
change. The tests get a scratch home folder, and stand-in programs are first in PATH for
each program that can have an effect outside the scratch folder.
"""

import argparse
import ast
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

CMP = {
    ast.Lt: (rb"<(?![=<])", b"<="),
    ast.LtE: (rb"<=", b"<"),
    ast.Gt: (rb"(?<![->])>(?![=>])", b">="),
    ast.GtE: (rb">=", b">"),
    ast.Eq: (rb"==", b"!="),
    ast.NotEq: (rb"!=", b"=="),
    ast.In: (rb"\bin\b", b"not in"),
    ast.NotIn: (rb"\bnot\s+in\b", b"in"),
    ast.Is: (rb"\bis\b", b"is not"),
    ast.IsNot: (rb"\bis\s+not\b", b"is"),
}
ARITH = {
    ast.Add: (rb"\+", b"-"),
    ast.Sub: (rb"-", b"+"),
    ast.Mult: (rb"\*(?!\*)", b"/"),
    ast.Div: (rb"/(?!/)", b"*"),
    ast.FloorDiv: (rb"//", b"*"),
}
AUG = {ast.Add: (rb"\+=", b"-="), ast.Sub: (rb"-=", b"+=")}
BOOL = {ast.And: (rb"\band\b", b"or"), ast.Or: (rb"\bor\b", b"and")}
SKIP_FUNCS = ("add_parsers", "main")
# Programs that the code or a test can start, and that act outside the scratch folder.
STAND_INS = (
    "bench-notify",
    "claude",
    "codex",
    "sudo",
    "ssh",
    "scp",
    "gh",
    "curl",
    "notify-send",
    "systemd-run",
    "systemctl",
    "wtype",
    "swaymsg",
    "xdg-open",
    "chat-cli",
    "show",
)
MODULE = "<module>"
CALL_LOG = "stand-in-calls.log"
STATUSES = ("killed", "timeout", "survived", "invalid")
CAUGHT = ("killed", "timeout")


class Finder(ast.NodeVisitor):
    """Find the places of the mutants in one file."""

    def __init__(self, data: bytes, rel: str, funcs: list | None = None) -> None:
        self.data = data
        self.rel = rel
        self.funcs = funcs
        self.stack: list = []
        self.slices = 0
        self.out: list = []
        self.starts = [0]
        for line in data.split(b"\n"):
            self.starts.append(self.starts[-1] + len(line) + 1)

    def start(self, node: ast.AST) -> int:
        return self.starts[node.lineno - 1] + node.col_offset

    def end(self, node: ast.AST) -> int:
        return self.starts[node.end_lineno - 1] + node.end_col_offset

    def wanted(self) -> bool:
        top = self.stack[0] if self.stack else MODULE
        if top in SKIP_FUNCS:
            return False
        return not self.funcs or top in self.funcs

    def add(self, op: str, a: int, b: int, new: bytes, node: ast.AST) -> None:
        if not self.wanted():
            return
        line = self.data.split(b"\n")[node.lineno - 1].decode(errors="replace").strip()
        stem = Path(self.rel).stem
        self.out.append(
            {
                "id": f"{stem}-{len(self.out) + 1}",
                "file": self.rel,
                "line": node.lineno,
                "func": self.stack[0] if self.stack else MODULE,
                "op": op,
                "start": a,
                "end": b,
                "new": new.decode(),
                "old": self.data[a:b].decode(errors="replace"),
                "text": line[:160],
            }
        )

    def gap(self, left: ast.AST, right: ast.AST, rule: tuple, op: str) -> None:
        """Add a mutant for the operator between two operands."""
        a, b = self.end(left), self.start(right)
        found = re.search(rule[0], self.data[a:b])
        if found:
            self.add(op, a + found.start(), a + found.end(), rule[1], left)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.stack.append(node.name)
        self.generic_visit(node)
        self.stack.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Slice(self, node: ast.Slice) -> None:
        self.slices += 1
        self.generic_visit(node)
        self.slices -= 1

    def not_a_bound(self, node: ast.AST) -> None:
        """Visit a call or an index. A number in it is not a bound of an outer slice."""
        saved, self.slices = self.slices, 0
        self.generic_visit(node)
        self.slices = saved

    visit_Call = not_a_bound
    visit_Subscript = not_a_bound

    def visit_Compare(self, node: ast.Compare) -> None:
        operands = [node.left, *node.comparators]
        for i, op in enumerate(node.ops):
            if type(op) in CMP:
                self.gap(operands[i], operands[i + 1], CMP[type(op)], "cmp")
        self.generic_visit(node)

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        for left, right in zip(node.values, node.values[1:], strict=False):
            self.gap(left, right, BOOL[type(node.op)], "bool")
        self.generic_visit(node)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if type(node.op) in ARITH:
            self.gap(node.left, node.right, ARITH[type(node.op)], "arith")
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if type(node.op) in AUG:
            self.gap(node.target, node.value, AUG[type(node.op)], "arith")
        self.generic_visit(node)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> None:
        a = self.start(node)
        if isinstance(node.op, ast.Not) and self.data[a : a + 3] == b"not":
            self.add("not", a, a + 3, b"", node)
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        value = node.value
        a, b = self.start(node), self.end(node)
        if value is True or value is False:
            self.add("bool", a, b, str(not value).encode(), node)
        elif isinstance(value, int | float) and not self.slices:
            self.add("num", a, b, repr(value + 1).encode(), node)


def mutants_of(data: bytes, rel: str, funcs: list | None = None) -> list:
    """Give the mutants of one source file."""
    finder = Finder(data, rel, funcs)
    finder.visit(ast.parse(data))
    return finder.out


def apply(data: bytes, mutant: dict) -> bytes | None:
    """Give the file content with the mutant, or None if the mutant does not fit the file."""
    if "find" in mutant:
        find = mutant["find"].encode()
        if data.count(find) != 1:
            return None
        return data.replace(find, mutant["replace"].encode(), 1)
    a, b = mutant["start"], mutant["end"]
    if data[a:b].decode(errors="replace") != mutant.get("old", data[a:b].decode()):
        return None
    return data[:a] + mutant["new"].encode() + data[b:]


def inside(root: Path, file: Path) -> bool:
    return root.resolve() in file.resolve().parents


def cmd_gen(a: argparse.Namespace) -> int:
    root = Path(a.root).resolve()
    for spec in a.files:
        name, _, names = spec.partition(":")
        funcs = [n for n in names.split(",") if n] or None
        if not inside(root, root / name):
            print(f"{name} is not in {root}", file=sys.stderr)
            return 2
        # `run` puts this path into its copy. With a full path, it would change this file.
        rel = (root / name).resolve().relative_to(root).as_posix()
        for m in mutants_of((root / rel).read_bytes(), rel, funcs):
            print(json.dumps(m))
    return 0


def stand_ins(scratch: Path) -> Path:
    """Make the stand-in programs. Each one writes its name and arguments to a log."""
    fake = scratch / "bin"
    fake.mkdir(parents=True, exist_ok=True)
    for name in STAND_INS:
        script = fake / name
        script.write_text(
            f'#!/bin/sh\necho "{name} $*" >> "{scratch / CALL_LOG}"\nexit 0\n'
        )
        script.chmod(0o755)
    return fake


def safe_env(base: Path, fake: Path) -> dict:
    """Give the environment of the tests of one job: empty scratch folders for all data."""
    shutil.rmtree(base, ignore_errors=True)
    home, tmp = base / "home", base / "tmp"
    for folder in (home, tmp):
        folder.mkdir(parents=True)
    return {
        "PATH": f"{fake}:/usr/local/bin:/usr/bin:/bin",
        "HOME": str(home),
        "USER": os.environ.get("USER", "user"),
        "LANG": "C.UTF-8",
        "TMPDIR": str(tmp),
        "SETUP_BENCH_REAL_HOME": str(home),
        "SETUP_BENCH_DATA": str(base / "data"),
        "SETUP_BENCH_CACHE": str(base / "cache"),
        "SETUP_BENCH_E2E_TMP": str(tmp),
        "SETUP_BENCH_RESAMPLES": "400",
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def ordered(tests: list, file: str) -> list:
    """Put the tests first that have the name of the source file in their name."""
    stem = Path(file).stem
    first = [t for t in tests if stem in t]
    return first + [t for t in tests if t not in first]


def run_tests(copy: Path, tests: list, env: dict, timeout: float) -> tuple[str, str]:
    """Start the tests in a copy of the repository. Give (status, the end of the output)."""
    for cache in copy.rglob("__pycache__"):
        shutil.rmtree(cache, ignore_errors=True)
    cmd = ["nice", "-n", "19"]
    if shutil.which("prlimit"):
        # A mutant can make a loop with no end, or a list that grows with no end.
        cmd += ["prlimit", f"--as={4 << 30}", f"--cpu={int(timeout) + 1}"]
    cmd += [sys.executable, "-m", "unittest", "-f", *tests]
    proc = subprocess.Popen(
        cmd,
        cwd=copy,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        out, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.communicate()
        return "timeout", ""
    text = out.decode(errors="replace")
    if proc.returncode < 0:
        return "timeout", text[-3000:]
    return ("survived" if proc.returncode == 0 else "killed"), text[-3000:]


def killer(output: str) -> str:
    """Give the name of the first test that failed, from the output of unittest."""
    found = re.search(r"^(?:FAIL|ERROR): \S+ \(([^)]+)\)", output, re.MULTILINE)
    return found.group(1) if found else ""


def copy_repo(root: Path, dst: Path) -> Path:
    shutil.copytree(
        root,
        dst,
        symlinks=True,
        ignore=shutil.ignore_patterns(".git", "__pycache__", ".ruff_cache", "*.pyc"),
    )
    return dst


def test_one(
    m: dict, root: Path, copy: Path, tests: list, env: dict, timeout: float
) -> dict:
    """Put one mutant into a copy of the repository, start the tests, and give the result."""
    target = copy / m["file"]
    if not inside(copy, target) or not target.is_file():
        reason = "the file is not in the repository"
        return {**m, "status": "invalid", "by": "", "reason": reason}
    original = (root / m["file"]).read_bytes()
    changed = apply(original, m)
    if changed is None:
        return {
            **m,
            "status": "invalid",
            "by": "",
            "reason": "the mutant does not fit the file",
        }
    if m["file"].endswith(".py"):
        try:
            compile(changed, m["file"], "exec")
        except (SyntaxError, ValueError) as e:
            reason = f"does not compile: {e}"
            return {**m, "status": "invalid", "by": "", "reason": reason}
    target.write_bytes(changed)
    try:
        status, out = run_tests(copy, ordered(tests, m["file"]), env, timeout)
    finally:
        target.write_bytes(original)
    return {**m, "status": status, "by": killer(out), "reason": ""}


def cmd_run(a: argparse.Namespace) -> int:
    root = Path(a.root).resolve()
    mutants = [
        json.loads(line)
        for line in Path(a.mutants).read_text().splitlines()
        if line.strip()
    ]
    tests = a.tests.split()
    base = a.scratch or ("/var/tmp" if os.access("/var/tmp", os.W_OK) else None)
    scratch = Path(tempfile.mkdtemp(prefix="sb-mut-", dir=base))
    try:
        fake = stand_ins(scratch)
        copies = [copy_repo(root, scratch / f"w{i}") for i in range(a.jobs)]
        started = time.time()
        status, out = run_tests(
            copies[0], tests, safe_env(scratch / "e0", fake), a.timeout or 1800
        )
        base_s = time.time() - started
        if status != "survived":
            print(
                f"The tests do not pass with no mutant ({status}):\n{out}",
                file=sys.stderr,
            )
            return 2
        timeout = a.timeout or max(30.0, base_s * 4 + 10)
        print(
            f"{len(mutants)} mutants, {a.jobs} jobs, the tests take {base_s:.1f} s, "
            f"time limit {timeout:.0f} s",
            file=sys.stderr,
        )
        todo: queue.Queue = queue.Queue()
        for m in mutants:
            todo.put(m)
        results: list = []
        lock = threading.Lock()

        def work(i: int) -> None:
            while True:
                try:
                    m = todo.get_nowait()
                except queue.Empty:
                    return
                # Each mutant starts with empty data folders, so no mutant changes the next one.
                env = safe_env(scratch / f"e{i}", fake)
                result = test_one(m, root, copies[i], tests, env, timeout)
                with lock:
                    results.append(result)
                    done = len(results)
                    if done % 25 == 0 or done == len(mutants):
                        print(
                            f"{done} of {len(mutants)} mutants",
                            file=sys.stderr,
                            flush=True,
                        )

        threads = [threading.Thread(target=work, args=(i,)) for i in range(a.jobs)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        log = scratch / CALL_LOG
        calls = log.read_text().splitlines() if log.exists() else []
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    order = {m["id"]: i for i, m in enumerate(mutants)}
    results.sort(key=lambda r: order[r["id"]])
    report = {
        "tool": "tools/mutate.py",
        "tests": tests,
        "jobs": a.jobs,
        "seconds": round(time.time() - started),
        "summary": summary(results),
        # A call here is a program that a mutant started and that the stand-in stopped.
        "stand_in_calls": {c: calls.count(c) for c in sorted(set(calls))},
        "results": results,
    }
    Path(a.out).write_text(json.dumps(report, indent=1) + "\n")
    print(render(report))
    return 0


def summary(results: list) -> dict:
    count = {s: sum(1 for r in results if r["status"] == s) for s in STATUSES}
    valid = len(results) - count["invalid"]
    caught = count["killed"] + count["timeout"]
    return {
        "total": len(results),
        "valid": valid,
        **count,
        "score": round(100 * caught / valid, 1) if valid else None,
    }


def groups(results: list, key: str) -> list:
    """Give one line of text for each value of a key: the mutants that the tests caught."""
    rows: dict = {}
    for r in results:
        if r["status"] == "invalid":
            continue
        row = rows.setdefault(str(r.get(key, "text")), [0, 0])
        row[0] += r["status"] in CAUGHT
        row[1] += 1
    return [
        f"  {name}: {caught} of {valid} ({100 * caught / valid:.0f}%)"
        for name, (caught, valid) in sorted(rows.items())
    ]


def render(report: dict) -> str:
    s = report["summary"]
    head = (
        f"Mutants: {s['total']} ({s['valid']} valid). Killed {s['killed']}, time limit {s['timeout']}, "
        f"survived {s['survived']}, not valid {s['invalid']}. Score: {s['score']}%."
    )
    lines = [head, "For each file:", *groups(report["results"], "file")]
    lines += ["For each type of mutant:", *groups(report["results"], "op")]
    calls = report.get("stand_in_calls") or {}
    if calls:
        lines.append(f"Calls that a stand-in program stopped: {sum(calls.values())}")
    for r in report["results"]:
        if r["status"] == "survived":
            change = (
                f"{r['find']!r} to {r['replace']!r}"
                if "find" in r
                else f"{r['op']} {r['old']!r} to {r['new']!r}"
            )
            where = f"{r['file']}:{r.get('line', '')} {r.get('func', '')}"
            lines.append(
                f"SURVIVED {r['id']} {where}: {change} | {r.get('text', r.get('why', ''))}"
            )
    return "\n".join(lines)


def cmd_show(a: argparse.Namespace) -> int:
    print(render(json.loads(Path(a.report).read_text())))
    return 0


def cmd_survivors(a: argparse.Namespace) -> int:
    """Print the survivors of a report as a mutant file, for a run with different tests."""
    drop = ("status", "by", "reason")
    wanted = a.status.split(",")
    for r in json.loads(Path(a.report).read_text())["results"]:
        if r["status"] in wanted:
            print(json.dumps({k: v for k, v in r.items() if k not in drop}))
    return 0


def main(argv: list | None = None) -> int:
    p = argparse.ArgumentParser(description="Mutation run for this repository.")
    p.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("gen", help="print the mutants of source files")
    s.add_argument("files", nargs="+", help="FILE or FILE:FUNCTION,FUNCTION")
    s.set_defaults(fn=cmd_gen)
    s = sub.add_parser("run", help="start the tests for each mutant")
    s.add_argument("--mutants", required=True)
    s.add_argument("--tests", required=True, help="test modules, with spaces")
    s.add_argument("--out", required=True)
    s.add_argument("--jobs", type=int, default=2)
    s.add_argument("--timeout", type=float, default=0, help="seconds for one mutant")
    s.add_argument("--scratch", default="", help="folder for the scratch copies")
    s.set_defaults(fn=cmd_run)
    s = sub.add_parser("show", help="print the result of a run")
    s.add_argument("report")
    s.set_defaults(fn=cmd_show)
    s = sub.add_parser("survivors", help="print the survivors as a mutant file")
    s.add_argument("report")
    s.add_argument("--status", default="survived", help="for example survived,timeout")
    s.set_defaults(fn=cmd_survivors)
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
