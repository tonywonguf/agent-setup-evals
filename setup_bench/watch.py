"""Find changes of the live setup and start the regression gate for them.

`setup-bench watch` is for a timer. Each call makes a fingerprint of the setup. When the
fingerprint is different from the fingerprint of the last gate run, and it did not change
between two calls, the gate starts. The gate only reports. It does not change the setup.

The fingerprint has one part for each component: settings, CLAUDE.md, hooks, skills, the
files of the skills, plugins, MCP servers, agents, the skill vault, the skill router, the
memory index, the files that a hook command or an import of CLAUDE.md names, and the Claude
Code version. The report of a gate run names the parts that changed.

The part `skill_files` has the content of all files of the skills, for example scripts and
references. For many other files, the fingerprint has the time stamps, because it must be
fast. An experiment must not stop when only a time stamp changed. Thus the runner compares a
different value, `setup_hash`, which has the content of the files.
"""

import argparse
import contextlib
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

from . import mirror, paths

MIN_INTERVAL_S = int(os.environ.get("SETUP_BENCH_WATCH_MIN_INTERVAL", "2700"))
# One gate run uses 0.1% to 0.4% of the weekly plan limit of a subscription.
DAILY_CAP = int(os.environ.get("SETUP_BENCH_WATCH_DAILY_CAP", "4"))


# Folders in a skill folder that are not a part of the skill: caches, installed packages and
# the working folders of git and of the skill sync.
NOT_SKILL = {
    ".git",
    ".cache",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".staging",
    ".venv",
    "__pycache__",
    "node_modules",
    "venv",
    # Claude Code writes these two into the folder of a plugin.
    ".in_use",
    ".orphaned_at",
}

# State that a hook writes into its own folder. It is not a part of the setup.
STATE = re.compile(
    "|".join(
        filter(
            None,
            (
                r"/hooks/(?:.*/)?(?:\.[^/]+|[^/]*state[^/]*\.json)$",
                os.environ.get("SETUP_BENCH_STATE_FILES"),
            ),
        )
    )
)
# The time and the size of a file, from _stat_lines or from the script setup-snapshot.sh.
STAMP = re.compile(r"\d+(\.\d+)?-\d+")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _stat_lines(files: list) -> list:
    out = []
    for f in sorted(files):
        try:
            st = f.stat()
        except OSError:
            continue
        out.append(f"{f} {st.st_mtime_ns}-{st.st_size}")
    return out


def _hash_lines(files: list) -> list:
    """Give one line with the content hash for each file. A new time stamp changes nothing."""
    out = []
    for f in sorted(files):
        try:
            out.append(f"{f} {_sha(f.read_text(errors='replace'))}")
        except OSError:
            continue
    return out


def _plugin_folders() -> list:
    """Give the folder of each installed plugin."""
    try:
        text = (paths.LIVE / "plugins" / "installed_plugins.json").read_text()
        plugins = dict(json.loads(text)["plugins"])
    except (OSError, ValueError, KeyError, TypeError):
        return []
    entries = [e for v in plugins.values() for e in (v if isinstance(v, list) else [v])]
    found = {e.get("installPath") for e in entries if isinstance(e, dict)}
    return [Path(p) for p in sorted(filter(None, found))]


def _settings() -> dict:
    try:
        return json.loads((paths.LIVE / "settings.json").read_text())
    except (OSError, ValueError):
        return {}


def _named() -> set:
    """Give each folder and file of the config folder that is in the copy only because a hook
    command or an import names it."""
    settings = _settings()
    md = paths.LIVE / "CLAUDE.md"
    text = md.read_text(errors="replace") if md.is_file() else ""
    known = (*mirror.LINK_DIRS, "skills", "plugins", "settings.json")
    return {
        paths.LIVE / rel.parts[0]
        for rel in mirror.named_paths(settings, text)
        if not mirror.is_private(rel)
        and not STATE.search(str(paths.LIVE / rel))
        and rel.parts[0] not in known
        and not (len(rel.parts) == 1 and rel.suffix == ".md")
    }


def _skill_folders() -> list:
    """Give the folder of each skill that a session can read.

    The folder `synced` has one folder with skills for each account. The usual files near the
    folders of the skills are the state of other programs, thus they do not count.
    """
    live = paths.LIVE / "skills"
    roots = [
        paths.HOME / ".agents" / "skills",
        live,
        *sorted((live / "synced").glob("*/")),
    ]
    return [
        folder
        for root in roots
        if root.is_dir()
        for folder in sorted(root.iterdir())
        if folder.name != "synced" and folder.name not in NOT_SKILL and folder.is_dir()
    ]


def _file_state(st: os.stat_result) -> str:
    return f"{st.st_dev}-{st.st_ino}-{st.st_size}-{st.st_mtime_ns}-{st.st_ctime_ns}"


def hash_store() -> Path:
    return paths.DATA / "watch" / "skill-hashes.json"


def _content_lines(groups: dict) -> dict:
    """Give one line with the content hash for each file, for each part of the fingerprint.

    `groups` has the folders of each part. The watcher calls this function each 5 minutes.
    Thus the hash of a file stays in a store, and the function reads the file again only if
    its size, its time or its place changed.
    """
    try:
        store = json.loads(hash_store().read_text())
    except (OSError, ValueError):
        store = {}
    old = store if isinstance(store, dict) else {}
    new: dict = {}
    lines: dict = {part: [] for part in groups}
    seen = set()
    written = mirror.written_paths(_settings())
    # A change in the same moment can keep the time. The hash of a new file is not stored.
    limit = (time.time() - 2) * 1e9
    todo = [(p, str(f)) for p, folders in groups.items() for f in folders if f.is_dir()]
    for part, folder in todo:  # The loop adds the inner folders to its list.
        try:
            st = os.stat(folder)
            if (part, st.st_dev, st.st_ino) in seen:
                # A link to a folder that has its lines already.
                lines[part].append(f"{folder} {os.path.realpath(folder)}")
                continue
            seen.add((part, st.st_dev, st.st_ino))
            with os.scandir(folder) as entries:
                inner = sorted(entries, key=lambda e: e.name)
        except OSError:
            lines[part].append(f"{folder} no-access")
            continue
        for entry in inner:
            if entry.name in NOT_SKILL or entry.name.endswith((".pyc", ".log")):
                continue
            if STATE.search(entry.path) or entry.path in written:
                continue
            if entry.is_dir():
                todo.append((part, entry.path))
            if not entry.is_file():
                continue
            try:
                st = entry.stat()
                state = _file_state(st)
                known = old.get(entry.path)
                if known and known[0] == state:
                    sha = known[1]
                else:
                    sha = _file_sha(entry.path)
                if st.st_ctime_ns < limit:
                    new[entry.path] = [state, sha]
            except OSError:
                sha = "no-access"
            lines[part].append(f"{entry.path} {sha}")
    if new != old:
        f = hash_store()
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(new))
        tmp.rename(f)
    return {part: sorted(found) for part, found in lines.items() if found}


def router_database() -> str:
    """Give the path of the index of the skill router, or "" if there is none."""
    router = paths.HOME / ".config" / "skill-router" / "env"
    if not router.is_file():
        return ""
    text = router.read_text(errors="replace")
    m = re.search(r'^ROUTER_DB="?([^"\n]+)"?', text, re.MULTILINE)
    return m.group(1) if m else ""


def _part_of(line: str) -> str | None:
    """Give the component of one line of setup-snapshot.sh, or None for a line to ignore."""
    key = line.split(" ", 1)[0]
    kind, _, rest = key.partition(":")
    if kind == "skill":
        return "skills"
    if kind == "plugin":
        return "plugins"
    if kind == "mcp":
        return "mcp"
    if kind == "file":
        # The benchmark makes its own hash of these two files (see below).
        if rest.endswith(("/settings.json", "/CLAUDE.md")):
            return None
        for name in ("hooks", "agents", "commands", "output-styles"):
            if f"/.claude/{name}/" in rest:
                return name
        return "files"
    return None


def fingerprint() -> dict:
    """Give {"hash": H, "parts": {component: hash}, "lines": {component: [lines]}}."""
    lines: dict = {}
    groups: dict = {}
    script = paths.LIVE / "hooks" / "setup-snapshot.sh"
    if script.is_file():
        done = subprocess.run(
            [
                "bash",
                "-c",
                'source "$1"; setup_snapshot "$2"',
                "bash",
                str(script),
                str(paths.HOME),
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        for line in done.stdout.splitlines():
            part = _part_of(line)
            if part:
                lines.setdefault(part, []).append(line)
    else:
        groups = {part: [paths.LIVE / part] for part in mirror.LINK_DIRS}
        plugins = paths.LIVE / "plugins" / "installed_plugins.json"
        if plugins.is_file():
            lines["plugins"] = _hash_lines([plugins])
    named = _named()
    groups["rules"] = [paths.LIVE / "rules"]
    groups["named_files"] = sorted(named)
    groups["plugin_files"] = _plugin_folders()
    groups["skill_files"] = _skill_folders()
    lines |= _content_lines(groups)
    if files := [f for f in named if f.is_file()]:
        lines["named_files"] = lines.get("named_files", []) + _hash_lines(files)
    if texts := [f for f in paths.LIVE.glob("*.md") if f.name != "CLAUDE.md"]:
        lines["instructions"] = _hash_lines(texts)
    settings = paths.LIVE / "settings.json"
    if settings.is_file():
        lines["settings"] = [_sha(settings.read_text(errors="replace"))]
    md = paths.LIVE / "CLAUDE.md"
    if md.is_file():
        # The memory plugin writes a new block into this file in each session. The block is
        # not a change of the setup, so the fingerprint does not include it.
        lines["claude_md"] = [
            _sha(mirror.MEM_BLOCK.sub("", md.read_text(errors="replace")))
        ]
    profile = paths.HOME / "notes" / "INDEX.md"
    if profile.is_file():
        lines["profile_index"] = [_sha(profile.read_text(errors="replace"))]
    index = paths.LIVE_MEMORY / "MEMORY.md"
    if index.is_file():
        lines["memory_index"] = [_sha(index.read_text(errors="replace"))]
    # A memory file and a playbook are lessons. A session reads them when it needs them.
    for part, folder in (
        ("memory_files", paths.LIVE_MEMORY),
        ("playbooks", paths.HOME / ".local" / "share" / "playbooks"),
    ):
        if folder.is_dir():
            lines[part] = _hash_lines(
                [f for f in folder.glob("*.md") if f.name != "MEMORY.md"]
            )
    vault = paths.HOME / ".agents" / "skills"
    if vault.is_dir():
        lines["vault"] = _stat_lines(list(vault.glob("*/SKILL.md")))

    router = paths.HOME / ".config" / "skill-router" / "env"
    if router.is_file():
        text = router.read_text(errors="replace")
        database = router_database()
        lines["router"] = [_sha(text)]
        if database:
            lines["router"] += _stat_lines([Path(database)])
    try:
        # The time and the size of the program file show an upgrade that keeps the same path.
        program = Path(paths.CLAUDE_BIN).resolve()
        lines["claude_code"] = [str(program), *_stat_lines([program])]
    except OSError:
        pass
    parts = {k: _sha("\n".join(v)) for k, v in sorted(lines.items())}
    return {
        "hash": _sha(json.dumps(parts, sort_keys=True)),
        "parts": parts,
        "lines": lines,
    }


def _file_sha(path: str | Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()[:16]


def _content_line(line: str) -> str:
    """Put the hash of the file in the place of its time and its size.

    A line of a file is "PATH TIME-SIZE", "skill:PATH TIME-SIZE" or "file:PATH TIME-SIZE".
    """
    key, _, value = line.rpartition(" ")
    if not STAMP.fullmatch(value):
        return line
    path = re.sub(r"^(skill|file):", "", key)
    try:
        return f"{key} {_file_sha(path)}"
    except OSError:
        return line


def _without_time(value: object) -> object:
    """Remove the time "at" from a value that is the text of a JSON object."""
    if isinstance(value, str) and value.startswith('{"at":'):
        with contextlib.suppress(ValueError):
            return json.dumps({k: v for k, v in json.loads(value).items() if k != "at"})
    return value


def _table_sha(db: sqlite3.Connection, table: str) -> str:
    """Give the hash of the rows of a table. The sequence of the rows does not count."""
    rows = db.execute(f'SELECT * FROM "{table}"')
    names = [column[0] for column in rows.description]
    lines = sorted(
        repr([(n, _without_time(v)) for n, v in zip(names, row) if n != "indexed_at"])
        for row in rows
    )
    return _sha("\n".join(lines))


def _router_sha(path: str) -> str:
    """Give the hash of the index of the skill router, without its usage counters.

    The router writes a row into the table `usage` for each hint. A new index with the same
    skills has new times. A text search has more tables, which have only its internal data.
    """
    uri = f"file:{urllib.parse.quote(path)}?mode=ro"
    try:
        with contextlib.closing(sqlite3.connect(uri, uri=True, timeout=10)) as db:
            tables = dict(
                db.execute("SELECT name, sql FROM sqlite_master WHERE type = 'table'")
            )
            search = [n for n, sql in tables.items() if "VIRTUAL TABLE" in sql.upper()]
            skip = ("sqlite_", *(f"{name}_" for name in search))
            found = [
                (name, _table_sha(db, name))
                for name in sorted(tables)
                if name != "usage" and not name.startswith(skip)
            ]
            return _sha(repr(found))
    except sqlite3.DatabaseError:
        # The file is not a database, or it is absent.
        with contextlib.suppress(OSError):
            return _file_sha(path)
        return "no file"


def setup_hash(fp: dict) -> str:
    """Give the hash of the content of a setup. `fp` is its fingerprint.

    Two starts of an experiment have the same setup if this value is the same. A new time
    stamp, a new usage counter of the skill router and a new budget of the skill list are
    not a change.
    """
    parts = {k: [_content_line(line) for line in v] for k, v in fp["lines"].items()}
    settings = paths.LIVE / "settings.json"
    if "settings" in parts:
        try:
            stable = mirror.stable_settings(json.loads(settings.read_text()))
            parts["settings"] = [_sha(json.dumps(stable, sort_keys=True))]
        except (OSError, ValueError):
            pass  # The hash of the bytes stays. Thus each change counts.
    database = router_database()
    if "router" in parts and database:
        parts["router"] = [parts["router"][0], _router_sha(database)]
    return _sha(json.dumps(parts, sort_keys=True))


# The sandbox has a copy of these parts, so a later change does not reach a session.
COPIED = {
    "settings",
    "claude_md",
    "instructions",
    "mcp",
    "memory_index",
    "memory_files",
    # The sandbox has no playbooks.
    "playbooks",
}


def linked_parts(fp: dict) -> dict:
    """Give the hash of each part of the live setup that a session reads through a link."""
    return {
        k: setup_hash({**fp, "lines": {k: v}})
        for k, v in fp["lines"].items()
        if k not in COPIED
    }


def _owner(part: str, line: str) -> str:
    """Give the name of the folder to which a line of the fingerprint belongs."""
    if part == "skill_files":
        name = line.split("/skills/", 1)[-1]
        # A synced skill is in the folder of its account.
        return name.split("/")[2 if name.startswith("synced/") else 0].split(" ")[0]
    return Path(line.split(" ", 1)[0].split(":", 1)[-1]).parent.name or line[:40]


def changed_parts(old: dict, new: dict) -> list:
    """Give the names of the components that are different, with a count of changed lines."""
    out = []
    for part in sorted(set(old.get("parts", {})) | set(new.get("parts", {}))):
        if old.get("parts", {}).get(part) == new.get("parts", {}).get(part):
            continue
        a = set(old.get("lines", {}).get(part, []))
        b = set(new.get("lines", {}).get(part, []))
        names = sorted({_owner(part, line) for line in a ^ b})
        detail = (
            f"{part} ({len(a ^ b)} lines"
            + (
                ": " + ", ".join(names[:6])
                if part in ("skills", "skill_files", "vault", "hooks") and names
                else ""
            )
            + ")"
        )
        out.append(detail)
    return out


def state_file() -> Path:
    return paths.DATA / "watch" / "state.json"


def load_state() -> dict:
    f = state_file()
    if f.is_file():
        try:
            return json.loads(f.read_text())
        except ValueError:
            pass
    return {}


def save_state(state: dict) -> None:
    paths.save_json(state_file(), state)


def mark_gated(fp: dict) -> None:
    """Record that a gate run measured the setup with this fingerprint."""
    state = load_state()
    state["gated"] = fp
    state["gated_time"] = time.time()
    if (state.get("pending") or {}).get("hash") == fp["hash"]:
        state.pop("pending", None)
    save_state(state)


def cmd_mode(a: argparse.Namespace) -> int:
    """Show or change the mode of the watcher (shadow or live)."""
    from . import gate

    events = gate.shadow_events()
    if a.shadow_restart:
        f = gate.shadow_log()
        if f.is_file():
            f.rename(f.with_name("shadow-" + time.strftime("%Y%m%d-%H%M%S") + ".jsonl"))
        print("watch: the count of shadow events starts again at 0")
        return 0
    if a.mode == "live":
        if len(events) < gate.SHADOW_EVENTS:
            print(
                f"error: the shadow phase has {len(events)} of {gate.SHADOW_EVENTS} gate events. Live mode is not permitted before the last event.",
                file=sys.stderr,
            )
            return 2
        cfg = gate.load_config()
        cfg["mode"] = "live"
        cfg["live_since"] = time.strftime("%Y-%m-%d %H:%M:%S")
        gate.save_config(cfg)
    elif a.mode == "shadow":
        cfg = gate.load_config()
        cfg["mode"] = "shadow"
        gate.save_config(cfg)
    print(f"mode: {gate.mode()}")
    print(f"shadow events: {len(events)} of {gate.SHADOW_EVENTS}")
    for e in events:
        print(f"- {e.get('time')} {e.get('result')}: {e.get('line', '')[:200]}")
    return 0


def _after_baseline(fp: dict) -> bool:
    """Give True if the setup is not the one that the baseline measured."""
    from . import gate

    try:
        measured = json.loads(gate.baseline_file().read_text()).get("fingerprint")
    except (OSError, ValueError):
        return False
    return bool(measured) and measured != setup_hash(fp)


def cmd_watch(a: argparse.Namespace) -> int:
    from . import gate

    if a.mode or a.status or a.shadow_restart:
        return cmd_mode(a)
    state = load_state()
    fp = fingerprint()
    now = time.time()
    last = state.get("gated") or {}
    if not last and not _after_baseline(fp):
        # First call: the setup of this moment is the reference.
        state["gated"] = fp
        state["gated_time"] = now
        save_state(state)
        print("watch: first call, saved the fingerprint")
        return 0
    if fp["hash"] == last.get("hash"):
        if state.get("pending"):
            state.pop("pending", None)
            save_state(state)
        print("watch: no change")
        return 0
    changes = (
        changed_parts(last, fp)
        if last
        else ["the setup is different from the baseline"]
    )
    pending = state.get("pending") or {}
    if pending.get("hash") != fp["hash"]:
        state["pending"] = {"hash": fp["hash"], "since": now}
        save_state(state)
        print(f"watch: change found: {'; '.join(changes)}. Wait for one more call.")
        return 0
    day = time.strftime("%Y-%m-%d")
    runs = [t for t in state.get("runs", []) if t.startswith(day)]
    if now - state.get("last_run", 0) < MIN_INTERVAL_S and not a.force:
        print("watch: change found, but the last gate run is too new. Wait.")
        return 0
    if len(runs) >= DAILY_CAP and not a.force:
        print(
            f"watch: change found, but {DAILY_CAP} gate runs are the limit for one day. Wait."
        )
        return 0
    print("watch: start the gate for: " + "; ".join(changes))
    state["last_run"] = now
    state["runs"] = [*runs, time.strftime("%Y-%m-%d %H:%M:%S")]
    save_state(state)
    # The gate records the fingerprint when it has a result (see gate.run_gate).
    return gate.run_gate(note=True, changes=changes, fingerprint=fp, lock_wait=0)


def add_parsers(sub: argparse._SubParsersAction) -> None:
    s = sub.add_parser(
        "watch", help="start the gate if the live setup changed (for a timer)"
    )
    s.add_argument(
        "--force",
        action="store_true",
        help="ignore the minimum interval and the daily limit",
    )
    s.add_argument(
        "--mode",
        choices=["shadow", "live"],
        default="",
        help="change the mode: shadow writes only a log, live also writes tracker notes",
    )
    s.add_argument(
        "--status", action="store_true", help="show the mode and the shadow events"
    )
    s.add_argument(
        "--shadow-restart",
        action="store_true",
        help="start the count of shadow events again (after a wrong gate result)",
    )
    s.set_defaults(fn=cmd_watch)
