"""Make a config folder (a "template") for one arm from the live Claude Code setup.

An arm is a JSON object: {"name": ..., "base": "live" or "vanilla", "ops": [...]}.
The base "live" copies the live setup. The base "vanilla" is Claude Code with no additions, and
its only op is "env".
Each op changes one part of the copy. The live setup is only read.

Ops:
  {"op": "claude_md_insert", "text": T, "before": MARKER}   put T before MARKER (or at the end)
  {"op": "claude_md_sub", "pattern": P, "repl": R, "count": N, "must_match": true}
  {"op": "claude_md_drop_block", "start": S, "end": E}      remove the text from S to E
  {"op": "claude_md_section", "heading": H, "file": F}      replace the section with heading H
  {"op": "claude_md_file", "from": F, "expect_sha": S}      replace the complete CLAUDE.md
  {"op": "settings_merge", "value": {...}}                  deep merge into settings.json
  {"op": "settings_drop_hooks", "command_regex": P}         remove the hooks that match P
  {"op": "settings_sub_hook", "command_regex": P, "command": C}
  {"op": "plugin_disable", "names": [...]}
  {"op": "skills_hide", "names": [...]}                     ["*"] hides all, but not those of plugins
  {"op": "unlink", "names": ["agents"]}                     do not copy these config folders
  {"op": "memory_off"}                                      do not copy the memory folder
  {"op": "memory_file", "rel": "MEMORY.md", "from": "arms/files/x.md"}   replace a memory file
  {"op": "memory_index_map", "from": "arms/files/x.json"}  replace or remove lines of MEMORY.md
  {"op": "file", "rel": "arm-files/x.sh", "from": "arms/files/x.sh", "mode": "755"}
  {"op": "env", "value": {"NAME": "value"}}                 more environment for the session

A group arm has no ops of its own: {"about": ..., "members": ["arm-a", "arm-b"]}. It gets the
ops of its members. Stages 3 and 4 of an A/B rule can test such a group.
In a hook command and in a file, the text {CONFIG} becomes the config folder path that the
session sees.

A "from" path is relative to the repository. An absolute path is also correct. Use one for
an arm file that has private text of the owner and must not be in the repository.
The ops "claude_md_file" and "memory_file" replace a complete file. "expect_sha" is the hash
of the live file that the arm replaces (`text_sha`). The manifest of the arm `live` has the
hash of CLAUDE.md and of the memory index. If the live file changed, the op stops, because
the arm does not have the change. "claude_md_file" must have the hash. For "memory_file"
the hash is optional.
An op writes only into the config folder of the arm. A path that goes through a link to the
live setup, or out of the folder, is an error.
"""

import contextlib
import copy
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

from . import paths

LINK_DIRS = ("agents", "hooks", "commands", "output-styles", "rules")
PLUGIN_LINKS = ("cache", "marketplaces", "data", "store", "synced")
# State of Claude Code in the config folder. Names that start with a point are also private.
PRIVATE = {
    "backups",
    "cache",
    "daemon",
    "debug",
    "downloads",
    "file-history",
    "history.jsonl",
    "ide",
    "jobs",
    "logs",
    "plans",
    "projects",
    "session-env",
    "sessions",
    "settings.local.json",
    "shell-snapshots",
    "statsig",
    "tasks",
    "telemetry",
    "todos",
    "uploads",
    "worktrees",
}
OPS = {
    "claude_md_insert",
    "claude_md_sub",
    "claude_md_drop_block",
    "claude_md_section",
    "claude_md_file",
    "settings_merge",
    "settings_drop_hooks",
    "settings_sub_hook",
    "plugin_disable",
    "skills_hide",
    "unlink",
    "memory_off",
    "memory_file",
    "memory_index_map",
    "file",
    "env",
}


BUDGET_KEY = "SLASH_COMMAND_TOOL_CHAR_BUDGET"


class ArmError(ValueError):
    """The arm file is not correct, or an op found no target."""


def load_arm(name: str) -> dict:
    """Read an arm by name (arms/NAME.json in the repository) or by file path."""
    if name in ("live", "vanilla"):
        return {"name": name, "base": name, "ops": []}
    p = Path(name)
    if not p.is_file():
        p = paths.ARMS / f"{name}.json"
    if not p.is_file():
        raise ArmError(f"no arm file for '{name}'. Put it in {paths.ARMS}.")
    try:
        arm = json.loads(p.read_text())
    except ValueError as e:
        raise ArmError(f"{p}: {e}") from e
    arm.setdefault("name", p.stem)
    arm.setdefault("base", "live")
    arm.setdefault("ops", [])
    if arm.get("members"):
        # A group arm has the changes of all its members, in the sequence of the list.
        if arm["ops"]:
            raise ArmError(
                f"arm '{arm['name']}': a group arm gets its ops from its members. Remove 'ops'."
            )
        for member in arm["members"]:
            if member in ("live", "vanilla") or member == arm["name"]:
                raise ArmError(f"arm '{arm['name']}': '{member}' cannot be a member")
            arm["ops"] += load_arm(member)["ops"]
    for op in arm["ops"]:
        if op.get("op") not in OPS:
            raise ArmError(f"arm '{arm['name']}': unknown op {op.get('op')!r}")
    return arm


def deep_merge(dst: dict, src: dict) -> dict:
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            deep_merge(dst[k], v)
        else:
            dst[k] = copy.deepcopy(v)
    return dst


def stable_settings(settings: dict) -> dict:
    """Give the settings without the values that a program of the user changes by itself.

    The program skill-budget sets the size of the skill list again when the skills change.
    The script setup-snapshot.sh also ignores this value (SETUP_SNAPSHOT_VOLATILE).
    """
    out = copy.deepcopy(settings)
    env = out.get("env")
    if isinstance(env, dict) and env.pop(BUDGET_KEY, None) is not None and not env:
        del out["env"]
    return out


def _each_hook(settings: dict):
    """Give (event, group, index, hook) for each hook command in the settings."""
    for event, groups in (settings.get("hooks") or {}).items():
        for group in groups:
            for i, hook in enumerate(list(group.get("hooks") or [])):
                yield event, group, i, hook


# The target of `>`, `>>` or `tee`, but not of `->` and `=>`.
WRITTEN = re.compile(r"(?:(?<![-=>])>>?\s*|\btee\s+(?:-\S+\s+)*)([^\s;|&]+)")
IMPORT = re.compile(r"(?<!\S)@((?:~/|/|\.\.?/)?[\w.][\w./+-]*)")


def _config_name() -> re.Pattern:
    """Give the pattern of a path in the config folder."""
    homes = "|".join(re.escape(h) for h in ("~", "$HOME", "${HOME}", str(paths.HOME)))
    live = str(paths.LIVE)
    roots = ("$CLAUDE_CONFIG_DIR", "${CLAUDE_CONFIG_DIR}", paths.SB_CONFIG, live)
    config = "|".join(re.escape(r) for r in roots)
    return re.compile(rf'(?:(?:{homes})"?/\.claude|{config})"?/([\w./+-]+)')


def written_paths(settings: dict) -> set:
    """Give the files of the config folder that a hook command writes. They are not a part
    of the setup."""
    return {
        os.path.normpath(paths.LIVE / rel)
        for *_, hook in _each_hook(settings)
        for target in WRITTEN.findall(hook.get("command", ""))
        for rel in _config_name().findall(target)
    }


def named_paths(settings: dict, md: str) -> list:
    """Give the paths of the config folder that a hook command or an import of CLAUDE.md names.

    The paths are relative to the config folder. Each of them is in the live setup.
    """
    live = paths.LIVE
    found = {
        os.path.normpath(live / rel)
        for *_, hook in _each_hook(settings)
        for rel in _config_name().findall(hook.get("command", ""))
    } - written_paths(settings)
    todo = [(live, md)]
    while todo:
        folder, text = todo.pop()
        for name in IMPORT.findall(text):
            f = paths.HOME / name[2:] if name.startswith("~/") else folder / name
            f = Path(os.path.normpath(str(f).rstrip(".")))
            if str(f) not in found and live in f.parents and f.is_file():
                todo.append((f.parent, f.read_text(errors="replace")))
                found.add(str(f))
    inside = (Path(f) for f in found if live in Path(f).parents)
    return sorted(f.relative_to(live) for f in inside if f.exists())


def is_private(rel: Path) -> bool:
    """Give True if the path is login data, a log or state of Claude Code, not the setup."""
    top = rel.parts[0]
    return top in PRIVATE or top.startswith(".") or rel.suffix in (".log", ".jsonl")


def apply_settings_ops(settings: dict, ops: list, config_path: str) -> dict:
    for op in ops:
        kind = op["op"]
        if kind == "settings_merge":
            deep_merge(settings, op["value"])
        elif kind == "plugin_disable":
            enabled = settings.setdefault("enabledPlugins", {})
            for n in op["names"]:
                if n not in enabled:
                    raise ArmError(f"plugin_disable: '{n}' is not in enabledPlugins")
                enabled[n] = False
        elif kind == "settings_drop_hooks":
            rx = re.compile(op["command_regex"])
            hit = 0
            for _event, group, _i, hook in list(_each_hook(settings)):
                if rx.search(hook.get("command", "")):
                    group["hooks"].remove(hook)
                    hit += 1
            if not hit:
                raise ArmError(
                    f"settings_drop_hooks: no hook matches {op['command_regex']!r}"
                )
            for event in list(settings.get("hooks") or {}):
                settings["hooks"][event] = [
                    g for g in settings["hooks"][event] if g.get("hooks")
                ]
        elif kind == "settings_sub_hook":
            rx = re.compile(op["command_regex"])
            hit = 0
            for _event, _group, _i, hook in _each_hook(settings):
                if rx.search(hook.get("command", "")):
                    hook["command"] = op["command"]
                    hit += 1
            if not hit:
                raise ArmError(
                    f"settings_sub_hook: no hook matches {op['command_regex']!r}"
                )
    text = json.dumps(settings, indent=2).replace("{CONFIG}", config_path)
    return json.loads(text)


def section_span(text: str, heading: str) -> tuple[int, int]:
    """Give the first line and the line after the last line of a section of CLAUDE.md."""
    lines = text.split("\n")
    try:
        a = next(i for i, ln in enumerate(lines) if ln.strip() == heading.strip())
    except StopIteration:
        raise ArmError(f"claude_md_section: no heading {heading!r}") from None
    b = next(
        (
            i
            for i in range(a + 1, len(lines))
            if re.match(r"# \S", lines[i])
            or lines[i].startswith("<claude-mem-context>")
        ),
        len(lines),
    )
    return a, b


def section_sha(text: str, heading: str) -> str:
    """Give the hash of the text of a section. Empty lines at its end do not count."""
    a, b = section_span(text, heading)
    body = "\n".join(text.split("\n")[a:b]).rstrip("\n")
    return _sha(body.encode())


# The memory plugin writes a new block into the live CLAUDE.md in each session.
MEM_BLOCK = re.compile(r"<claude-mem-context>.*?</claude-mem-context>", re.DOTALL)
INDEX_LINE = re.compile(r"^- \[[^\]]*\]\(([^)]+)\)")


def map_memory_index(text: str, mapping: dict) -> tuple[str, int]:
    """Replace or remove lines of the memory index. Give (new text, count of changed lines).

    `mapping` has the name of a memory file as key. The value is the new line, or None to
    remove the line. A line with a file that the mapping does not have stays as it is. Thus
    a memory that is newer than the mapping is not lost.
    """
    out, changed = [], 0
    for line in text.split("\n"):
        m = INDEX_LINE.match(line)
        if m and m.group(1) in mapping:
            changed += 1
            new = mapping[m.group(1)]
            if new is not None:
                out.append(new)
        else:
            out.append(line)
    return "\n".join(out), changed


def apply_md_ops(text: str, ops: list) -> str:
    for op in ops:
        kind = op["op"]
        if kind == "claude_md_insert":
            block = op["text"].rstrip("\n") + "\n\n"
            marker = op.get("before")
            if marker and marker in text:
                at = text.index(marker)
                text = text[:at] + block + text[at:]
            else:
                text = text.rstrip("\n") + "\n\n" + block
        elif kind == "claude_md_sub":
            flags = re.MULTILINE | (re.DOTALL if op.get("dotall") else 0)
            text, n = re.subn(
                op["pattern"], op["repl"], text, count=op.get("count", 0), flags=flags
            )
            if n == 0 and op.get("must_match", True):
                raise ArmError(f"claude_md_sub: no match for {op['pattern']!r}")
        elif kind == "claude_md_drop_block":
            a, b = text.find(op["start"]), text.find(op["end"])
            if a < 0 or b < a:
                if op.get("must_match", True):
                    raise ArmError(f"claude_md_drop_block: no block {op['start']!r}")
                continue
            text = (
                text[:a].rstrip("\n") + "\n" + text[b + len(op["end"]) :].lstrip("\n")
            )
        elif kind == "claude_md_section":
            a, b = section_span(text, op["heading"])
            lines = text.split("\n")
            want = op.get("expect_sha")
            have = section_sha(text, op["heading"])
            if want and want != have:
                raise ArmError(
                    f"claude_md_section: the live section {op['heading']!r} is different from the text that the arm replaces (sha {have}, the arm expects {want}). Write the new text of the arm again from the live section."
                )
            new = (paths.REPO / op["file"]).read_text().rstrip("\n").split("\n")
            text = "\n".join(lines[:a] + new + [""] + lines[b:])
        elif kind == "claude_md_file":
            want = op.get("expect_sha")
            have = text_sha(text)
            if want != have:
                raise ArmError(
                    f"claude_md_file: the live CLAUDE.md is different from the text that the arm replaces (sha {have}, the arm expects {want}). Make the file of the arm again from the live text."
                )
            text = (paths.REPO / op["from"]).read_text()
    return text


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def text_sha(text: str) -> str:
    """Give the hash of a text, as the manifest and the op "expect_sha" have it."""
    return _sha(text.encode())


def arm_identity(arm: dict, texts: list) -> str:
    """Give the hash of all that makes an arm: its base, its ops, the content of the files
    of its ops, and the texts of its template. Two jobs with the same identity of an arm
    test the same arm. The name of the arm and the block of the memory plugin do not count.
    """
    ops = arm.get("ops", [])
    files = [op[key] for op in ops for key in ("file", "from") if key in op]
    body = [
        arm.get("base", "live"),
        ops,
        [_sha((paths.REPO / f).read_bytes()) for f in files],
        [text_sha(MEM_BLOCK.sub("", text)) for text in texts],
    ]
    return text_sha(json.dumps(body, sort_keys=True))


def _inside(root: Path, p: Path) -> bool:
    """True if `p` is in the folder `root` after each link in the path is followed."""
    return root.resolve() in p.resolve().parents


def _open_folders(top: Path) -> None:
    """Give the user all permissions for each folder in `top`. Do not follow a link.

    No process of the session operates at that time.
    """
    todo = [str(top)]
    while todo:
        folder = todo.pop()
        with contextlib.suppress(OSError):
            os.chmod(folder, 0o700)
            with os.scandir(folder) as entries:
                todo += [e.path for e in entries if e.is_dir(follow_symlinks=False)]


def _safe_rmtree(p: Path) -> None:
    """Remove a folder that this program made. Refuse a path outside the cache and data folders."""
    rp = p.resolve()
    roots = [paths.CACHE.resolve(), paths.DATA.resolve()]
    extra = os.environ.get("SETUP_BENCH_EXTRA_ROOT")
    if extra:
        roots.append(Path(extra).resolve())
    if not any(root in rp.parents for root in roots):
        raise ArmError(f"refuse to remove {rp}: it is not in the cache or data folder")
    try:
        shutil.rmtree(rp)
    except OSError:
        # A session can remove the permissions of its folders. The user owns them.
        _open_folders(rp)
        shutil.rmtree(rp)


def build_template(
    arm: dict,
    out: Path,
    *,
    mcp: str = "safe",
    memory: bool = True,
    config_path: str = paths.SB_CONFIG,
    project: str = paths.SB_PROJECT,
    link_credentials: bool = False,
) -> dict:
    """Make the config folder for an arm in `out` and return its manifest.

    mcp "safe" removes the MCP servers of the user (for example a browser), because a
    benchmark session must not be able to act outside the sandbox. mcp "full" keeps them.
    """
    live = paths.LIVE
    if out.exists():
        _safe_rmtree(out)
    out.mkdir(parents=True)
    ops = arm.get("ops", [])
    base = arm.get("base", "live")
    env = {}
    for op in ops:
        if op["op"] == "env":
            env.update(op["value"])

    user = json.loads(paths.LIVE_JSON.read_text()) if paths.LIVE_JSON.is_file() else {}
    user.pop("projects", None)
    servers = sorted((user.get("mcpServers") or {}).keys())
    if mcp == "safe" or base == "vanilla":
        user.pop("mcpServers", None)
    cj = out / ".claude.json"
    cj.write_text(json.dumps(user))
    cj.chmod(0o600)
    if link_credentials:
        (out / ".credentials.json").symlink_to(live / ".credentials.json")

    manifest = {
        "arm": arm["name"],
        "base": base,
        "mcp": mcp,
        "ops": ops,
        "env": env,
        "user_mcp_servers": servers,
        "path_env": "",
        "sha": {},
        "sizes": {},
    }
    live_file = live / "settings.json"
    live_settings = json.loads(live_file.read_text()) if live_file.is_file() else {}
    manifest["path_env"] = (live_settings.get("env") or {}).get("PATH", "")

    if base == "vanilla":
        if other := sorted({op["op"] for op in ops} - {"env"}):
            raise ArmError(
                f"arm '{arm['name']}': an arm with the base 'vanilla' can have only the op 'env', not {', '.join(other)}"
            )
        (out / "settings.json").write_text("{}\n")
        manifest["identity"] = arm_identity(arm, [])
        (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
        return manifest

    # The session gets PATH from the process, because the benchmark adds folders to it.
    settings = copy.deepcopy(live_settings)
    (settings.get("env") or {}).pop("PATH", None)
    settings = apply_settings_ops(settings, ops, config_path)
    stext = json.dumps(settings, indent=2) + "\n"
    (out / "settings.json").write_text(stext)
    manifest["sha"]["settings"] = _sha(stext.encode())

    index_text = ""
    md = (live / "CLAUDE.md").read_text() if (live / "CLAUDE.md").is_file() else ""
    md = apply_md_ops(md, ops)
    (out / "CLAUDE.md").write_text(md)
    manifest["sha"]["claude_md"] = _sha(md.encode())
    manifest["sizes"]["claude_md_bytes"] = len(md.encode())

    unlinked = {n for op in ops if op["op"] == "unlink" for n in op["names"]}
    if unlinked - set(LINK_DIRS):
        raise ArmError(f"unlink: unknown folders {sorted(unlinked - set(LINK_DIRS))}")
    for d in LINK_DIRS:
        if (live / d).exists() and d not in unlinked:
            (out / d).symlink_to(live / d)
    if (live / "keybindings.json").is_file():
        shutil.copy2(live / "keybindings.json", out / "keybindings.json")
    # CLAUDE.md can import the other texts of this folder.
    for f in live.glob("*.md"):
        if f.name != "CLAUDE.md" and f.is_file():
            shutil.copy2(f, out / f.name)

    hidden = {n for op in ops if op["op"] == "skills_hide" for n in op["names"]}
    skills = live / "skills"
    if skills.is_dir():
        names = sorted(p.name for p in skills.iterdir())
        if "*" in hidden:
            hidden = set(names)
        missing = hidden - set(names)
        if missing:
            raise ArmError(f"skills_hide: no skill folder {sorted(missing)}")
        if hidden:
            (out / "skills").mkdir()
            for n in names:
                if n not in hidden:
                    (out / "skills" / n).symlink_to((skills / n).resolve())
        else:
            (out / "skills").symlink_to(skills)
        manifest["sizes"]["skills"] = len(names) - len(hidden)

    plugins = live / "plugins"
    if plugins.is_dir():
        (out / "plugins").mkdir()
        for f in plugins.glob("*.json"):
            shutil.copy2(f, out / "plugins" / f.name)
        for d in PLUGIN_LINKS:
            if (plugins / d).exists():
                (out / "plugins" / d).symlink_to(plugins / d)
    manifest["sizes"]["plugins_on"] = sorted(
        k for k, v in (settings.get("enabledPlugins") or {}).items() if v
    )

    if any(op["op"] == "memory_off" for op in ops):
        memory = False
    if memory and paths.LIVE_MEMORY.is_dir():
        dst = out / "projects" / project / "memory"
        shutil.copytree(paths.LIVE_MEMORY, dst)
        for op in ops:
            if op["op"] == "memory_file":
                target = dst / op["rel"]
                if not _inside(dst, target):
                    raise ArmError(
                        f"memory_file: '{op['rel']}' is not in the memory folder of the arm"
                    )
                want = op.get("expect_sha")
                if want:
                    live_file = paths.LIVE_MEMORY / op["rel"]
                    have = (
                        text_sha(live_file.read_text())
                        if live_file.is_file()
                        else "no file"
                    )
                    if want != have:
                        raise ArmError(
                            f"memory_file: the live file '{op['rel']}' is different from the text that the arm replaces (sha {have}, the arm expects {want}). Make the file of the arm again from the live file."
                        )
                target.write_text((paths.REPO / op["from"]).read_text())
            elif op["op"] == "memory_index_map":
                idx = dst / "MEMORY.md"
                mapping = json.loads((paths.REPO / op["from"]).read_text())
                new, changed = map_memory_index(idx.read_text(), mapping)
                if changed < op.get("min_lines", 1):
                    raise ArmError(
                        f"memory_index_map: only {changed} lines of the memory index are in the mapping"
                    )
                idx.write_text(new)
                manifest["sizes"]["memory_index_changed"] = changed
        manifest["sizes"]["memory_files"] = sum(1 for _ in dst.glob("*.md"))
        idx = dst / "MEMORY.md"
        manifest["sizes"]["memory_index_bytes"] = (
            idx.stat().st_size if idx.is_file() else 0
        )
        if idx.is_file():
            index_text = idx.read_text()
            manifest["sha"]["memory_index"] = text_sha(index_text)

    for op in ops:
        if op["op"] == "file":
            dst = out / op["rel"]
            if not _inside(out, dst):
                raise ArmError(
                    f"file: '{op['rel']}' is not in the config folder of the arm. An arm cannot write to the live setup."
                )
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(
                (paths.REPO / op["from"]).read_text().replace("{CONFIG}", config_path)
            )
            dst.chmod(int(op.get("mode", "644"), 8))

    named = named_paths(settings, md)
    for name in {rel.parts[0] for rel in named if not is_private(rel)} - unlinked:
        if not (out / name).exists():
            (out / name).symlink_to(live / name)
        elif name in ("skills", "plugins"):
            continue  # The arm can hide a part of these two.
        elif (live / name).is_dir() and not (out / name).is_symlink():
            # The arm has its own file in this folder. The other files are those of the setup.
            for entry in (live / name).iterdir():
                if not (out / name / entry.name).exists():
                    (out / name / entry.name).symlink_to(entry)
    if absent := [str(rel) for rel in named if not (out / rel).exists()]:
        print(
            f"warning: a hook or an import of the arm '{arm['name']}' names files that are not in the sandbox: {', '.join(absent)}",
            file=sys.stderr,
        )

    # An arm can set the budget of the skill list. Then the value is in the ops of the arm.
    stable = json.dumps(stable_settings(settings), sort_keys=True)
    manifest["identity"] = arm_identity(arm, [stable, md, index_text])
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest
