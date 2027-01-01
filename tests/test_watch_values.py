"""Tests for the fingerprint of the setup and for each decision of the watcher."""

import argparse
import contextlib
import io
import json
import os
import sqlite3
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from setup_bench import gate, paths, watch

SNAPSHOT = """setup_snapshot() {
  echo "snapshot:cwd $1"
  echo "skill:$1/.claude/skills/a/SKILL.md 1-2"
  echo "plugin:p1 abc"
  echo "mcp:m1 abc"
  echo "file:$1/.claude/hooks/h.sh abc"
  echo "file:$1/.claude/settings.json abc"
}
"""
OLD = {
    "hash": "h1",
    "parts": {"skills": "1"},
    "lines": {"skills": ["skill:/x/a/SKILL.md 1"]},
}
NEW = {
    "hash": "h2",
    "parts": {"skills": "2"},
    "lines": {"skills": ["skill:/x/a/SKILL.md 1", "skill:/x/b/SKILL.md 1"]},
}
START = "watch: start the gate for: skills (1 lines: b)\n"


def fixed_time(fmt, *_args):
    """Give a fixed time in each format that the watcher uses."""
    return {
        "%Y-%m-%d": "2026-11-27",
        "%Y-%m-%d %H:%M:%S": "2026-11-27 23:00:00",
    }[fmt]


def stat_line(f):
    st = f.stat()
    return f"{f} {st.st_mtime_ns}-{st.st_size}"


class PartOf(unittest.TestCase):
    def test_each_kind_of_line_has_its_component(self):
        cases = {
            "skill:/h/.claude/skills/a/SKILL.md 1-2": "skills",
            "plugin:p1 abc": "plugins",
            "mcp:m1 abc": "mcp",
            "file:/h/.claude/hooks/a.sh abc": "hooks",
            "file:/h/.claude/agents/a.md abc": "agents",
            "file:/h/.claude/commands/a.md abc": "commands",
            "file:/h/.claude/output-styles/a.md abc": "output-styles",
            "file:/h/.claude/keybindings.json abc": "files",
            "file:/h/.claude/settings.json abc": None,
            "file:/h/.claude/CLAUDE.md abc": None,
            "snapshot:version 3": None,
        }
        for line, part in cases.items():
            self.assertEqual(watch._part_of(line), part, line)


class RouterContent(unittest.TestCase):
    """The hash of the index of the skill router (an SQLite file)."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = Path(tmp.name) / "a b?.sqlite"
        self.do(
            "CREATE TABLE skills (id TEXT, hash TEXT, indexed_at INTEGER, ord INTEGER)",
            "CREATE TABLE usage (id INTEGER PRIMARY KEY, skill TEXT)",
            "CREATE TABLE meta (key TEXT, value TEXT)",
            "CREATE TABLE usage_rules (rule TEXT)",
            "CREATE VIRTUAL TABLE fts USING fts5(id, body)",
            "INSERT INTO skills VALUES ('a', 'h1', 5, 1), ('b', 'h2', 5, 2)",
            "INSERT INTO meta VALUES ('ref', '{\"at\": 5, \"n\": 2}'), ('w', '{\"at\":')",
            "INSERT INTO fts VALUES ('a', 'one'), ('b', 'two')",
        )
        self.first = self.sha()

    def do(self, *lines):
        with contextlib.closing(sqlite3.connect(self.file)) as db:
            for line in lines:
                db.execute(line)
            db.commit()

    def sha(self):
        return watch._router_sha(str(self.file))

    def test_the_use_of_the_router_is_not_a_change(self):
        self.do("PRAGMA journal_mode = WAL")
        for lines in (
            ["INSERT INTO usage (skill) VALUES ('a')"],
            # The same skills get a new index, in a different sequence.
            [
                "DELETE FROM skills",
                "INSERT INTO skills VALUES ('b','h2',9,2), ('a','h1',9,1)",
            ],
            ["UPDATE meta SET value = '{\"at\": 9, \"n\": 2}' WHERE key = 'ref'"],
            ["INSERT INTO fts(fts) VALUES ('optimize')", "ANALYZE"],
        ):
            with self.subTest(lines=lines):
                self.do(*lines)
                self.assertEqual(self.sha(), self.first)

    def test_a_change_of_the_index_is_a_change(self):
        seen = {self.first}
        for line in (
            "UPDATE skills SET hash = 'h3' WHERE id = 'a'",
            "INSERT INTO skills VALUES ('c', 'h4', 5, 3)",
            "UPDATE meta SET value = '{\"at\": 5, \"n\": 3}' WHERE key = 'ref'",
            "UPDATE fts SET body = 'three' WHERE id = 'a'",
            "UPDATE skills SET ord = 7 WHERE id = 'a'",
            "INSERT INTO usage_rules VALUES ('x')",
            "CREATE TABLE more (a TEXT)",
        ):
            with self.subTest(line=line):
                self.do(line)
                self.assertNotIn(self.sha(), seen)
                seen.add(self.sha())

    def test_a_file_that_is_not_a_database_or_is_absent(self):
        self.file.write_text("text 1")
        first = self.sha()
        self.file.write_text("text 2")
        self.assertNotEqual(self.sha(), first)
        self.file.unlink()
        self.assertEqual(self.sha(), "no file")
        self.assertFalse(self.file.exists())


class Fingerprint(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve() / "home"
        self.live = self.home / ".claude"
        self.memory = self.live / "projects" / "-home" / "memory"
        self.program = self.home / "bin" / "claude"
        for patch in (
            mock.patch.object(paths, "HOME", self.home),
            mock.patch.object(paths, "LIVE", self.live),
            mock.patch.object(paths, "LIVE_MEMORY", self.memory),
            mock.patch.object(paths, "CLAUDE_BIN", str(self.program)),
            mock.patch.object(paths, "DATA", self.home / "data"),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def write(self, path, text):
        f = self.home / path
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
        return f

    def full_setup(self):
        """Write one file for each part of the fingerprint. Give the files."""
        return {
            "script": self.write(".claude/hooks/setup-snapshot.sh", SNAPSHOT),
            "settings": self.write(".claude/settings.json", '{"model": "x"}\n'),
            "md": self.write(
                ".claude/CLAUDE.md",
                "Rule 1.\n<claude-mem-context>\none\n</claude-mem-context>\n",
            ),
            "profile": self.write("notes/INDEX.md", "profile\n"),
            "index": self.write(
                ".claude/projects/-home/memory/MEMORY.md", "- [A](a.md)\n"
            ),
            "memory": self.write(".claude/projects/-home/memory/a.md", "fact\n"),
            "playbook": self.write(".local/share/playbooks/p.md", "playbook\n"),
            "skill": self.write(".agents/skills/s1/SKILL.md", "skill\n"),
            "db": self.write("router/skills.db", "db"),
            "router": self.write(
                ".config/skill-router/env", f'A=1\nROUTER_DB="{self.home}/router/skills.db"\n'
            ),
            "program": self.write("bin/claude", "program"),
        }

    def test_an_empty_home_has_only_the_path_of_the_program(self):
        fp = watch.fingerprint()
        self.assertEqual(fp["lines"], {"claude_code": [str(self.program)]})
        parts = {"claude_code": watch._sha(str(self.program))}
        self.assertEqual(fp["parts"], parts)
        self.assertEqual(fp["hash"], watch._sha(json.dumps(parts)))

    def test_each_part_of_the_setup_has_its_lines(self):
        files = self.full_setup()
        with mock.patch.object(watch.subprocess, "run", wraps=subprocess.run) as call:
            fp = watch.fingerprint()
        call.assert_called_once_with(
            [
                "bash",
                "-c",
                'source "$1"; setup_snapshot "$2"',
                "bash",
                str(files["script"]),
                str(self.home),
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        sha = watch._sha
        self.assertEqual(
            fp["lines"],
            {
                "skills": [f"skill:{self.home}/.claude/skills/a/SKILL.md 1-2"],
                "plugins": ["plugin:p1 abc"],
                "mcp": ["mcp:m1 abc"],
                "hooks": [f"file:{self.home}/.claude/hooks/h.sh abc"],
                "settings": [sha('{"model": "x"}\n')],
                "claude_md": [sha("Rule 1.\n\n")],
                "profile_index": [sha("profile\n")],
                "memory_index": [sha("- [A](a.md)\n")],
                "memory_files": [f"{files['memory']} {sha('fact' + chr(10))}"],
                "playbooks": [f"{files['playbook']} {sha('playbook' + chr(10))}"],
                "vault": [stat_line(files["skill"])],
                "skill_files": [f"{files['skill']} {watch._file_sha(files['skill'])}"],
                "router": [sha(files["router"].read_text()), stat_line(files["db"])],
                "claude_code": [str(self.program), stat_line(files["program"])],
            },
        )
        self.assertEqual(list(fp["parts"]), sorted(fp["lines"]))
        self.assertEqual(
            fp["parts"], {k: sha("\n".join(v)) for k, v in fp["lines"].items()}
        )
        self.assertEqual(fp["hash"], sha(json.dumps(fp["parts"], sort_keys=True)))

    def test_each_linked_file_counts_with_no_snapshot_script(self):
        self.write(".claude/hooks/__pycache__/h.pyc", "cache")
        files = {
            "hooks": self.write(".claude/hooks/lib/h.sh", "one"),
            "agents": self.write(".claude/agents/a.md", "one"),
            "commands": self.write(".claude/commands/c.md", "one"),
            "output-styles": self.write(".claude/output-styles/o.md", "one"),
            "rules": self.write(".claude/rules/r.md", "one"),
            "instructions": self.write(".claude/TOOLS.md", "one"),
            "plugins": self.write(".claude/plugins/installed_plugins.json", "{}"),
        }
        first = watch.fingerprint()
        self.assertNotIn("pycache", json.dumps(first))
        for part, f in files.items():
            with self.subTest(part=part):
                old = f.read_text()
                f.write_text("two")
                new = watch.fingerprint()
                self.assertEqual(
                    {k for k in new["parts"] if new["parts"][k] != first["parts"][k]},
                    {part},
                )
                self.assertNotEqual(watch.setup_hash(new), watch.setup_hash(first))
                f.write_text(old)

    def assert_changes(self, f, part):
        """Change the file `f`. The fingerprint must have a change in only this part."""
        first = watch.fingerprint()
        f.write_text(f.read_text() + "more")
        new = watch.fingerprint()
        (changed,) = watch.changed_parts(first, new)
        self.assertTrue(changed.startswith(f"{part} (2 lines"), changed)
        self.assertNotEqual(watch.setup_hash(new), watch.setup_hash(first))

    def test_a_file_that_a_hook_or_an_import_names_counts(self):
        hook = {"type": "command", "command": "bash ~/.claude/scripts/guard.sh"}
        settings = {"hooks": {"PreToolUse": [{"hooks": [hook]}]}}
        self.write(".claude/settings.json", json.dumps(settings))
        self.write(".claude/CLAUDE.md", "@docs/extra.md\n")
        self.write(".claude/scripts/guard.sh", "one")
        for name in ("scripts/lib.sh", "docs/extra.md"):
            self.assert_changes(self.write(f".claude/{name}", "one"), "named_files")
        self.assertNotIn("sessions", json.dumps(watch.fingerprint()))

    def test_the_linked_parts_have_a_hash_of_their_own(self):
        self.full_setup()
        self.write(".claude/TOOLS.md", "one")
        first = watch.linked_parts(watch.fingerprint())
        for name in (
            "settings.json",
            "CLAUDE.md",
            "TOOLS.md",
            "projects/-home/memory/MEMORY.md",
            "projects/-home/memory/a.md",
            "../.local/share/playbooks/p.md",
        ):
            self.write(f".claude/{name}", "{}")
            self.assertEqual(watch.linked_parts(watch.fingerprint()), first, name)
        for name in (".agents/skills/s1/SKILL.md", ".claude/rules/r.md"):
            self.write(name, "new")
            new = watch.linked_parts(watch.fingerprint())
            self.assertNotEqual(new, first, name)
            first = new

    def test_a_log_that_a_hook_writes_is_not_a_change(self):
        command = (
            "bash ~/.claude/scripts/a.sh >> ~/.claude/audit.log 2>> ~/.claude/logs/e"
        )
        hook = {"type": "command", "command": command}
        settings = {"hooks": {"Stop": [{"hooks": [hook]}]}}
        self.write(".claude/settings.json", json.dumps(settings))
        self.write(".claude/scripts/a.sh", "one")
        logs = ("audit.log", "logs/e", "scripts/a.log", "hooks/h.log")
        for name in logs:
            self.write(f".claude/{name}", "one")
        first = watch.fingerprint()
        for name in logs:
            self.write(f".claude/{name}", "two")
        self.assertEqual(watch.fingerprint(), first)

    def test_a_file_that_a_hook_writes_is_not_a_change(self):
        command = (
            "jq -r .tool_input.command ~/.claude/settings.json >> ~/.claude/commands.txt;"
            " date | tee -a ~/.claude/dates.txt; date >> ~/.claude/hooks/dates.txt"
        )
        hook = {"type": "command", "command": command}
        settings = {"hooks": {"Stop": [{"hooks": [hook]}]}}
        self.write(".claude/settings.json", json.dumps(settings))
        written = (
            "commands.txt",
            "dates.txt",
            "hooks/dates.txt",
            "hooks/pack/.state.json",
        )
        for name in written:
            self.write(f".claude/{name}", "one")
        first = watch.fingerprint()
        for name in written:
            self.write(f".claude/{name}", "two")
        self.assertEqual(watch.fingerprint(), first)
        linked = watch.linked_parts(first)
        self.write(".claude/settings.json", json.dumps({**settings, "model": "x"}))
        self.assertEqual(watch.linked_parts(watch.fingerprint()), linked)

    def test_a_linked_folder_below_the_hooks_counts(self):
        f = self.write("dotfiles/hooks/h.sh", "one")
        self.write(".claude/hooks/x.sh", "one")
        (self.live / "hooks" / "linked").symlink_to(f.parent)
        self.assert_changes(f, "hooks")

    def test_the_files_of_an_installed_plugin_count(self):
        folder = self.live / "plugins" / "cache" / "market" / "p1" / "1.0"
        f = self.write(folder.relative_to(self.home) / "hooks" / "p.sh", "one")
        old = self.write(folder.parent.relative_to(self.home) / "0.9" / "p.sh", "one")
        entry = {"scope": "user", "installPath": str(folder)}
        self.write(
            ".claude/plugins/installed_plugins.json",
            json.dumps({"version": 2, "plugins": {"p1@market": [entry]}}),
        )
        self.assert_changes(f, "plugin_files")
        first = watch.fingerprint()
        old.write_text("two")
        self.write(folder.relative_to(self.home) / ".in_use" / "123", "")
        self.write(folder.relative_to(self.home) / ".orphaned_at", "1")
        self.assertEqual(watch.fingerprint(), first)

    def test_a_list_of_plugins_with_an_unknown_form_has_no_folders(self):
        for text in ("{", "[]", '{"plugins": []}', '{"plugins": {"p": ["x", {}]}}'):
            self.write(".claude/plugins/installed_plugins.json", text)
            self.assertNotIn("plugin_files", watch.fingerprint()["lines"])

    def test_a_new_memory_block_in_claude_md_is_not_a_change(self):
        files = self.full_setup()
        first = watch.fingerprint()
        files["md"].write_text(
            "Rule 1.\n<claude-mem-context>\ntwo\nlines\n</claude-mem-context>\n"
        )
        second = watch.fingerprint()
        self.assertEqual(second["hash"], first["hash"])
        files["md"].write_text("Rule 2.\n")
        third = watch.fingerprint()
        self.assertNotEqual(third["parts"]["claude_md"], first["parts"]["claude_md"])
        self.assertNotEqual(third["hash"], first["hash"])
        self.assertEqual(watch.changed_parts(first, third), ["claude_md (2 lines)"])

    def test_a_new_time_of_a_memory_file_is_not_a_change(self):
        files = self.full_setup()
        first = watch.fingerprint()
        files["memory"].write_text("fact\n")
        self.assertEqual(watch.fingerprint()["hash"], first["hash"])
        files["memory"].write_text("a different fact\n")
        self.assertEqual(
            watch.changed_parts(first, watch.fingerprint()), ["memory_files (2 lines)"]
        )

    def content(self) -> str:
        return watch.setup_hash(watch.fingerprint())

    def snapshot(self):
        """Use a snapshot script that prints the time stamps of files, as the real one."""
        self.write(
            ".claude/hooks/setup-snapshot.sh",
            "setup_snapshot() {\n"
            '  find "$1/.claude/skills" -name SKILL.md -printf "skill:%p %T@-%s\\n"\n'
            '  find "$1/.claude/hooks" -type f -printf "file:%p %T@-%s\\n"\n'
            '  echo "plugin:p1 1-2"\n'
            "}\n",
        )

    def test_a_new_time_stamp_does_not_change_the_content(self):
        files = self.full_setup()
        self.snapshot()
        files["live skill"] = self.write(".claude/skills/a/SKILL.md", "skill\n")
        files["hook"] = self.write(".claude/hooks/h.sh", "hook\n")
        first, content = watch.fingerprint(), self.content()
        for name in ("live skill", "hook", "skill", "db", "program", "settings"):
            with self.subTest(file=name):
                os.utime(files[name], (1, 1))
                self.assertEqual(self.content(), content)
        # The fingerprint of the watcher has the time stamps.
        self.assertNotEqual(watch.fingerprint()["hash"], first["hash"])

    def test_each_change_of_a_file_changes_the_content(self):
        files = self.full_setup()
        self.snapshot()
        files["live skill"] = self.write(".claude/skills/a/SKILL.md", "skill\n")
        files["hook"] = self.write(".claude/hooks/h.sh", "hook\n")
        seen = {self.content()}
        for name, f in files.items():
            if name == "script":
                continue
            with self.subTest(file=name):
                # The size stays the same, and the time also.
                st, data = f.stat(), f.read_bytes()
                f.write_bytes(data.replace(b"l", b"L").replace(b"r", b"R") + b" ")
                if name == "db":
                    f.write_bytes(b"dB")
                os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))
                self.assertNotIn(self.content(), seen)
                seen.add(self.content())
        self.write(".claude/skills/b/SKILL.md", "a new skill\n")
        self.assertNotIn(self.content(), seen)

    def test_the_budget_of_the_skill_list_does_not_change_the_content(self):
        files = self.full_setup()
        first = self.content()
        files["settings"].write_text(
            '{"env": {"SLASH_COMMAND_TOOL_CHAR_BUDGET": "9"}, "model": "x"}'
        )
        self.assertEqual(self.content(), first)
        files["settings"].write_text('{"env": {"OTHER": "9"}, "model": "x"}')
        other = self.content()
        self.assertNotEqual(other, first)
        files["settings"].write_text('{"model": "x", "env": {"OTHER": "9"}}')
        self.assertEqual(self.content(), other)
        # Settings that are not JSON: each change counts.
        files["settings"].write_text("{")
        broken = self.content()
        files["settings"].write_text("{ ")
        self.assertNotEqual(self.content(), broken)

    def test_the_usage_table_of_the_router_does_not_change_the_content(self):
        files = self.full_setup()
        files["db"].unlink()

        def sql(line):
            with contextlib.closing(sqlite3.connect(files["db"])) as db:
                db.execute(line)
                db.commit()

        sql("CREATE TABLE usage (skill TEXT)")
        first = self.content()
        sql("INSERT INTO usage VALUES ('x')")
        self.assertEqual(self.content(), first)
        sql("CREATE TABLE skills (id TEXT)")
        self.assertNotEqual(self.content(), first)

    def skill_lines(self) -> dict:
        """Give the lines of the skill files: {path below the home folder: value}."""
        lines = watch.fingerprint()["lines"].get("skill_files", [])
        self.assertEqual(lines, sorted(lines))
        pairs = [line.rsplit(" ", 1) for line in lines]
        return {k.removeprefix(f"{self.home}/"): v for k, v in pairs}

    def test_the_files_of_a_skill_are_a_part_of_the_setup(self):
        script = self.write(".agents/skills/s1/scripts/deep/run me.sh", "one\n")
        page = self.write(".claude/skills/s2/references/a.md", "page\n")
        synced = self.write(".claude/skills/synced/account/s3/b.js", "js\n")
        hidden = self.write(".agents/skills/s1/.data/c", "c\n")
        files = (script, page, synced, hidden)
        self.assertEqual(
            self.skill_lines(),
            {str(f.relative_to(self.home)): watch._file_sha(f) for f in files},
        )
        seen, first = {self.content()}, watch.fingerprint()
        for f in files:
            with self.subTest(file=f.name):
                # The size and the time stay the same.
                st = f.stat()
                f.write_text(f.read_text().upper())
                os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))
                self.assertNotIn(self.content(), seen)
                seen.add(self.content())
        self.assertEqual(
            watch.changed_parts(first, watch.fingerprint()),
            ["skill_files (8 lines: s1, s2, s3)"],
        )
        script.unlink()
        self.assertNotIn(self.content(), seen)

    def test_a_new_time_of_a_skill_file_is_not_a_change(self):
        script = self.write(".agents/skills/s1/run.sh", "one\n")
        first, content = watch.fingerprint(), self.content()
        os.utime(script, (1, 1))
        self.assertEqual(watch.fingerprint(), first)
        script.unlink()
        self.write(".agents/skills/s1/run.sh", "one\n")
        self.assertEqual(watch.fingerprint(), first)
        self.assertEqual(self.content(), content)

    def test_caches_and_the_state_of_programs_are_not_a_part_of_a_skill(self):
        self.write(".agents/skills/s1/a.py", "a\n")
        first = self.skill_lines()
        self.assertEqual(list(first), [".agents/skills/s1/a.py"])
        for name in watch.NOT_SKILL:
            self.write(f".agents/skills/s1/{name}/x", "x")
            self.write(f".agents/skills/s1/inner/{name}/x", "x")
            self.write(f".agents/skills/{name}/x", "x")
        self.write(".agents/skills/s1/a.pyc", "x")
        self.write(".agents/skills/state.json", "x")
        self.write(".claude/skills/synced/state", "x")
        self.write(".claude/skills/synced/account/manifest.json", "x")
        os.mkfifo(self.home / ".agents/skills/s1/pipe")
        (self.home / ".agents/skills/s1/broken").symlink_to("none")
        self.assertEqual(self.skill_lines(), first)
        # A git worktree has a file with the name .git.
        self.write(".agents/skills/s2/.git", "x")
        self.assertEqual(self.skill_lines(), first)

    def test_a_link_to_a_skill_has_one_line_and_a_loop_stops(self):
        skill = self.write(".agents/skills/s1/a.py", "a\n").parent
        other = self.write("elsewhere/b.py", "b\n").parent
        (skill / "loop").symlink_to(skill)
        live = self.live / "skills"
        live.mkdir(parents=True)
        (live / "s1").symlink_to(skill)
        (live / "s2").symlink_to(other)
        self.assertEqual(
            self.skill_lines(),
            {
                ".agents/skills/s1/a.py": watch._file_sha(skill / "a.py"),
                ".agents/skills/s1/loop": str(skill),
                ".claude/skills/s1": str(skill),
                ".claude/skills/s2/b.py": watch._file_sha(other / "b.py"),
            },
        )

    def test_a_file_or_a_folder_with_no_permission_has_a_line(self):
        f = self.write(".agents/skills/s1/a.py", "a\n")
        folder = self.write(".agents/skills/s1/in/b.py", "b\n").parent
        f.chmod(0)
        folder.chmod(0)
        self.addCleanup(folder.chmod, 0o700)
        self.assertEqual(
            self.skill_lines(),
            {
                ".agents/skills/s1/a.py": "no-access",
                ".agents/skills/s1/in": "no-access",
            },
        )

    def test_a_file_that_did_not_change_is_not_read_again(self):
        f = self.write(".agents/skills/s1/a.py", "a\n")
        g = self.write(".agents/skills/s1/b.py", "b\n")
        later = watch.time.time() + 10
        first = self.skill_lines()
        # The files are new. Their hashes are not in the store, because a change in the same
        # moment could keep the time stamp.
        self.assertFalse(watch.hash_store().exists())
        with (
            mock.patch.object(watch.time, "time", return_value=later),
            mock.patch.object(watch, "_file_sha", wraps=watch._file_sha) as sha,
        ):
            self.assertEqual(self.skill_lines(), first)
            self.assertEqual(sha.call_count, 2)
            self.assertEqual(self.skill_lines(), first)
            self.assertEqual(sha.call_count, 2)
            st = f.stat()
            # The clock of the test hides the rule for a change in the same moment. Thus the
            # change must come some clock ticks of the computer later.
            time.sleep(0.05)
            f.write_text("A\n")
            os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))
            second = self.skill_lines()
            self.assertEqual(sha.call_count, 3)
            self.assertNotEqual(second, first)
            g.unlink()
            self.skill_lines()
            self.assertEqual(list(json.loads(watch.hash_store().read_text())), [str(f)])
            # A store that is not usable is made again.
            for text in ("[1]", "{", ""):
                watch.hash_store().write_text(text)
                self.assertEqual(len(self.skill_lines()), 1)
            self.assertEqual(sha.call_count, 6)
        self.assertEqual(
            [p.name for p in watch.hash_store().parent.iterdir()], ["skill-hashes.json"]
        )

    def test_the_name_of_a_skill_that_has_a_folder_with_the_name_skills(self):
        f = self.write(".agents/skills/s1/skills/inner/a.py", "a\n")
        first = watch.fingerprint()
        f.write_text("b\n")
        self.assertEqual(
            watch.changed_parts(first, watch.fingerprint()),
            ["skill_files (2 lines: s1)"],
        )

    def test_a_line_with_no_file_stays(self):
        for line in ("plugin:p1 1-2", "skill:/none/SKILL.md 1.5-2", "a", "x 12"):
            self.assertEqual(watch._content_line(line), line)

    def test_a_home_with_no_settings_and_no_router(self):
        self.assertEqual(self.content(), self.content())
        self.write(".config/skill-router/env", "A=1\n")
        self.assertEqual(self.content(), self.content())

    def test_a_router_file_with_no_database_has_only_its_hash(self):
        self.write(".config/skill-router/env", "A=1\n")
        self.assertEqual(watch.fingerprint()["lines"]["router"], [watch._sha("A=1\n")])

    def test_the_database_of_the_router_can_have_no_quotes(self):
        db = self.write("router/skills.db", "db")
        self.write(".config/skill-router/env", f"ROUTER_DB={db}\n")
        self.assertEqual(
            watch.fingerprint()["lines"]["router"],
            [watch._sha(f"ROUTER_DB={db}\n"), stat_line(db)],
        )


class ChangedParts(unittest.TestCase):
    def change(self, part, old_lines, new_lines):
        old = {"parts": {part: "1"}, "lines": {part: old_lines}}
        new = {"parts": {part: "2"}, "lines": {part: new_lines}}
        return watch.changed_parts(old, new)

    def test_only_three_parts_show_the_names_of_the_folders(self):
        lines = ["x:/h/one/file.md 1"]
        for part in ("skills", "vault", "hooks"):
            self.assertEqual(self.change(part, [], lines), [f"{part} (1 lines: one)"])
        for part in ("plugins", "mcp", "memory_files", "claude_md"):
            self.assertEqual(self.change(part, [], lines), [f"{part} (1 lines)"])

    def test_a_part_with_no_changed_line_has_no_names(self):
        self.assertEqual(self.change("skills", ["a"], ["a"]), ["skills (0 lines)"])

    def test_a_folder_name_with_a_colon_stays_complete(self):
        lines = ["skill:/h/skills/a:b/SKILL.md 1-2"]
        self.assertEqual(self.change("skills", [], lines), ["skills (1 lines: a:b)"])

    def test_no_more_than_six_names(self):
        lines = [f"skill:/h/skills/s{n}/SKILL.md 1" for n in range(8)]
        self.assertEqual(
            self.change("skills", [], lines),
            ["skills (8 lines: s0, s1, s2, s3, s4, s5)"],
        )

    def test_a_part_that_only_one_side_has_is_a_change(self):
        old = {"parts": {"mcp": "1"}, "lines": {"mcp": ["mcp:m1 a"]}}
        self.assertEqual(watch.changed_parts(old, {}), ["mcp (1 lines)"])
        self.assertEqual(watch.changed_parts({}, old), ["mcp (1 lines)"])
        self.assertEqual(watch.changed_parts(old, old), [])


class Watcher(unittest.TestCase):
    """Each decision of the watcher, with a stand-in for the fingerprint and for the gate."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name)
        self.now = 1_800_000_000.0
        self.current = OLD
        self.gate = mock.Mock(return_value=0)
        for patch in (
            mock.patch.object(paths, "DATA", self.data),
            mock.patch.object(watch, "fingerprint", lambda: self.current),
            mock.patch.object(gate, "run_gate", self.gate),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def call(self, **options):
        """Do one call of the watcher. Give its exit code and its output."""
        args = argparse.Namespace(
            **{
                "mode": "",
                "status": False,
                "shadow_restart": False,
                "force": False,
                **options,
            }
        )
        out = io.StringIO()
        with (
            contextlib.redirect_stdout(out),
            mock.patch.object(watch.time, "time", return_value=self.now),
            mock.patch.object(watch.time, "strftime", fixed_time),
        ):
            code = watch.cmd_watch(args)
        return code, out.getvalue()

    def pending(self, **state):
        """Save the state after the first call that found the change NEW."""
        watch.save_state({"gated": OLD, "pending": {"hash": "h2", "since": 1}, **state})
        self.current = NEW

    def test_the_first_call_saves_the_fingerprint(self):
        self.assertEqual(self.call(), (0, "watch: first call, saved the fingerprint\n"))
        self.assertEqual(watch.load_state(), {"gated": OLD, "gated_time": self.now})
        self.gate.assert_not_called()

    def baseline(self, fingerprint):
        paths.save_json(gate.baseline_file(), {"fingerprint": fingerprint})

    def test_the_first_call_sees_no_change_after_the_baseline(self):
        for fingerprint in (watch.setup_hash(OLD), ""):
            self.baseline(fingerprint)
            watch.state_file().unlink(missing_ok=True)
            self.assertIn("first call, saved the fingerprint", self.call()[1])

    def test_a_change_after_the_baseline_starts_the_gate(self):
        self.baseline("an other setup")
        code, out = self.call()
        self.assertEqual(code, 0)
        self.assertIn("different from the baseline. Wait for one more call.", out)
        self.gate.assert_not_called()
        self.call()
        self.assertEqual(
            self.gate.call_args.kwargs["changes"],
            ["the setup is different from the baseline"],
        )

    def test_the_same_setup_is_no_change(self):
        watch.save_state({"gated": OLD, "pending": {"hash": "h9", "since": 1}})
        self.assertEqual(self.call(), (0, "watch: no change\n"))
        self.assertEqual(watch.load_state(), {"gated": OLD})
        self.gate.assert_not_called()

    def test_a_change_waits_for_one_more_call(self):
        watch.save_state({"gated": OLD})
        self.current = NEW
        self.assertEqual(
            self.call(),
            (
                0,
                "watch: change found: skills (1 lines: b). Wait for one more call.\n",
            ),
        )
        self.assertEqual(
            watch.load_state()["pending"], {"hash": "h2", "since": self.now}
        )
        self.gate.assert_not_called()

    def test_a_different_change_at_the_second_call_waits_again(self):
        watch.save_state({"gated": OLD, "pending": {"hash": "h7", "since": 1}})
        self.current = NEW
        code, out = self.call()
        self.assertEqual(code, 0)
        self.assertIn("Wait for one more call.", out)
        self.assertEqual(watch.load_state()["pending"]["hash"], "h2")
        self.gate.assert_not_called()

    def test_the_second_call_with_the_same_change_starts_the_gate(self):
        self.pending()
        self.gate.return_value = 1
        self.assertEqual(self.call(), (1, START))
        self.gate.assert_called_once_with(
            note=True, changes=["skills (1 lines: b)"], fingerprint=NEW, lock_wait=0
        )
        state = watch.load_state()
        self.assertEqual(state["last_run"], self.now)
        self.assertEqual(state["runs"], ["2026-11-27 23:00:00"])

    def test_the_gate_waits_while_the_last_run_is_too_new(self):
        self.pending(last_run=self.now - watch.MIN_INTERVAL_S + 1)
        self.assertEqual(
            self.call(),
            (0, "watch: change found, but the last gate run is too new. Wait.\n"),
        )
        self.gate.assert_not_called()
        self.assertNotIn("runs", watch.load_state())
        # The option --force ignores the interval.
        self.assertEqual(self.call(force=True), (0, START))
        self.gate.assert_called_once()

    def test_the_gate_starts_when_the_interval_is_complete(self):
        self.pending(last_run=self.now - watch.MIN_INTERVAL_S)
        self.assertEqual(self.call(), (0, START))
        self.gate.assert_called_once()

    def test_with_no_earlier_run_the_watcher_does_not_wait(self):
        self.now = float(watch.MIN_INTERVAL_S)
        self.pending()
        self.assertEqual(self.call(), (0, START))
        self.gate.assert_called_once()

    def test_the_limit_of_gate_runs_for_one_day(self):
        today = [f"2026-11-27 00:00:{n:02}" for n in range(watch.DAILY_CAP)]
        self.pending(runs=today)
        self.assertEqual(
            self.call(),
            (
                0,
                f"watch: change found, but {watch.DAILY_CAP} gate runs are the limit for one day. Wait.\n",
            ),
        )
        self.gate.assert_not_called()
        # The option --force ignores the limit.
        self.assertEqual(self.call(force=True), (0, START))
        self.gate.assert_called_once()
        self.assertEqual(watch.load_state()["runs"], [*today, "2026-11-27 23:00:00"])

    def test_the_runs_of_a_different_day_do_not_count(self):
        today = [f"2026-11-27 00:00:{n:02}" for n in range(watch.DAILY_CAP - 1)]
        self.pending(runs=["2026-11-26 10:00:00", "2026-11-26 11:00:00", *today])
        self.assertEqual(self.call(), (0, START))
        self.gate.assert_called_once()
        self.assertEqual(watch.load_state()["runs"], [*today, "2026-11-27 23:00:00"])

    def test_each_mode_option_goes_to_the_mode_command(self):
        for options in ({"mode": "shadow"}, {"status": True}, {"shadow_restart": True}):
            with (
                mock.patch.object(watch, "cmd_mode", return_value=9) as mode,
                mock.patch.object(watch, "fingerprint") as fingerprint,
            ):
                self.assertEqual(self.call(**options), (9, ""), options)
                mode.assert_called_once()
                fingerprint.assert_not_called()

    def test_the_state_is_saved_in_a_folder_that_does_not_exist(self):
        with mock.patch.object(paths, "DATA", self.data / "a" / "b"):
            watch.save_state({"x": 1})
            watch.save_state({"x": 2})
            self.assertEqual(watch.load_state(), {"x": 2})
            folder = self.data / "a" / "b" / "watch"
            self.assertEqual([f.name for f in folder.iterdir()], ["state.json"])

    def test_a_state_file_with_bad_content_is_an_empty_state(self):
        watch.save_state({"x": 1})
        watch.state_file().write_text("not json")
        self.assertEqual(watch.load_state(), {})


if __name__ == "__main__":
    unittest.main()
