"""Tests for the exact values of the copy of the live setup that an arm gets."""

import contextlib
import io
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from setup_bench import mirror, paths
from tests.test_mirror import CLAUDE_MD, SETTINGS

INDEX = "- [A](a.md)\n- [B](b.md)\n"
HOOK = "#!/bin/sh\ncat {CONFIG}/arm-files/text.md {CONFIG}/x\n"


def mode(path):
    return stat.S_IMODE(path.stat().st_mode)


def md(text, **op):
    return mirror.apply_md_ops(text, [op])


class DeepMerge(unittest.TestCase):
    def test_a_dictionary_replaces_a_value_that_is_not_a_dictionary(self):
        out = mirror.deep_merge({"a": 1, "keep": 0}, {"a": {"b": 2}})
        self.assertEqual(out, {"a": {"b": 2}, "keep": 0})

    def test_a_dictionary_goes_into_a_key_that_is_absent(self):
        self.assertEqual(mirror.deep_merge({}, {"a": {"b": 2}}), {"a": {"b": 2}})

    def test_a_value_that_is_not_a_dictionary_replaces_a_dictionary(self):
        self.assertEqual(mirror.deep_merge({"a": {"b": 2}}, {"a": 5}), {"a": 5})

    def test_two_dictionaries_merge_and_the_source_does_not_change(self):
        src = {"a": {"new": [1]}}
        dst = {"a": {"old": 1}}
        out = mirror.deep_merge(dst, src)
        self.assertIs(out, dst)
        self.assertEqual(out, {"a": {"old": 1, "new": [1]}})
        out["a"]["new"].append(2)
        self.assertEqual(src, {"a": {"new": [1]}})


class SettingsValues(unittest.TestCase):
    def apply(self, op, settings=SETTINGS):
        return mirror.apply_settings_ops(json.loads(json.dumps(settings)), [op], "/cfg")

    def error(self, op, settings=SETTINGS):
        with self.assertRaises(mirror.ArmError) as caught:
            self.apply(op, settings)
        return str(caught.exception)

    def test_a_hook_change_with_no_target_is_an_error(self):
        op = {"op": "settings_sub_hook", "command_regex": "absent", "command": "x"}
        self.assertEqual(self.error(op), "settings_sub_hook: no hook matches 'absent'")

    def test_a_hook_removal_with_no_target_is_an_error(self):
        op = {"op": "settings_drop_hooks", "command_regex": "absent"}
        self.assertEqual(
            self.error(op), "settings_drop_hooks: no hook matches 'absent'"
        )
        # Settings with no hooks have no target.
        self.assertEqual(
            self.error(op, {}), "settings_drop_hooks: no hook matches 'absent'"
        )

    def test_a_plugin_that_the_settings_do_not_have_is_an_error(self):
        op = {"op": "plugin_disable", "names": ["zz@m"]}
        self.assertEqual(
            self.error(op), "plugin_disable: 'zz@m' is not in enabledPlugins"
        )
        self.assertEqual(
            self.error(op, {}), "plugin_disable: 'zz@m' is not in enabledPlugins"
        )

    def test_a_hook_change_replaces_each_hook_that_matches(self):
        op = {"op": "settings_sub_hook", "command_regex": "hooks/", "command": "true"}
        out = self.apply(op)
        commands = [h["command"] for h in out["hooks"]["SessionStart"][0]["hooks"]]
        self.assertEqual(commands, ["true", "true"])
        self.assertEqual(
            out["hooks"]["Stop"][0]["hooks"][0]["command"], "bash ~/x/stop.sh"
        )

    def test_the_config_path_goes_into_each_value(self):
        value = {"env": {"A": "{CONFIG}/a", "B": "x {CONFIG} y"}}
        out = self.apply({"op": "settings_merge", "value": value})
        self.assertEqual(out["env"]["A"], "/cfg/a")
        self.assertEqual(out["env"]["B"], "x /cfg y")
        self.assertEqual(out["env"]["OTHER"], "1")


class SectionSpan(unittest.TestCase):
    def test_a_section_with_only_its_heading_ends_at_the_next_line(self):
        text = "# A\n# B\ntext of b\n"
        self.assertEqual(mirror.section_span(text, "# A"), (0, 1))
        self.assertEqual(mirror.section_span(text, "# B"), (1, 4))

    def test_a_section_ends_at_the_memory_block(self):
        text = "# A\ntext\n<claude-mem-context>\nx\n</claude-mem-context>\n"
        self.assertEqual(mirror.section_span(text, "# A"), (0, 2))

    def test_only_a_heading_of_the_first_level_ends_a_section(self):
        text = "# A\n## Part\ntext\n#no space\n# B\n"
        self.assertEqual(mirror.section_span(text, "# A"), (0, 4))

    def test_spaces_around_the_heading_do_not_count(self):
        text = "intro\n  # A  \ntext\n"
        self.assertEqual(mirror.section_span(text, " # A "), (1, 4))

    def test_an_absent_heading_is_an_error(self):
        with self.assertRaises(mirror.ArmError) as caught:
            mirror.section_span("# A\n", "# B")
        self.assertEqual(str(caught.exception), "claude_md_section: no heading '# B'")


class MdValues(unittest.TestCase):
    def test_sub_replaces_each_match_by_default(self):
        out = md("a b a b a\n", op="claude_md_sub", pattern="a", repl="X")
        self.assertEqual(out, "X b X b X\n")

    def test_sub_with_a_count_replaces_only_that_number_of_matches(self):
        out = md("a b a b a\n", op="claude_md_sub", pattern="a", repl="X", count=2)
        self.assertEqual(out, "X b X b a\n")

    def test_sub_matches_at_the_start_and_the_end_of_a_line(self):
        out = md("a\nb\nc\n", op="claude_md_sub", pattern="^b$", repl="X")
        self.assertEqual(out, "a\nX\nc\n")

    def test_a_point_matches_a_line_end_only_with_dotall(self):
        text = "start\nmiddle\nend\n"
        op = {"op": "claude_md_sub", "pattern": "start.*end", "repl": "X"}
        self.assertEqual(md(text, **op, dotall=True), "X\n")
        with self.assertRaises(mirror.ArmError) as caught:
            md(text, **op)
        self.assertEqual(
            str(caught.exception), "claude_md_sub: no match for 'start.*end'"
        )

    def test_sub_that_need_not_match_keeps_the_text(self):
        op = {"op": "claude_md_sub", "pattern": "absent", "repl": "X"}
        self.assertEqual(md("a b\n", **op, must_match=False), "a b\n")


class DropBlock(unittest.TestCase):
    OP = {"op": "claude_md_drop_block", "start": "<m>", "end": "</m>"}  # noqa: RUF012

    def error(self, text):
        with self.assertRaises(mirror.ArmError) as caught:
            md(text, **self.OP)
        self.assertEqual(str(caught.exception), "claude_md_drop_block: no block '<m>'")

    def test_the_text_around_the_block_is_one_line_end_apart(self):
        text = "before\n\n<m>\nbody\n</m>\n\nafter\n"
        self.assertEqual(md(text, **self.OP), "before\nafter\n")

    def test_a_block_at_the_start_of_the_text(self):
        self.assertEqual(md("<m>\nbody\n</m>\nafter\n", **self.OP), "\nafter\n")

    def test_a_block_can_be_one_marker(self):
        op = {"op": "claude_md_drop_block", "start": "MARK", "end": "MARK"}
        self.assertEqual(md("a\nMARK\nb\n", **op), "a\nb\n")

    def test_no_start_marker_is_an_error(self):
        self.error("body\n</m>\nafter\n")

    def test_no_end_marker_is_an_error(self):
        self.error("x\n<m>\nbody\n")

    def test_an_end_marker_before_the_start_marker_is_an_error(self):
        self.error("</m>\nbody\n<m>\n")

    def test_no_marker_is_an_error(self):
        self.error("body\n")

    def test_a_block_that_need_not_match_keeps_the_text(self):
        for text in ("body\n</m>\nafter\n", "x\n<m>\nbody\n", "body\n"):
            self.assertEqual(md(text, **self.OP, must_match=False), text)


class Home(unittest.TestCase):
    """A temporary home folder with a small live setup."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.live = root / "home" / ".claude"
        self.memory = self.live / "projects" / "-home" / "memory"
        self.cache = root / "cache"
        self.repo = root / "repo"
        self.files = self.repo / "arms" / "files"
        for d in (self.live / "skills" / "alpha", self.memory, self.cache, self.files):
            d.mkdir(parents=True)
        (self.live / "settings.json").write_text(json.dumps(SETTINGS))
        (self.live / "CLAUDE.md").write_text(CLAUDE_MD)
        (self.live / ".credentials.json").write_text('{"secret": "do-not-copy"}')
        (self.memory / "MEMORY.md").write_text(INDEX)
        (self.memory / "a.md").write_text("fact a\n")
        (self.memory / "b.md").write_text("fact b\n")
        (self.files / "hook.sh").write_text(HOOK)
        self.user = root / "home" / ".claude.json"
        self.user.write_text(
            json.dumps(
                {
                    "mcpServers": {"zeta": {}, "browser": {}},
                    "projects": {"/x": {}},
                    "theme": "dark",
                }
            )
        )
        for name, value in (
            ("LIVE", self.live),
            ("LIVE_JSON", self.user),
            ("LIVE_MEMORY", self.memory),
            ("CACHE", self.cache),
            ("DATA", root / "data"),
            ("REPO", self.repo),
            ("ARMS", self.repo / "arms"),
        ):
            patch = mock.patch.object(paths, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def build(self, ops=(), base="live", **options):
        out = self.cache / "templates" / "t"
        arm = {"name": "t", "base": base, "ops": list(ops)}
        return out, mirror.build_template(arm, out, **options)

    def user_file(self, out):
        return json.loads((out / ".claude.json").read_text())


class UserFile(Home):
    def test_the_manifest_lists_the_mcp_servers_of_the_user_in_sequence(self):
        out, manifest = self.build()
        self.assertEqual(manifest["user_mcp_servers"], ["browser", "zeta"])
        self.assertEqual(manifest["mcp"], "safe")
        self.assertEqual(self.user_file(out), {"theme": "dark"})

    def test_a_user_file_with_no_mcp_servers(self):
        self.user.write_text(json.dumps({"theme": "dark"}))
        out, manifest = self.build()
        self.assertEqual(manifest["user_mcp_servers"], [])
        self.assertEqual(self.user_file(out), {"theme": "dark"})

    def test_no_user_file_gives_an_empty_user_file(self):
        self.user.unlink()
        out, manifest = self.build()
        self.assertEqual(manifest["user_mcp_servers"], [])
        self.assertEqual(self.user_file(out), {})

    def test_mcp_full_keeps_the_servers_of_a_live_base(self):
        out, manifest = self.build(mcp="full")
        self.assertEqual(
            self.user_file(out),
            {"mcpServers": {"zeta": {}, "browser": {}}, "theme": "dark"},
        )
        self.assertEqual(manifest["mcp"], "full")
        self.assertEqual(manifest["user_mcp_servers"], ["browser", "zeta"])

    def test_a_vanilla_base_has_no_servers_also_with_mcp_full(self):
        out, manifest = self.build(base="vanilla", mcp="full")
        self.assertEqual(self.user_file(out), {"theme": "dark"})
        self.assertEqual(manifest["user_mcp_servers"], ["browser", "zeta"])

    def test_a_vanilla_arm_with_an_op_that_does_nothing_is_an_error(self):
        env = {"op": "env", "value": {"A": "1"}}
        _out, manifest = self.build([env], base="vanilla")
        self.assertEqual(manifest["env"], {"A": "1"})
        with self.assertRaisesRegex(mirror.ArmError, "'vanilla'.*settings_merge"):
            self.build([env, {"op": "settings_merge", "value": {}}], base="vanilla")

    def test_only_the_owner_can_read_the_user_file(self):
        out, _manifest = self.build()
        self.assertEqual(mode(out / ".claude.json"), 0o600)

    def test_the_login_file_is_a_link_only_on_request(self):
        out, _manifest = self.build(link_credentials=True)
        link = out / ".credentials.json"
        self.assertTrue(link.is_symlink())
        self.assertEqual(os.readlink(link), str(self.live / ".credentials.json"))
        out, _manifest = self.build()
        self.assertFalse((out / ".credentials.json").exists())
        self.assertFalse((out / ".credentials.json").is_symlink())


class Manifest(Home):
    def test_the_manifest_file_has_the_manifest(self):
        ops = [{"op": "env", "value": {"A": "1"}}, {"op": "env", "value": {"B": "2"}}]
        out, manifest = self.build(ops)
        text = (out / "manifest.json").read_text()
        self.assertTrue(text.endswith("}\n"))
        self.assertEqual(json.loads(text), manifest)
        self.assertEqual(manifest["arm"], "t")
        self.assertEqual(manifest["base"], "live")
        self.assertEqual(manifest["ops"], ops)
        self.assertEqual(manifest["env"], {"A": "1", "B": "2"})

    def test_the_manifest_file_of_a_vanilla_base(self):
        out, manifest = self.build(base="vanilla")
        text = (out / "manifest.json").read_text()
        self.assertTrue(text.endswith("}\n"))
        self.assertEqual(json.loads(text), manifest)
        self.assertEqual(manifest["base"], "vanilla")
        self.assertEqual(manifest["path_env"], "/x/bin:/usr/bin")
        self.assertEqual((manifest["sha"], manifest["sizes"]), ({}, {}))

    def test_the_manifest_has_the_hash_and_the_size_of_the_files(self):
        (self.live / "CLAUDE.md").write_text("# Rules\n\nSize: 3 µm.\n")
        out, manifest = self.build()
        settings = (out / "settings.json").read_bytes()
        rules = (out / "CLAUDE.md").read_bytes()
        self.assertTrue(settings.endswith(b"}\n"))
        self.assertEqual(manifest["sha"]["settings"], mirror._sha(settings))
        self.assertEqual(manifest["sha"]["claude_md"], mirror._sha(rules))
        self.assertEqual(manifest["sizes"]["claude_md_bytes"], len(rules))
        self.assertEqual(len(rules), len("# Rules\n\nSize: 3 µm.\n") + 1)

    def test_a_live_setup_with_no_rules_file_gives_an_empty_rules_file(self):
        (self.live / "CLAUDE.md").unlink()
        out, manifest = self.build()
        self.assertEqual((out / "CLAUDE.md").read_text(), "")
        self.assertEqual(manifest["sizes"]["claude_md_bytes"], 0)

    def test_the_plugins_that_are_on(self):
        _out, manifest = self.build()
        self.assertEqual(manifest["sizes"]["plugins_on"], ["a@m", "b@m"])
        _out, manifest = self.build([{"op": "plugin_disable", "names": ["a@m"]}])
        self.assertEqual(manifest["sizes"]["plugins_on"], ["b@m"])

    def test_settings_with_no_plugin_list(self):
        (self.live / "settings.json").write_text(json.dumps({"env": {"X": "1"}}))
        out, manifest = self.build()
        self.assertEqual(manifest["sizes"]["plugins_on"], [])
        self.assertEqual(manifest["path_env"], "")
        self.assertEqual(
            json.loads((out / "settings.json").read_text()), {"env": {"X": "1"}}
        )


class Identity(Home):
    """Two jobs can use the same experiment only if each arm has the same identity."""

    def identity(self, ops=(), base="live") -> str:
        return self.build(ops, base)[1]["identity"]

    def test_the_same_arm_has_the_same_identity(self):
        self.assertEqual(self.identity(), self.identity())
        self.assertEqual(len(self.identity()), 16)
        self.assertNotEqual(self.identity(), self.identity(base="vanilla"))
        self.assertEqual(self.identity(base="vanilla"), self.identity(base="vanilla"))

    def test_a_change_of_an_op_changes_the_identity(self):
        ops = [{"op": "env", "value": {"A": "1"}}]
        other = [{"op": "env", "value": {"A": "2"}}]
        self.assertNotEqual(self.identity(ops), self.identity(other))
        self.assertNotEqual(self.identity(ops), self.identity())

    def test_the_sequence_of_the_keys_of_an_op_does_not_change_the_identity(self):
        one = {"op": "env", "value": {"A": "1"}}
        self.assertEqual(
            self.identity([one]), self.identity([dict(reversed(one.items()))])
        )

    def test_a_change_of_a_file_of_an_op_changes_the_identity(self):
        # The text of this file goes into no other hash of the manifest.
        source = self.live.parent / "arm-file.sh"
        ops = [{"op": "file", "rel": "x/a.sh", "from": str(source)}]
        source.write_text("one\n")
        first = self.identity(ops)
        source.write_text("two\n")
        self.assertNotEqual(self.identity(ops), first)
        source.write_text("one\n")
        self.assertEqual(self.identity(ops), first)

    def test_a_change_of_a_file_for_a_section_changes_the_identity(self):
        self.assertNotEqual(self.section("one"), self.section("two"))

    def section(self, text: str) -> str:
        source = self.live.parent / "section.md"
        source.write_text(text)
        arm = {"ops": [{"op": "claude_md_section", "file": str(source)}]}
        return mirror.arm_identity(arm, [])

    def test_a_change_of_a_live_text_changes_the_identity(self):
        memory = paths.LIVE_MEMORY
        memory.mkdir(parents=True, exist_ok=True)
        files = (
            (self.live / "CLAUDE.md", "# Rules\n\nOne.\n", "# Rules\n\nTwo.\n"),
            (self.live / "settings.json", '{"a": 1}', '{"a": 2}'),
            (memory / "MEMORY.md", "- [One](one.md)\n", "- [Two](two.md)\n"),
        )
        for file, one, two in files:
            with self.subTest(file=file.name):
                file.write_text(one)
                first = self.identity()
                file.write_text(two)
                self.assertNotEqual(self.identity(), first)

    def test_the_budget_of_the_skill_list_does_not_change_the_identity(self):
        # The program skill-budget writes this value again when the skills change.
        settings = self.live / "settings.json"
        name = "SLASH_COMMAND_TOOL_CHAR_BUDGET"
        for one, two in (
            ({}, {"env": {name: "9"}}),
            ({"env": {name: "9"}}, {"env": {name: "10"}}),
            ({"env": {"X": "1"}}, {"env": {"X": "1", name: "10"}}),
        ):
            with self.subTest(one=one, two=two):
                settings.write_text(json.dumps(one))
                first = self.identity()
                settings.write_text(json.dumps(two))
                out, manifest = self.build()
                self.assertEqual(manifest["identity"], first)
                # The session gets the value of the live setup.
                kept = json.loads((out / "settings.json").read_text())
                self.assertEqual(kept["env"][name], two["env"][name])
        settings.write_text(json.dumps({"env": {"X": "2", name: "10"}}))
        self.assertNotEqual(self.identity(), first)
        # An arm that sets the budget is a different arm.
        ops = [{"op": "settings_merge", "value": {"env": {name: n}}} for n in "12"]
        self.assertNotEqual(self.identity([ops[0]]), self.identity([ops[1]]))

    def test_settings_with_a_different_env_stay_as_they_are(self):
        for value in ({"env": {}}, {"env": None}, {"env": {"A": "1"}, "b": 2}):
            self.assertEqual(mirror.stable_settings(value), value)

    def test_the_block_of_the_memory_plugin_does_not_change_the_identity(self):
        rules = self.live / "CLAUDE.md"
        text = "# Rules\n\n<claude-mem-context>\n{}\n</claude-mem-context>\n"
        rules.write_text(text.format("block 1"))
        first = self.identity()
        rules.write_text(text.format("block 2\nwith two lines"))
        self.assertEqual(self.identity(), first)


class Folders(Home):
    def test_the_keybindings_file_is_a_copy(self):
        (self.live / "keybindings.json").write_text('{"bindings": []}')
        out, _manifest = self.build()
        made = out / "keybindings.json"
        self.assertTrue(made.is_file())
        self.assertFalse(made.is_symlink())
        self.assertEqual(made.read_text(), '{"bindings": []}')

    def test_no_keybindings_file_gives_no_copy(self):
        out, _manifest = self.build()
        self.assertFalse((out / "keybindings.json").exists())

    def test_the_plugins_folder_has_copies_of_the_lists_and_links_to_the_stores(self):
        plugins = self.live / "plugins"
        for d in ("cache", "marketplaces", "other"):
            (plugins / d).mkdir(parents=True)
        (plugins / "installed_plugins.json").write_text('{"version": 2}')
        (plugins / "known_marketplaces.json").write_text("{}")
        (plugins / "notes.txt").write_text("not a list")
        out, _manifest = self.build()
        made = out / "plugins"
        self.assertTrue(made.is_dir())
        self.assertFalse(made.is_symlink())
        self.assertEqual(
            sorted(p.name for p in made.iterdir()),
            [
                "cache",
                "installed_plugins.json",
                "known_marketplaces.json",
                "marketplaces",
            ],
        )
        for name in ("installed_plugins.json", "known_marketplaces.json"):
            self.assertFalse((made / name).is_symlink())
            self.assertEqual((made / name).read_text(), (plugins / name).read_text())
        for name in ("cache", "marketplaces"):
            self.assertEqual(os.readlink(made / name), str(plugins / name))

    def test_no_plugins_folder_gives_no_plugins_folder(self):
        out, _manifest = self.build()
        self.assertFalse((out / "plugins").exists())

    def test_the_link_folders_are_links_to_the_live_folders(self):
        for d in ("agents", "commands"):
            (self.live / d).mkdir()
        out, _manifest = self.build()
        for d in ("agents", "commands"):
            self.assertEqual(os.readlink(out / d), str(self.live / d))
        for d in ("hooks", "output-styles"):
            self.assertFalse((out / d).is_symlink())
        self.assertEqual(os.readlink(out / "skills"), str(self.live / "skills"))

    def test_the_template_has_the_other_instruction_files(self):
        (self.live / "rules").mkdir()
        (self.live / "TOOLS.md").write_text("Use rg.\n")
        out, _manifest = self.build()
        self.assertEqual(os.readlink(out / "rules"), str(self.live / "rules"))
        self.assertEqual((out / "TOOLS.md").read_text(), "Use rg.\n")

    def named(self, *commands, md="", ops=()):
        """Make the template of a setup with these hook commands. Give it and its warning."""
        hooks = [{"hooks": [{"type": "command", "command": c} for c in commands]}]
        settings = {"hooks": {"PreToolUse": hooks}}
        (self.live / "settings.json").write_text(json.dumps(settings))
        (self.live / "CLAUDE.md").write_text(md)
        err = io.StringIO()
        with (
            mock.patch.object(paths, "HOME", self.live.parent),
            contextlib.redirect_stderr(err),
        ):
            out, _manifest = self.build(ops)
        return out, err.getvalue()

    def test_a_folder_that_a_hook_or_an_import_names_is_a_link(self):
        for name in ("scripts/a.sh", "lib/b.py", "bin/c", "docs/d.md", "more/e.md"):
            f = self.live / name
            f.parent.mkdir()
            f.write_text("@../more/e.md\n")
        (self.live / "one.sh").write_text("x")
        (self.live / "unused").mkdir()
        out, warning = self.named(
            'bash ~/.claude/scripts/a.sh && "$HOME"/.claude/one.sh',
            f"python3 '{self.live}/lib/b.py'",
            "${CLAUDE_CONFIG_DIR}/bin/c ~/.claude/gone.sh",
            md="Read @docs/d.md. Mail a@b.de and ask @someone.\n",
        )
        self.assertEqual(warning, "")
        for name in ("scripts", "lib", "bin", "docs", "more", "one.sh"):
            self.assertEqual(os.readlink(out / name), str(self.live / name), name)
        self.assertFalse((out / "unused").exists())

    def test_an_arm_with_its_own_file_keeps_the_other_files_of_the_folder(self):
        scripts = self.live / "scripts"
        scripts.mkdir()
        for name in ("guard.sh", "one.sh"):
            (scripts / name).write_text("live")
        (self.files / "one.sh").write_text("arm")
        op = {"op": "file", "rel": "scripts/one.sh", "from": "arms/files/one.sh"}
        out, warning = self.named("bash ~/.claude/scripts/guard.sh", ops=[op])
        self.assertEqual(warning, "")
        self.assertEqual(
            os.readlink(out / "scripts" / "guard.sh"), str(scripts / "guard.sh")
        )
        self.assertEqual((out / "scripts" / "one.sh").read_text(), "arm")
        self.assertEqual((scripts / "one.sh").read_text(), "live")

    def test_private_state_is_not_in_the_template_and_gives_a_warning(self):
        (self.live / "sessions").mkdir()
        (self.live / "sessions" / "s.sh").write_text("x")
        out, warning = self.named(
            "cat ~/.claude/.credentials.json ~/.claude/projects/-home/memory/a.md",
            "bash ~/.claude/sessions/s.sh",
        )
        self.assertFalse((out / ".credentials.json").exists())
        self.assertFalse((out / "projects" / "-home").exists())
        self.assertFalse((out / "sessions").exists())
        for name in (
            ".credentials.json",
            "projects/-home/memory/a.md",
            "sessions/s.sh",
        ):
            self.assertIn(name, warning)

    def test_a_setup_with_no_settings_file_has_empty_settings(self):
        (self.live / "settings.json").unlink()
        for base in ("live", "vanilla"):
            out, manifest = self.build(base=base)
            self.assertEqual(json.loads((out / "settings.json").read_text()), {})
            self.assertEqual(manifest["path_env"], "")


class Memory(Home):
    def map_op(self, mapping, **keys):
        (self.files / "map.json").write_text(json.dumps(mapping))
        return {"op": "memory_index_map", "from": "arms/files/map.json", **keys}

    def index(self, out, project=paths.SB_PROJECT):
        return (out / "projects" / project / "memory" / "MEMORY.md").read_text()

    def test_a_map_that_changes_one_line_is_sufficient_by_default(self):
        out, manifest = self.build([self.map_op({"a.md": "- [A](a.md) short"})])
        self.assertEqual(manifest["sizes"]["memory_index_changed"], 1)
        self.assertEqual(self.index(out), "- [A](a.md) short\n- [B](b.md)\n")

    def test_a_map_that_changes_no_line_is_an_error(self):
        with self.assertRaises(mirror.ArmError) as caught:
            self.build([self.map_op({"old.md": "x"})])
        self.assertEqual(
            str(caught.exception),
            "memory_index_map: only 0 lines of the memory index are in the mapping",
        )

    def test_the_minimum_number_of_lines_is_met_at_the_exact_number(self):
        mapping = {"a.md": None, "b.md": "- [B](b.md) short"}
        out, manifest = self.build([self.map_op(mapping, min_lines=2)])
        self.assertEqual(manifest["sizes"]["memory_index_changed"], 2)
        self.assertEqual(self.index(out), "- [B](b.md) short\n")
        with self.assertRaises(mirror.ArmError) as caught:
            self.build([self.map_op(mapping, min_lines=3)])
        self.assertEqual(
            str(caught.exception),
            "memory_index_map: only 2 lines of the memory index are in the mapping",
        )

    def test_the_manifest_counts_the_memory_files_and_the_bytes_of_the_index(self):
        (self.memory / "notes.txt").write_text("not a memory\n")
        _out, manifest = self.build()
        self.assertEqual(manifest["sizes"]["memory_files"], 3)
        self.assertEqual(manifest["sizes"]["memory_index_bytes"], len(INDEX))
        self.assertNotIn("memory_index_changed", manifest["sizes"])

    def test_a_memory_folder_with_no_index_has_an_index_of_zero_bytes(self):
        (self.memory / "MEMORY.md").unlink()
        _out, manifest = self.build()
        self.assertEqual(manifest["sizes"]["memory_index_bytes"], 0)
        self.assertEqual(manifest["sizes"]["memory_files"], 2)

    def test_no_memory_gives_no_memory_folder_and_no_sizes(self):
        out, manifest = self.build(memory=False)
        self.assertFalse((out / "projects").exists())
        self.assertNotIn("memory_files", manifest["sizes"])
        self.assertNotIn("memory_index_bytes", manifest["sizes"])

    def test_the_memory_folder_is_a_copy_in_the_project_of_the_option(self):
        out, _manifest = self.build(project="-work")
        made = out / "projects" / "-work" / "memory"
        self.assertEqual(self.index(out, "-work"), INDEX)
        self.assertFalse(made.is_symlink())
        self.assertFalse((made / "a.md").is_symlink())
        self.assertEqual((made / "a.md").read_text(), "fact a\n")


class FileOp(Home):
    def test_a_file_gets_the_config_path_and_the_mode(self):
        ops = [
            {
                "op": "file",
                "rel": "arm-files/deep/hook.sh",
                "from": "arms/files/hook.sh",
                "mode": "755",
            },
            {
                "op": "file",
                "rel": "arm-files/deep/second.sh",
                "from": "arms/files/hook.sh",
            },
            {"op": "file", "rel": "top.txt", "from": "arms/files/hook.sh"},
        ]
        out, _manifest = self.build(ops, config_path="/cfg")
        first = out / "arm-files" / "deep" / "hook.sh"
        want = "#!/bin/sh\ncat /cfg/arm-files/text.md /cfg/x\n"
        self.assertEqual(first.read_text(), want)
        self.assertEqual(mode(first), 0o755)
        second = out / "arm-files" / "deep" / "second.sh"
        self.assertEqual(second.read_text(), want)
        self.assertEqual(mode(second), 0o644)
        self.assertEqual((out / "top.txt").read_text(), want)
        self.assertEqual(mode(out / "top.txt"), 0o644)
        # The file of the repository does not change.
        self.assertEqual((self.files / "hook.sh").read_text(), HOOK)

    def test_the_config_path_of_the_option_goes_into_the_settings(self):
        op = {
            "op": "settings_sub_hook",
            "command_regex": "first",
            "command": "bash {CONFIG}/arm-files/first.sh",
        }
        out, _manifest = self.build([op], config_path="/cfg")
        settings = json.loads((out / "settings.json").read_text())
        commands = [h["command"] for h in settings["hooks"]["SessionStart"][0]["hooks"]]
        self.assertEqual(
            commands, ["bash /cfg/arm-files/first.sh", "bash ~/.claude/hooks/second.sh"]
        )


if __name__ == "__main__":
    unittest.main()


class SafeRemove(unittest.TestCase):
    """A session can remove the permissions of its folders before the benchmark removes them."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.enterContext(mock.patch.object(paths, "CACHE", self.root / "cache"))
        self.run = self.root / "cache" / "runs" / "r0"
        self.run.mkdir(parents=True)

    def test_folders_with_no_permissions(self):
        inner = self.run / "work" / "a" / "b"
        inner.mkdir(parents=True)
        (inner / "f").write_text("x")
        for folder in (inner, inner.parent, self.run / "work", self.run):
            folder.chmod(0)
        mirror._safe_rmtree(self.run)
        self.assertFalse(self.run.exists())

    def test_a_link_does_not_change_a_folder_of_the_user(self):
        private = self.root / "private"
        private.mkdir(mode=0o500)
        locked = self.run / "locked"
        locked.mkdir()
        (self.run / "link").symlink_to(private)
        (locked / "link").symlink_to(private)
        locked.chmod(0)
        mirror._safe_rmtree(self.run)
        self.assertFalse(self.run.exists())
        self.assertEqual(mode(private), 0o500)

    def test_a_folder_that_stays_is_an_error(self):
        with (
            mock.patch.object(mirror.shutil, "rmtree", side_effect=OSError("no")),
            self.assertRaises(OSError),
        ):
            mirror._safe_rmtree(self.run)

    def test_a_folder_of_the_user_is_refused(self):
        with self.assertRaisesRegex(mirror.ArmError, "refuse to remove"):
            mirror._safe_rmtree(self.root)
