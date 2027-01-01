"""Tests for the copy of the live setup that an arm gets."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from setup_bench import mirror, paths

CLAUDE_MD = """# Rules

Line one.

# Showing long output

Old text of the section.

<claude-mem-context>
activity of this day
</claude-mem-context>
"""

SETTINGS = {
    "env": {"PATH": "/x/bin:/usr/bin", "OTHER": "1"},
    "enabledPlugins": {"a@m": True, "b@m": True},
    "hooks": {
        "SessionStart": [
            {
                "hooks": [
                    {"type": "command", "command": "bash ~/.claude/hooks/first.sh"},
                    {"type": "command", "command": "bash ~/.claude/hooks/second.sh"},
                ]
            }
        ],
        "Stop": [{"hooks": [{"type": "command", "command": "bash ~/x/stop.sh"}]}],
    },
}


class MdOps(unittest.TestCase):
    def test_insert_before_a_marker_and_at_the_end(self):
        op = {"op": "claude_md_insert", "text": "New line.", "before": "# Showing"}
        out = mirror.apply_md_ops(CLAUDE_MD, [op])
        self.assertLess(out.index("New line."), out.index("# Showing long output"))
        end = mirror.apply_md_ops(
            CLAUDE_MD, [{"op": "claude_md_insert", "text": "Last."}]
        )
        self.assertTrue(end.rstrip().endswith("Last."))

    def test_sub_must_match(self):
        out = mirror.apply_md_ops(
            CLAUDE_MD, [{"op": "claude_md_sub", "pattern": "Line one\\.", "repl": "X"}]
        )
        self.assertIn("X", out)
        with self.assertRaises(mirror.ArmError):
            mirror.apply_md_ops(
                CLAUDE_MD, [{"op": "claude_md_sub", "pattern": "absent", "repl": ""}]
            )

    def test_drop_block(self):
        op = {
            "op": "claude_md_drop_block",
            "start": "<claude-mem-context>",
            "end": "</claude-mem-context>",
        }
        out = mirror.apply_md_ops(CLAUDE_MD, [op])
        self.assertNotIn("activity of this day", out)
        self.assertIn("Old text of the section.", out)

    def test_section(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "new.md").write_text("# Showing long output\n\nShort text.\n")
            op = {
                "op": "claude_md_section",
                "heading": "# Showing long output",
                "file": "new.md",
            }
            with mock.patch.object(paths, "REPO", Path(tmp)):
                out = mirror.apply_md_ops(CLAUDE_MD, [op])
        self.assertIn("Short text.", out)
        self.assertNotIn("Old text of the section.", out)
        self.assertIn("<claude-mem-context>", out)
        self.assertIn("Line one.", out)


class SettingsOps(unittest.TestCase):
    def apply(self, ops):
        return mirror.apply_settings_ops(json.loads(json.dumps(SETTINGS)), ops, "/cfg")

    def test_drop_hooks(self):
        out = self.apply([{"op": "settings_drop_hooks", "command_regex": "second"}])
        commands = [h["command"] for h in out["hooks"]["SessionStart"][0]["hooks"]]
        self.assertEqual(commands, ["bash ~/.claude/hooks/first.sh"])
        self.assertEqual(len(out["hooks"]["Stop"]), 1)

    def test_drop_all_hooks_removes_the_empty_groups(self):
        out = self.apply([{"op": "settings_drop_hooks", "command_regex": "."}])
        self.assertEqual(out["hooks"], {"SessionStart": [], "Stop": []})

    def test_an_op_with_no_target_is_an_error(self):
        with self.assertRaises(mirror.ArmError):
            self.apply([{"op": "settings_drop_hooks", "command_regex": "absent"}])
        with self.assertRaises(mirror.ArmError):
            self.apply([{"op": "plugin_disable", "names": ["zz@m"]}])

    def test_sub_hook_and_config_path(self):
        op = {
            "op": "settings_sub_hook",
            "command_regex": "first",
            "command": "bash {CONFIG}/arm-files/first.sh",
        }
        out = self.apply([op])
        commands = [h["command"] for h in out["hooks"]["SessionStart"][0]["hooks"]]
        self.assertEqual(commands[0], "bash /cfg/arm-files/first.sh")

    def test_merge_and_plugin_disable(self):
        out = self.apply(
            [
                {"op": "settings_merge", "value": {"env": {"NEW": "2"}}},
                {"op": "plugin_disable", "names": ["b@m"]},
            ]
        )
        self.assertEqual(out["env"]["NEW"], "2")
        self.assertEqual(out["env"]["OTHER"], "1")
        self.assertEqual(out["enabledPlugins"], {"a@m": True, "b@m": False})


class Template(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.live = root / "home" / ".claude"
        self.memory = self.live / "projects" / "-home" / "memory"
        self.cache = root / "cache"
        self.repo = root / "repo"
        for d in (
            self.live / "skills" / "alpha",
            self.live / "skills" / "beta",
            self.live / "agents",
            self.live / "hooks",
            self.memory,
            self.cache,
            self.repo / "arms" / "files",
        ):
            d.mkdir(parents=True)
        (self.live / "settings.json").write_text(json.dumps(SETTINGS))
        (self.live / "CLAUDE.md").write_text(CLAUDE_MD)
        (self.live / ".credentials.json").write_text('{"secret": "do-not-copy"}')
        (self.memory / "MEMORY.md").write_text("- [A](a.md)\n")
        (self.memory / "a.md").write_text("fact\n")
        (self.repo / "arms" / "files" / "index.md").write_text("- short\n")
        user = root / "home" / ".claude.json"
        user.write_text(
            json.dumps({"mcpServers": {"browser": {}}, "projects": {"/x": {}}})
        )
        for name, value in (
            ("LIVE", self.live),
            ("LIVE_JSON", user),
            ("LIVE_MEMORY", self.memory),
            ("CACHE", self.cache),
            ("DATA", root / "data"),
            ("REPO", self.repo),
            ("ARMS", self.repo / "arms"),
        ):
            patch = mock.patch.object(paths, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def build(self, ops=(), base="live", **kw):
        out = self.cache / "templates" / "t"
        arm = {"name": "t", "base": base, "ops": list(ops)}
        return out, mirror.build_template(arm, out, **kw)

    def test_live_copy(self):
        out, manifest = self.build()
        settings = json.loads((out / "settings.json").read_text())
        self.assertNotIn("PATH", settings["env"])
        self.assertEqual(manifest["path_env"], "/x/bin:/usr/bin")
        self.assertEqual((out / "CLAUDE.md").read_text(), CLAUDE_MD)
        self.assertTrue((out / "skills").is_symlink())
        self.assertTrue((out / "agents").is_symlink())
        memory = out / "projects" / paths.SB_PROJECT / "memory"
        self.assertEqual((memory / "MEMORY.md").read_text(), "- [A](a.md)\n")
        user = json.loads((out / ".claude.json").read_text())
        self.assertNotIn("mcpServers", user)
        self.assertNotIn("projects", user)
        # The login file of the live setup must not be in a template.
        self.assertFalse((out / ".credentials.json").exists())

    def test_the_live_setup_does_not_change(self):
        before = {
            p: p.read_bytes() for p in sorted(self.live.rglob("*")) if p.is_file()
        }
        self.build(
            [
                {"op": "claude_md_insert", "text": "New."},
                {"op": "skills_hide", "names": ["alpha"]},
                {
                    "op": "memory_file",
                    "rel": "MEMORY.md",
                    "from": "arms/files/index.md",
                },
                {"op": "settings_drop_hooks", "command_regex": "second"},
            ]
        )
        after = {p: p.read_bytes() for p in sorted(self.live.rglob("*")) if p.is_file()}
        self.assertEqual(before, after)

    def test_vanilla(self):
        out, _manifest = self.build(base="vanilla")
        self.assertEqual((out / "settings.json").read_text(), "{}\n")
        self.assertFalse((out / "CLAUDE.md").exists())
        self.assertFalse((out / "skills").exists())

    def test_skills_hide(self):
        out, manifest = self.build([{"op": "skills_hide", "names": ["alpha"]}])
        self.assertEqual(sorted(p.name for p in (out / "skills").iterdir()), ["beta"])
        self.assertEqual(manifest["sizes"]["skills"], 1)
        out, manifest = self.build([{"op": "skills_hide", "names": ["*"]}])
        self.assertEqual(list((out / "skills").iterdir()), [])
        with self.assertRaises(mirror.ArmError):
            self.build([{"op": "skills_hide", "names": ["absent"]}])

    def test_a_hidden_skill_stays_hidden_when_a_hook_names_a_skill(self):
        (self.live / "CLAUDE.md").write_text("@skills/beta/SKILL.md\n")
        (self.live / "skills" / "beta" / "SKILL.md").write_text("b")
        out, _m = self.build([{"op": "skills_hide", "names": ["alpha"]}])
        self.assertEqual([p.name for p in (out / "skills").iterdir()], ["beta"])

    def test_unlink_and_memory_ops(self):
        out, _m = self.build(
            [{"op": "unlink", "names": ["agents"]}, {"op": "memory_off"}]
        )
        self.assertFalse((out / "agents").exists())
        self.assertTrue((out / "hooks").is_symlink())
        self.assertFalse((out / "projects").exists())
        out, manifest = self.build(
            [{"op": "memory_file", "rel": "MEMORY.md", "from": "arms/files/index.md"}]
        )
        memory = out / "projects" / paths.SB_PROJECT / "memory"
        self.assertEqual((memory / "MEMORY.md").read_text(), "- short\n")
        self.assertEqual((memory / "a.md").read_text(), "fact\n")
        self.assertEqual(manifest["sizes"]["memory_index_bytes"], 8)
        with self.assertRaises(mirror.ArmError):
            self.build([{"op": "unlink", "names": ["plugins"]}])

    def test_a_file_op_cannot_write_to_the_live_setup(self):
        # The skills folder of a template is a link to the live folder. A file op with a
        # path in that folder must not make a file in the live setup.
        (self.repo / "arms" / "files" / "skill.md").write_text("new skill\n")
        op = {
            "op": "file",
            "rel": "skills/gamma/SKILL.md",
            "from": "arms/files/skill.md",
        }
        with self.assertRaises(mirror.ArmError) as err:
            self.build([op])
        self.assertIn("skills/gamma/SKILL.md", str(err.exception))
        self.assertFalse((self.live / "skills" / "gamma").exists())

    def test_a_file_op_can_add_a_skill_when_the_template_has_its_own_skills_folder(
        self,
    ):
        (self.repo / "arms" / "files" / "skill.md").write_text("skill in {CONFIG}\n")
        ops = [
            {"op": "skills_hide", "names": ["alpha"]},
            {
                "op": "file",
                "rel": "skills/gamma/SKILL.md",
                "from": "arms/files/skill.md",
            },
        ]
        out, _m = self.build(ops, config_path="/cfg")
        new = out / "skills" / "gamma" / "SKILL.md"
        self.assertEqual(new.read_text(), "skill in /cfg\n")
        self.assertFalse((self.live / "skills" / "gamma").exists())

    def test_a_file_op_cannot_go_out_of_the_template(self):
        (self.repo / "arms" / "files" / "x.txt").write_text("x\n")
        for rel in ("../escape.txt", "arm-files/../../escape.txt", "."):
            op = {"op": "file", "rel": rel, "from": "arms/files/x.txt"}
            with self.assertRaises(mirror.ArmError, msg=rel):
                self.build([op])
        self.assertFalse((self.cache / "templates" / "escape.txt").exists())

    def test_a_memory_file_op_cannot_go_out_of_the_memory_folder(self):
        op = {
            "op": "memory_file",
            "rel": "../../../CLAUDE.md",
            "from": "arms/files/index.md",
        }
        with self.assertRaises(mirror.ArmError) as err:
            self.build([op])
        self.assertIn("memory folder", str(err.exception))
        out = self.cache / "templates" / "t"
        self.assertEqual((out / "CLAUDE.md").read_text(), CLAUDE_MD)

    def test_a_memory_file_op_with_a_hash_refuses_a_live_file_that_changed(self):
        op = {"op": "memory_file", "rel": "MEMORY.md", "from": "arms/files/index.md"}
        good = mirror.text_sha((self.memory / "MEMORY.md").read_text())
        out, manifest = self.build([{**op, "expect_sha": good}])
        memory = out / "projects" / paths.SB_PROJECT / "memory"
        self.assertEqual((memory / "MEMORY.md").read_text(), "- short\n")
        self.assertEqual(manifest["sha"]["memory_index"], mirror.text_sha("- short\n"))
        with self.assertRaises(mirror.ArmError) as err:
            self.build([{**op, "expect_sha": "0" * 16}])
        self.assertIn("MEMORY.md", str(err.exception))
        self.assertIn("different", str(err.exception))
        # A file that the live memory does not have cannot have the expected text.
        with self.assertRaises(mirror.ArmError):
            self.build([{**op, "rel": "absent.md", "expect_sha": good}])

    def test_the_manifest_has_the_hash_of_the_live_memory_index(self):
        _out, manifest = self.build()
        live = (self.memory / "MEMORY.md").read_text()
        self.assertEqual(manifest["sha"]["memory_index"], mirror.text_sha(live))
        self.assertEqual(manifest["sha"]["claude_md"], mirror.text_sha(CLAUDE_MD))

    def test_a_claude_md_file_op_gives_the_template_the_text_of_the_file(self):
        (self.repo / "arms" / "files" / "all.md").write_text("# New\n\nOnly this.\n")
        op = {
            "op": "claude_md_file",
            "from": "arms/files/all.md",
            "expect_sha": mirror.text_sha(CLAUDE_MD),
        }
        out, manifest = self.build([op])
        self.assertEqual((out / "CLAUDE.md").read_text(), "# New\n\nOnly this.\n")
        self.assertEqual(manifest["sizes"]["claude_md_bytes"], 18)
        self.assertEqual((self.live / "CLAUDE.md").read_text(), CLAUDE_MD)

    def test_refuses_to_remove_a_folder_outside_its_roots(self):
        with tempfile.TemporaryDirectory() as other:
            target = Path(other) / "keep"
            target.mkdir()
            with self.assertRaises(mirror.ArmError):
                mirror.build_template(
                    {"name": "t", "base": "vanilla", "ops": []}, target
                )
            self.assertTrue(target.is_dir())

    def test_load_arm(self):
        (self.repo / "arms" / "x.json").write_text(
            json.dumps({"ops": [{"op": "memory_off"}]})
        )
        arm = mirror.load_arm("x")
        self.assertEqual((arm["name"], arm["base"]), ("x", "live"))
        (self.repo / "arms" / "bad.json").write_text(
            json.dumps({"ops": [{"op": "zz"}]})
        )
        with self.assertRaises(mirror.ArmError):
            mirror.load_arm("bad")
        with self.assertRaises(mirror.ArmError):
            mirror.load_arm("absent")
        (self.repo / "arms" / "text.json").write_text("{bad")
        with self.assertRaisesRegex(mirror.ArmError, "text.json: "):
            mirror.load_arm("text")

    def test_a_group_arm_has_the_ops_of_its_members_in_sequence(self):
        arms = self.repo / "arms"
        (arms / "one.json").write_text(json.dumps({"ops": [{"op": "memory_off"}]}))
        (arms / "two.json").write_text(
            json.dumps({"ops": [{"op": "unlink", "names": ["agents"]}]})
        )
        (arms / "group.json").write_text(json.dumps({"members": ["two", "one"]}))
        arm = mirror.load_arm("group")
        self.assertEqual([op["op"] for op in arm["ops"]], ["unlink", "memory_off"])
        self.assertEqual(arm["members"], ["two", "one"])
        out, _m = mirror.build_template(arm, self.cache / "templates" / "g"), None
        self.assertFalse((self.cache / "templates" / "g" / "agents").exists())
        self.assertFalse((self.cache / "templates" / "g" / "projects").exists())
        self.assertEqual(out["arm"], "group")

    def test_a_group_arm_refuses_its_own_ops_and_bad_members(self):
        arms = self.repo / "arms"
        (arms / "one.json").write_text(json.dumps({"ops": [{"op": "memory_off"}]}))
        for name, body in (
            ("own", {"members": ["one"], "ops": [{"op": "memory_off"}]}),
            ("base", {"members": ["live"]}),
            ("self", {"members": ["self"]}),
            ("gone", {"members": ["absent"]}),
        ):
            (arms / f"{name}.json").write_text(json.dumps(body))
            with self.assertRaises(mirror.ArmError, msg=name):
                mirror.load_arm(name)

    def test_the_memory_index_map_changes_only_the_lines_that_it_names(self):
        (self.memory / "MEMORY.md").write_text(
            "- [A](a.md) — a long text about a\n"
            "- [B](b.md) — a rule that CLAUDE.md has also\n"
            "- [New](new.md) — a memory that is newer than the map\n"
        )
        (self.repo / "arms" / "files" / "map.json").write_text(
            json.dumps({"a.md": "- [A](a.md) — short", "b.md": None, "old.md": "x"})
        )
        op = {"op": "memory_index_map", "from": "arms/files/map.json"}
        out, manifest = self.build([op])
        index = (
            out / "projects" / paths.SB_PROJECT / "memory" / "MEMORY.md"
        ).read_text()
        self.assertEqual(
            index,
            "- [A](a.md) — short\n- [New](new.md) — a memory that is newer than the map\n",
        )
        self.assertEqual(manifest["sizes"]["memory_index_changed"], 2)
        # The live index does not change.
        self.assertIn("a long text about a", (self.memory / "MEMORY.md").read_text())
        with self.assertRaises(mirror.ArmError):
            self.build([{**op, "min_lines": 3}])


class SectionGuard(unittest.TestCase):
    HEADING = "# Showing long output"

    def apply(self, sha):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "new.md").write_text(self.HEADING + "\n\nShort text.\n")
            op = {
                "op": "claude_md_section",
                "heading": self.HEADING,
                "file": "new.md",
                "expect_sha": sha,
            }
            with mock.patch.object(paths, "REPO", Path(tmp)):
                return mirror.apply_md_ops(CLAUDE_MD, [op])

    def test_the_hash_of_a_section_ignores_empty_lines_at_its_end(self):
        sha = mirror.section_sha(CLAUDE_MD, self.HEADING)
        more = CLAUDE_MD.replace("section.\n\n<claude", "section.\n\n\n\n<claude")
        self.assertEqual(mirror.section_sha(more, self.HEADING), sha)
        other = CLAUDE_MD.replace("Old text", "New text")
        self.assertNotEqual(mirror.section_sha(other, self.HEADING), sha)
        # A different section does not change the hash of this section.
        first = CLAUDE_MD.replace("Line one.", "Line two.")
        self.assertEqual(mirror.section_sha(first, self.HEADING), sha)

    def test_a_section_with_the_expected_text_gets_the_new_text(self):
        out = self.apply(mirror.section_sha(CLAUDE_MD, self.HEADING))
        self.assertIn("Short text.", out)
        self.assertNotIn("Old text of the section.", out)

    def test_a_section_that_changed_in_the_live_setup_is_an_error(self):
        with self.assertRaises(mirror.ArmError) as err:
            self.apply("0" * 16)
        self.assertIn("different", str(err.exception))

    def test_the_last_section_ends_at_the_end_of_the_file(self):
        text = "# One\n\na\n\n# Two\n\nb\n"
        self.assertEqual(mirror.section_span(text, "# Two"), (4, 8))
        self.assertEqual(mirror.section_span(text, "# One"), (0, 4))
        with self.assertRaises(mirror.ArmError):
            mirror.section_span(text, "# Three")


class FileGuard(unittest.TestCase):
    NEW = "# New rules\n\nOnly this.\n"

    def apply(self, op, text=CLAUDE_MD, before=()):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "new.md").write_text(self.NEW)
            ops = [*before, {"op": "claude_md_file", "from": "new.md", **op}]
            with mock.patch.object(paths, "REPO", Path(tmp)):
                return mirror.apply_md_ops(text, ops)

    def test_the_file_takes_the_place_of_the_complete_text(self):
        out = self.apply({"expect_sha": mirror.text_sha(CLAUDE_MD)})
        self.assertEqual(out, self.NEW)

    def test_a_live_text_that_changed_is_an_error(self):
        sha = mirror.text_sha(CLAUDE_MD)
        with self.assertRaises(mirror.ArmError) as err:
            self.apply({"expect_sha": sha}, text=CLAUDE_MD + "One more rule.\n")
        self.assertIn("different", str(err.exception))
        self.assertIn(sha, str(err.exception))

    def test_an_op_with_no_hash_is_an_error(self):
        with self.assertRaises(mirror.ArmError):
            self.apply({})

    def test_an_op_before_it_that_changes_the_text_is_an_error(self):
        # The file has the complete text, thus a change before it has no effect. The hash
        # shows this fault of the arm file.
        insert = {"op": "claude_md_insert", "text": "A line that the file removes."}
        with self.assertRaises(mirror.ArmError):
            self.apply({"expect_sha": mirror.text_sha(CLAUDE_MD)}, before=[insert])

    def test_the_hash_of_a_text_has_16_characters_and_changes_with_the_text(self):
        sha = mirror.text_sha(CLAUDE_MD)
        self.assertEqual(len(sha), 16)
        self.assertNotEqual(mirror.text_sha(CLAUDE_MD + " "), sha)
        self.assertEqual(mirror.text_sha("abc"), "ba7816bf8f01cfea")


if __name__ == "__main__":
    unittest.main()
