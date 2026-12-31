"""Tests for the exact values of the sandbox: links, modes, the router socket and the token limit."""

import json
import os
import stat
import unittest
from pathlib import Path
from unittest import mock

from setup_bench import sandbox
from tests.test_sandbox import SandboxCase, pairs

RUNTIME = f"/run/user/{os.getuid()}"
NOW = 1_000_000.0


def fake_path(present):
    """Give a stand-in for `Path` in the sandbox module. Only the paths in `present` exist."""

    def make(p):
        found = str(p) in present
        return mock.Mock(**{"is_dir.return_value": found, "exists.return_value": found})

    return make


class RunFolderValues(SandboxCase):
    def prepare(self):
        template = self.cache / "templates" / "exp" / "live"
        template.mkdir(parents=True)
        (template / "CLAUDE.md").write_text("rules\n")
        skills = self.live / "skills"
        (skills / "alpha").mkdir(parents=True)
        (skills / "alpha" / "SKILL.md").write_text("skill\n")
        (template / "skills").symlink_to(skills)
        sandbox.prepare_run(self.run_dir, template)
        return self.run_dir / "home"

    def test_a_link_of_the_template_stays_a_link(self):
        made = self.prepare() / ".claude" / "skills"
        self.assertTrue(made.is_symlink())
        self.assertEqual(os.readlink(made), str(self.live / "skills"))

    def test_the_program_folder_of_the_user_is_a_link(self):
        (self.home / ".local/bin").mkdir(parents=True)
        link = self.prepare() / ".local/bin"
        self.assertEqual(os.readlink(link), str(self.home / ".local/bin"))

    def test_no_program_folder_gives_no_link(self):
        link = self.prepare() / ".local/bin"
        self.assertFalse(link.exists())
        self.assertFalse(link.is_symlink())

    def test_the_recorder_is_a_copy_that_each_user_can_start_and_only_the_owner_can_change(
        self,
    ):
        self.prepare()
        shim = self.run_dir / "shims" / "_shim"
        self.assertEqual(stat.S_IMODE(shim.stat().st_mode), 0o755)
        source = Path(sandbox.__file__).with_name("shim.py")
        self.assertEqual(shim.read_bytes(), source.read_bytes())
        self.assertFalse(shim.is_symlink())

    def test_the_folders_of_the_run_home(self):
        home = self.prepare()
        for rel in (
            ".local/share",
            ".local/state/skill-router",
            ".cache",
            ".config/skill-router",
            ".setup-bench",
        ):
            self.assertTrue((home / rel).is_dir(), rel)
            self.assertFalse((home / rel).is_symlink(), rel)
        self.assertEqual((home / ".gitconfig").read_text(), sandbox.GITCONFIG)
        # The live setup has no router configuration, thus the run has none.
        self.assertFalse((home / ".config/skill-router/env").exists())


class Socket(SandboxCase):
    def cmd(self, sock, present):
        with (
            mock.patch.object(sandbox, "Path", fake_path(present)),
            mock.patch.object(sandbox, "router_env", return_value=("text", sock)),
        ):
            return sandbox.bwrap_cmd(self.run_dir, ["true"])

    def test_the_router_socket_in_the_runtime_folder_is_readable(self):
        sock = RUNTIME + "/skill-router/router.sock"
        cmd = self.cmd(sock, {RUNTIME, sock})
        self.assertIn((sock, sock), pairs(cmd, "--ro-bind"))
        # The mount of the socket comes after the mount that hides the runtime folder.
        self.assertGreater(cmd.index(sock), cmd.index(RUNTIME))

    def test_a_socket_that_does_not_exist_gets_no_mount(self):
        sock = RUNTIME + "/skill-router/router.sock"
        cmd = self.cmd(sock, {RUNTIME})
        self.assertNotIn(sock, cmd)
        self.assertIn((RUNTIME,), pairs(cmd, "--tmpfs"))

    def test_a_socket_outside_the_runtime_folder_gets_no_mount(self):
        sock = "/tmp/router.sock"
        cmd = self.cmd(sock, {RUNTIME, sock})
        self.assertNotIn(sock, cmd)
        self.assertIn((RUNTIME,), pairs(cmd, "--tmpfs"))

    def test_a_socket_in_a_folder_with_a_longer_name_gets_no_mount(self):
        sock = RUNTIME + "0/router.sock"
        cmd = self.cmd(sock, {RUNTIME, sock})
        self.assertNotIn(sock, cmd)

    def test_no_socket_in_the_configuration_gets_no_mount(self):
        cmd = self.cmd("", {RUNTIME})
        self.assertIn((RUNTIME,), pairs(cmd, "--tmpfs"))
        self.assertNotIn(("", ""), pairs(cmd, "--ro-bind"))

    def test_no_runtime_folder_gets_no_mount(self):
        sock = RUNTIME + "/skill-router/router.sock"
        cmd = self.cmd(sock, {sock})
        self.assertNotIn(RUNTIME, cmd)
        self.assertNotIn(sock, cmd)


class Shell(unittest.TestCase):
    def test_the_shell_is_zsh_if_the_computer_has_it(self):
        found = "/usr/bin/zsh"
        with mock.patch.object(sandbox.shutil, "which", return_value=found) as which:
            env = sandbox.base_env("")
        self.assertEqual(env["SHELL"], "/usr/bin/zsh")
        which.assert_called_once_with("zsh")

    def test_the_shell_is_sh_if_the_computer_has_no_zsh(self):
        with mock.patch.object(sandbox.shutil, "which", return_value=None):
            self.assertEqual(sandbox.base_env("")["SHELL"], "/bin/sh")


class TokenLimit(SandboxCase):
    def read(self, oauth):
        login = {"claudeAiOauth": {"accessToken": "tok", **oauth}}
        (self.live / ".credentials.json").write_text(json.dumps(login))
        with (
            mock.patch.object(sandbox.time, "time", return_value=NOW),
            mock.patch.object(sandbox.time, "sleep") as sleep,
        ):
            token = sandbox.read_token()
        return token, sleep.call_count

    def test_a_token_with_more_than_120_seconds_is_used_at_once(self):
        self.assertEqual(self.read({"expiresAt": (NOW + 121) * 1000}), ("tok", 0))

    def test_a_token_with_exactly_120_seconds_waits_for_a_new_token(self):
        self.assertEqual(self.read({"expiresAt": (NOW + 120) * 1000}), ("tok", 6))

    def test_a_token_with_no_end_time_waits_for_a_new_token(self):
        self.assertEqual(self.read({}), ("tok", 6))
        self.assertEqual(self.read({"expiresAt": None}), ("tok", 6))


if __name__ == "__main__":
    unittest.main()
