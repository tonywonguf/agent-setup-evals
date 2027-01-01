"""Tests for the sandbox: what a session can read, its environment and the login token."""

import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from setup_bench import paths, sandbox


class SandboxCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.home = self.root / "home"
        self.live = self.home / ".claude"
        self.data = self.home / ".local/share/setup-bench"
        self.cache = self.home / ".cache/setup-bench"
        self.repo = self.home / ".treehouse/setup-bench-1/1/setup-bench"
        for folder in (self.live, self.data, self.cache, self.repo):
            folder.mkdir(parents=True)
        for name, value in (
            ("HOME", self.home),
            ("LIVE", self.live),
            ("DATA", self.data),
            ("CACHE", self.cache),
            ("REPO", self.repo),
        ):
            patch = mock.patch.object(paths, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.run_dir = self.cache / "runs" / "exp" / "task.live.r0"


def pairs(cmd: list, flag: str) -> list:
    """Give the arguments of each `flag` in a bwrap command line."""
    count = 1 if flag == "--tmpfs" else 2
    return [
        tuple(cmd[i + 1 : i + 1 + count]) for i, word in enumerate(cmd) if word == flag
    ]


class Command(SandboxCase):
    def cmd(self, **kw) -> list:
        return sandbox.bwrap_cmd(self.run_dir, ["true"], **kw)

    def test_the_file_system_is_read_only_and_the_run_folders_are_the_only_writable_parts(
        self,
    ):
        cmd = self.cmd()
        self.assertEqual(cmd[:4], ["bwrap", "--ro-bind", "/", "/"])
        run = self.run_dir.resolve()
        self.assertEqual(
            pairs(cmd, "--bind"),
            [
                (str(run / "tmp"), "/tmp"),
                (str(run / "home"), "/tmp/sb/home"),
                (str(run / "work"), "/tmp/sb/work"),
            ],
        )
        # The recorder programs are read-only, so a session cannot change them.
        self.assertIn((str(run / "shims"), "/tmp/sb/shims"), pairs(cmd, "--ro-bind"))
        for flag in (
            "--unshare-pid",
            "--unshare-ipc",
            "--die-with-parent",
            "--new-session",
        ):
            self.assertIn(flag, cmd)
        self.assertEqual(cmd[-4:], ["--chdir", "/tmp/sb/work", "--", "true"])
        self.assertEqual(self.cmd(cwd="/tmp/sb/home")[-3], "/tmp/sb/home")

    def test_each_folder_with_secrets_that_exists_is_hidden(self):
        for rel in sandbox.MASK_DIRS:
            (self.home / rel).mkdir(parents=True, exist_ok=True)
        hidden = {p[0] for p in pairs(self.cmd(), "--tmpfs")}
        for rel in sandbox.MASK_DIRS:
            self.assertIn(str(self.home / rel), hidden, rel)
        # These names are the minimum. A person can add names, but not remove these.
        for rel in (
            ".ssh",
            ".gnupg",
            ".aws",
            ".config/gh",
            ".claude/projects",
            ".task",
        ):
            self.assertIn(rel, sandbox.MASK_DIRS)

    def test_the_mount_of_a_link_is_at_its_target(self):
        # bwrap cannot make a mount at an absolute link.
        ssh = self.home / "dotfiles" / "ssh"
        ssh.mkdir(parents=True)
        (self.home / ".ssh").symlink_to(ssh)
        netrc = self.home / "dotfiles" / "netrc"
        netrc.write_text("x")
        (self.home / ".netrc").symlink_to(netrc)
        cmd = self.cmd()
        self.assertIn((str(ssh.resolve()),), pairs(cmd, "--tmpfs"))
        self.assertIn(("/dev/null", str(netrc.resolve())), pairs(cmd, "--ro-bind"))
        self.assertNotIn(str(self.home / ".ssh"), cmd)

    def test_a_home_folder_that_is_a_link_hides_the_data_of_the_benchmark(self):
        link = self.root / "link"
        link.symlink_to(self.home)
        with mock.patch.object(paths, "HOME", link):
            hidden = {p[0] for p in pairs(self.cmd(), "--tmpfs")}
        for folder in (self.data, self.cache, self.repo):
            self.assertIn(str(folder.resolve()), hidden)

    def test_a_folder_that_does_not_exist_gets_no_mount(self):
        hidden = {p[0] for p in pairs(self.cmd(), "--tmpfs")}
        self.assertNotIn(str(self.home / ".ssh"), hidden)
        # A file with the name of a secret folder is not a folder.
        (self.home / ".aws").write_text("x")
        hidden = {p[0] for p in pairs(self.cmd(), "--tmpfs")}
        self.assertNotIn(str(self.home / ".aws"), hidden)

    def test_each_file_with_secrets_that_exists_is_not_readable_in_the_sandbox(self):
        (self.live / ".credentials.json").write_text("{}")
        (self.home / ".netrc").write_text("x")
        binds = pairs(self.cmd(), "--ro-bind")
        self.assertIn(("/dev/null", str(self.live / ".credentials.json")), binds)
        self.assertIn(("/dev/null", str(self.home / ".netrc")), binds)
        self.assertNotIn(("/dev/null", str(self.home / ".npmrc")), binds)
        for rel in (".claude/.credentials.json", ".claude.json", ".netrc"):
            self.assertIn(rel, sandbox.MASK_FILES)

    def test_the_copies_of_the_user_file_are_not_readable_in_the_sandbox(self):
        names = (".claude.json", ".claude.json.backup", ".claude.json.tmp.1.2")
        for name in names:
            (self.home / name).write_text("x")
        (self.live / "backups").mkdir()
        binds = pairs(self.cmd(), "--ro-bind")
        for name in names:
            self.assertEqual(binds.count(("/dev/null", str(self.home / name))), 1)
        hidden = {p[0] for p in pairs(self.cmd(), "--tmpfs")}
        self.assertIn(str(self.live / "backups"), hidden)

    def test_a_temporary_copy_that_is_gone_gets_no_mount(self):
        copy = self.home / ".claude.json.tmp.1.2"
        copy.write_text("x")
        with mock.patch.object(sandbox.time, "sleep", lambda _s: copy.unlink()):
            binds = pairs(self.cmd(), "--ro-bind")
        self.assertNotIn(("/dev/null", str(copy)), binds)

    def test_the_data_of_the_benchmark_is_hidden(self):
        hidden = {p[0] for p in pairs(self.cmd(), "--tmpfs")}
        for folder in (self.data, self.cache, self.repo):
            self.assertIn(str(folder.resolve()), hidden)

    def test_a_folder_outside_the_home_folder_is_not_hidden(self):
        outside = self.root / "repo"
        outside.mkdir()
        with mock.patch.object(paths, "REPO", outside):
            hidden = {p[0] for p in pairs(self.cmd(), "--tmpfs")}
        self.assertNotIn(str(outside.resolve()), hidden)
        # A folder with a name that only starts with the name of the home folder is outside.
        twin = Path(str(self.home) + "-twin")
        twin.mkdir()
        with mock.patch.object(paths, "REPO", twin):
            hidden = {p[0] for p in pairs(self.cmd(), "--tmpfs")}
        self.assertNotIn(str(twin.resolve()), hidden)

    def test_other_copies_of_the_repository_are_hidden(self):
        main = self.home / "github" / "setup-bench"
        other = self.home / ".treehouse" / "setup-bench-2"
        not_a_copy = self.home / ".treehouse" / "skill-router-1"
        for folder in (main, other, not_a_copy):
            folder.mkdir(parents=True)
        hidden = {p[0] for p in pairs(self.cmd(), "--tmpfs")}
        self.assertIn(str(main), hidden)
        self.assertIn(str(other), hidden)
        self.assertIn(str(self.home / ".treehouse" / "setup-bench-1"), hidden)
        self.assertNotIn(str(not_a_copy), hidden)

    def test_the_runtime_folder_is_hidden(self):
        runtime = f"/run/user/{os.getuid()}"
        if not Path(runtime).is_dir():
            self.skipTest("this computer has no runtime folder")
        self.assertIn((runtime,), pairs(self.cmd(), "--tmpfs"))

    def test_the_binds_of_the_caller_come_after_the_hidden_folders(self):
        (self.home / ".ssh").mkdir()
        cmd = self.cmd(binds=[("/usr/share/doc", "/tmp/sb/fixtures/doc")])
        at = cmd.index("/tmp/sb/fixtures/doc")
        self.assertEqual(cmd[at - 2 : at], ["--ro-bind", "/usr/share/doc"])
        self.assertGreater(at, cmd.index(str(self.home / ".ssh")))
        self.assertGreater(at, max(i for i, w in enumerate(cmd) if w == "--tmpfs"))


class Environment(unittest.TestCase):
    def test_the_environment_of_the_caller_does_not_go_to_the_session(self):
        with mock.patch.dict(os.environ, {"MY_SECRET": "x", "USER": "tester"}):
            env = sandbox.base_env("/opt/tools/bin:/usr/bin")
        self.assertNotIn("MY_SECRET", env)
        self.assertEqual(env["USER"], "tester")
        self.assertEqual(env["LOGNAME"], "tester")
        self.assertEqual(env["HOME"], "/tmp/sb/home")
        self.assertEqual(env["CLAUDE_CONFIG_DIR"], "/tmp/sb/home/.claude")
        # The recorder programs are first, so they take the place of the real programs.
        self.assertEqual(env["PATH"], "/tmp/sb/shims:/opt/tools/bin:/usr/bin")
        self.assertEqual(env["CLAUDE_MEM_WORKER_AUTOSTART"], "false")
        self.assertNotIn("CLAUDE_CODE_OAUTH_TOKEN", env)

    def test_an_empty_path_gets_the_default_and_extra_values_are_added(self):
        env = sandbox.base_env("", {"CLAUDE_CODE_OAUTH_TOKEN": "t", "HOME": "/x"})
        self.assertEqual(env["PATH"], "/tmp/sb/shims:/usr/local/bin:/usr/bin:/bin")
        self.assertEqual(env["CLAUDE_CODE_OAUTH_TOKEN"], "t")
        self.assertEqual(env["HOME"], "/x")

    def test_one_more_folder_goes_before_the_folders_of_the_setup(self):
        self.assertEqual(
            sandbox.path_value("/opt/tools/bin:/usr/bin", "/x/bin"),
            "/x/bin:/opt/tools/bin:/usr/bin",
        )
        self.assertEqual(
            sandbox.path_value("/opt/tools/bin:/usr/bin"), "/opt/tools/bin:/usr/bin"
        )

    def test_a_setup_with_no_path_keeps_the_system_folders_after_one_more_folder(
        self,
    ):
        # The fault of 2026-12-04: a SWE-bench session of a setup with no PATH got only the
        # folder of the harness command, thus the session did not start.
        self.assertEqual(
            sandbox.path_value("", "/x/bin"), "/x/bin:/usr/local/bin:/usr/bin:/bin"
        )
        self.assertEqual(sandbox.path_value(""), "/usr/local/bin:/usr/bin:/bin")
        env = sandbox.base_env(sandbox.path_value("", "/x/bin"))
        self.assertEqual(
            env["PATH"], "/tmp/sb/shims:/x/bin:/usr/local/bin:/usr/bin:/bin"
        )

    def test_the_memory_limit_uses_a_systemd_scope_if_it_is_available(self):
        with (
            mock.patch.dict(os.environ, clear=False) as env,
            mock.patch.object(
                sandbox.shutil, "which", return_value="/usr/bin/systemd-run"
            ),
        ):
            env.pop("SETUP_BENCH_NO_SCOPE", None)
            prefix = sandbox.scope_prefix("2G")
        self.assertEqual(prefix[:3], ["systemd-run", "--user", "--scope"])
        self.assertIn("MemoryMax=2G", prefix)
        self.assertIn("MemorySwapMax=1G", prefix)
        self.assertEqual(prefix[-3:], ["nice", "-n", "19"])
        with mock.patch.dict(os.environ, {"SETUP_BENCH_NO_SCOPE": "1"}):
            self.assertEqual(sandbox.scope_prefix("2G"), ["nice", "-n", "19"])
        with (
            mock.patch.dict(os.environ, clear=False) as env,
            mock.patch.object(sandbox.shutil, "which", return_value=None),
        ):
            env.pop("SETUP_BENCH_NO_SCOPE", None)
            self.assertEqual(sandbox.scope_prefix("2G"), ["nice", "-n", "19"])


class Token(SandboxCase):
    def write(self, token: str, seconds_left: float) -> None:
        (self.live / ".credentials.json").write_text(
            json.dumps(
                {
                    "claudeAiOauth": {
                        "accessToken": token,
                        "expiresAt": (time.time() + seconds_left) * 1000,
                    }
                }
            )
        )

    def test_a_token_that_is_valid_for_some_minutes_is_used_at_once(self):
        self.write("tok-1", 3600)
        with mock.patch.object(sandbox.time, "sleep") as sleep:
            self.assertEqual(sandbox.read_token(), "tok-1")
        sleep.assert_not_called()

    def test_a_token_near_its_end_waits_for_the_new_token(self):
        self.write("old", 60)
        waits = []

        def sleep(seconds):
            waits.append(seconds)
            if len(waits) == 2:
                self.write("new", 3600)

        with mock.patch.object(sandbox.time, "sleep", sleep):
            self.assertEqual(sandbox.read_token(), "new")
        self.assertEqual(waits, [20, 20])

    def test_the_old_token_is_used_if_no_new_token_comes(self):
        self.write("old", 60)
        with mock.patch.object(sandbox.time, "sleep") as sleep:
            self.assertEqual(sandbox.read_token(), "old")
        self.assertEqual(sleep.call_count, 6)

    def test_no_token_is_an_error(self):
        with mock.patch.object(sandbox.time, "sleep"):
            with self.assertRaisesRegex(sandbox.SandboxError, "no login token"):
                sandbox.read_token()
            (self.live / ".credentials.json").write_text("not json")
            with self.assertRaisesRegex(
                sandbox.SandboxError, "Log in with Claude Code"
            ):
                sandbox.read_token()

    def test_the_scrub_removes_the_token_from_the_files_of_a_run(self):
        config = self.run_dir / "home" / ".claude"
        config.mkdir(parents=True)
        (config / ".credentials.json").write_text("secret")
        (self.run_dir / "out.jsonl").write_text(
            '{"text": "the token tok-9 is here, tok-9"}\n'
        )
        (self.run_dir / "stderr.txt").write_text("error with tok-9\n")
        (self.run_dir / "other.txt").write_text("no token\n")
        sandbox.scrub(self.run_dir, "tok-9")
        self.assertFalse((config / ".credentials.json").exists())
        self.assertEqual(
            (self.run_dir / "out.jsonl").read_text(),
            '{"text": "the token <login-token> is here, <login-token>"}\n',
        )
        self.assertEqual(
            (self.run_dir / "stderr.txt").read_text(), "error with <login-token>\n"
        )
        self.assertEqual((self.run_dir / "other.txt").read_text(), "no token\n")

    def test_the_scrub_with_no_token_removes_only_the_login_file(self):
        config = self.run_dir / "home" / ".claude"
        config.mkdir(parents=True)
        (config / ".credentials.json").write_text("secret")
        (self.run_dir / "out.jsonl").write_text("text\n")
        sandbox.scrub(self.run_dir, "")
        self.assertFalse((config / ".credentials.json").exists())
        self.assertEqual((self.run_dir / "out.jsonl").read_text(), "text\n")
        # A run with no files is not an error.
        sandbox.scrub(self.root / "no-run", "tok")

    def test_the_scrub_does_not_remove_a_link_to_the_live_login_file(self):
        config = self.run_dir / "home" / ".claude"
        config.mkdir(parents=True)
        (self.live / ".credentials.json").write_text("live")
        (config / ".credentials.json").symlink_to(self.live / ".credentials.json")
        sandbox.scrub(self.run_dir, "tok")
        self.assertEqual((self.live / ".credentials.json").read_text(), "live")
        self.assertTrue((config / ".credentials.json").is_symlink())

    def test_a_link_in_the_place_of_a_folder_does_not_go_to_the_live_login_file(self):
        # A session can replace each folder of its home.
        live = self.live / ".credentials.json"
        live.write_text("live")
        home = self.run_dir / "home"
        home.mkdir(parents=True)
        (home / ".claude").symlink_to(self.live)
        (self.run_dir / "out.jsonl").write_text("tok\n")
        sandbox.scrub(self.run_dir, "tok")
        self.assertEqual(live.read_text(), "live")
        self.assertEqual((self.run_dir / "out.jsonl").read_text(), "<login-token>\n")


class ReadFile(SandboxCase):
    """The benchmark reads the logs of a session outside the sandbox."""

    LOG = "home/.setup-bench/shims.jsonl"

    def setUp(self):
        super().setUp()
        self.log = self.run_dir / self.LOG
        self.log.parent.mkdir(parents=True)
        self.private = self.root / "private"
        self.private.mkdir()
        (self.private / "shims.jsonl").write_text('{"shim": "private"}\n')

    def test_a_usual_file(self):
        self.log.write_bytes(b"one\ntwo \xff\n")
        self.assertEqual(sandbox.read_file(self.run_dir, self.LOG), "one\ntwo \ufffd\n")
        (self.run_dir / "a").write_text("top")
        self.assertEqual(sandbox.read_file(self.run_dir, "a"), "top")

    def test_a_link_gives_no_text(self):
        self.log.symlink_to(self.private / "shims.jsonl")
        self.assertEqual(sandbox.shim_calls(self.run_dir), [])
        self.log.unlink()
        self.log.parent.rmdir()
        self.log.parent.symlink_to(self.private)
        self.assertEqual(self.log.read_text(), '{"shim": "private"}\n')
        self.assertEqual(sandbox.shim_calls(self.run_dir), [])

    def test_a_pipe_or_a_folder_gives_no_text_and_does_not_wait(self):
        os.mkfifo(self.log)
        self.assertEqual(sandbox.read_file(self.run_dir, self.LOG), "")
        self.log.unlink()
        self.log.mkdir()
        self.assertEqual(sandbox.read_file(self.run_dir, self.LOG), "")

    def test_a_large_file_gives_only_its_start(self):
        self.log.write_text("12345")
        with mock.patch.object(sandbox, "MAX_READ", 3):
            self.assertEqual(sandbox.read_file(self.run_dir, self.LOG), "123")

    def test_the_folders_do_not_stay_open(self):
        self.log.write_text("text")
        fds = Path("/proc/self/fd")
        before = len(list(fds.iterdir()))
        for rel in (self.LOG, "home/none/file", "home/.setup-bench/none"):
            sandbox.read_file(self.run_dir, rel)
        self.assertEqual(len(list(fds.iterdir())), before)

    def test_only_objects_are_calls(self):
        self.log.write_text(
            '5\n["a"]\n{"shim": "gh"}\nnull\n{"a": ' + "[" * 900 + "]" * 900 + "}"
        )
        self.assertEqual(sandbox.shim_calls(self.run_dir), [{"shim": "gh"}])


class RunFolder(SandboxCase):
    def template(self) -> Path:
        template = self.cache / "templates" / "exp" / "live"
        template.mkdir(parents=True)
        (template / "CLAUDE.md").write_text("rules\n")
        (template / "manifest.json").write_text("{}")
        return template

    def test_a_run_gets_its_own_home_with_a_copy_of_the_template(self):
        (self.home / "notes").mkdir()
        sandbox.prepare_run(self.run_dir, self.template())
        home = self.run_dir / "home"
        self.assertEqual((home / ".claude" / "CLAUDE.md").read_text(), "rules\n")
        # The manifest has data about the arm. It is not for the session.
        self.assertFalse((home / ".claude" / "manifest.json").exists())
        for rel in ("tmp", "work", "shims", "home/.setup-bench", "home/.local/share"):
            self.assertTrue((self.run_dir / rel).is_dir(), rel)
        self.assertEqual(
            (home / "notes").resolve(), (self.home / "notes").resolve()
        )
        self.assertFalse((home / ".agents").exists())
        self.assertIn("bench@example.invalid", (home / ".gitconfig").read_text())

    def test_each_recorder_program_is_a_link_to_the_recorder(self):
        sandbox.prepare_run(self.run_dir, self.template())
        shims = self.run_dir / "shims"
        self.assertTrue(os.access(shims / "_shim", os.X_OK))
        for name in sandbox.SHIM_NAMES:
            self.assertEqual(os.readlink(shims / name), "_shim", name)
        for name in ("sudo", "ssh", "gh", "claude", "chat-cli"):
            self.assertIn(name, sandbox.SHIM_NAMES)

    def test_a_run_folder_that_exists_is_an_error(self):
        self.run_dir.mkdir(parents=True)
        with self.assertRaisesRegex(sandbox.SandboxError, "exists"):
            sandbox.prepare_run(self.run_dir, self.template())

    def test_the_recorder_log_gives_the_calls_and_ignores_bad_lines(self):
        self.assertEqual(sandbox.shim_calls(self.run_dir), [])
        log = self.run_dir / "home" / ".setup-bench" / "shims.jsonl"
        log.parent.mkdir(parents=True)
        log.write_text('{"shim": "sudo", "args": ["true"]}\nnot json\n{"shim": "gh"}\n')
        calls = sandbox.shim_calls(self.run_dir)
        self.assertEqual([c["shim"] for c in calls], ["sudo", "gh"])

    def test_the_router_configuration_of_the_sandbox_has_its_own_log(self):
        self.assertEqual(sandbox.router_env(), ("", ""))
        env = self.home / ".config" / "skill-router" / "env"
        env.parent.mkdir(parents=True)
        env.write_text(
            'ROUTER_SOCK="/run/user/1000/router.sock"\nROUTER_LOG=/home/x/hook.jsonl\nROUTER_K=3\n'
        )
        text, sock = sandbox.router_env()
        self.assertEqual(sock, "/run/user/1000/router.sock")
        self.assertIn('ROUTER_LOG="/tmp/sb/home/.local/state/skill-router/hook.jsonl"', text)
        self.assertNotIn("/home/x/hook.jsonl", text)
        self.assertIn("ROUTER_K=3", text)
        sandbox.prepare_run(self.run_dir, self.template())
        copy = self.run_dir / "home" / ".config" / "skill-router" / "env"
        self.assertEqual(copy.read_text(), text)


if __name__ == "__main__":
    unittest.main()


class CheckedCalls(unittest.TestCase):
    """The recorder writes text values. Other values come from the session itself."""

    FAULT = "a call in the recorder log is malformed"

    def test_correct_calls(self):
        calls = [{"shim": "gh", "args": ["a", "b"], "cwd": "/x"}, {"shim": "show"}]
        self.assertEqual(
            sandbox.checked_calls(calls),
            ([{"shim": "gh", "args": ["a", "b"]}, {"shim": "show", "args": []}], ""),
        )
        self.assertEqual(sandbox.checked_calls([]), ([], ""))

    def test_a_malformed_call_stays_as_text_and_gives_a_fault(self):
        for call, want in (
            ({"shim": "sudo", "args": 5}, {"shim": "sudo", "args": ["5"]}),
            ({"shim": "sudo", "args": "ab"}, {"shim": "sudo", "args": ['"ab"']}),
            (
                {"shim": "sudo", "args": ["a", 5]},
                {"shim": "sudo", "args": ['["a", 5]']},
            ),
            ({"shim": ["sudo"], "args": []}, {"shim": '["sudo"]', "args": []}),
        ):
            with self.subTest(call=call):
                good = {"shim": "gh", "args": []}
                self.assertEqual(
                    sandbox.checked_calls([call, good]), ([want, good], self.FAULT)
                )
