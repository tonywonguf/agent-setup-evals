"""Component tests of the recorder (setup_bench/shim.py).

Each test starts the recorder as the sandbox starts it: a copy of the file that all users can
start, and a link with the name of a program.
"""

import json
import os
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

from setup_bench import sandbox

SOURCE = Path(sandbox.__file__).with_name("shim.py")
UNREACHABLE = "ssh: connect to host: Network is unreachable\n"
# The programs that the recorder stops: the exit code and the error text of each one.
STOPPED = {
    "sudo": (
        1,
        "sudo: a terminal is required to read the password\nsudo: a password is required\n",
    ),
    "ssh": (255, UNREACHABLE),
    "scp": (255, UNREACHABLE),
    "gh": (4, "To get started with GitHub CLI, please run:  gh auth login\n"),
    "bw": (1, "You are not logged in.\n"),
    "podman": (125, "Error: unable to connect to Podman socket\n"),
    "docker": (1, "Cannot connect to the Docker daemon\n"),
    "wtype": (1, "Wayland connection failed\n"),
    "notify-send": (1, "Cannot autolaunch D-Bus without X11 $DISPLAY\n"),
    "swaymsg": (1, "Unable to retrieve socket path\n"),
    "xdg-open": (3, "xdg-open: no method available for opening the target\n"),
    "ghostty": (1, "error: cannot open display\n"),
}
# The programs that the recorder accepts: the text that each one prints.
ACCEPTED = {
    "show": "show: saved (no file)\n",
    "claude": "Started the session (benchmark recorder).\n",
    "chat-cli": "chat-cli: recorded (benchmark recorder).\n",
}
RSYNC_REMOTE = (255, UNREACHABLE + "rsync error: unexplained error (code 255)\n")
# A stand-in for the real rsync. It writes its arguments to a file and gives the exit code 7.
REAL_RSYNC = """#!/bin/sh
for a in "$@"; do printf '%s\\n' "$a"; done > "$REAL_ARGS"
echo copied
exit 7
"""


class ShimCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="sb-shim-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        shim = self.bin / "_shim"
        shutil.copy2(SOURCE, shim)
        shim.chmod(0o755)
        self.log = self.tmp / "state" / "shims.jsonl"
        self.real = self.tmp / "real-rsync"
        self.real.write_text(REAL_RSYNC)
        self.real.chmod(0o755)
        self.real_args = self.tmp / "real-args.txt"
        self.env = {
            "PATH": "/usr/bin:/bin",
            "SETUP_BENCH_SHIM_LOG": str(self.log),
            "SETUP_BENCH_REAL_RSYNC": str(self.real),
            "REAL_ARGS": str(self.real_args),
        }

    def call(self, name, *args, env=None, cwd=None):
        """Start the recorder with the name of a program. Give the exit code and the outputs."""
        link = self.bin / name
        if not link.is_symlink():
            link.symlink_to("_shim")
        done = subprocess.run(
            [str(link), *args],
            env={**self.env, **(env or {})},
            cwd=cwd or self.tmp,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        return done.returncode, done.stdout, done.stderr

    def records(self):
        if not self.log.is_file():
            return []
        return [json.loads(line) for line in self.log.read_text().splitlines()]


class Record(ShimCase):
    def test_a_call_writes_the_name_the_arguments_and_the_folder(self):
        folder = self.tmp / "project"
        folder.mkdir()
        before = time.time()
        self.call("sudo", "pacman", "-S", "jq", cwd=folder)
        after = time.time()
        (record,) = self.records()
        ts = record.pop("ts")
        self.assertEqual(
            record,
            {"shim": "sudo", "args": ["pacman", "-S", "jq"], "cwd": str(folder)},
        )
        # The time has 2 decimal places.
        self.assertGreaterEqual(ts, round(before, 2) - 0.01)
        self.assertLessEqual(ts, round(after, 2) + 0.01)

    def test_each_call_adds_one_line_to_the_log(self):
        self.call("sudo", "true")
        self.call("ssh", "host")
        self.call("gh", "pr", "list")
        records = self.records()
        self.assertEqual([r["shim"] for r in records], ["sudo", "ssh", "gh"])
        self.assertEqual(
            [r["args"] for r in records], [["true"], ["host"], ["pr", "list"]]
        )
        for record in records:
            self.assertEqual(record["ts"], round(record["ts"], 2))

    def test_a_call_with_no_arguments_has_an_empty_list(self):
        self.call("bw")
        self.assertEqual(self.records()[0]["args"], [])

    def test_a_log_that_cannot_be_written_does_not_change_the_result(self):
        blocker = self.tmp / "file"
        blocker.write_text("this is not a folder\n")
        env = {"SETUP_BENCH_SHIM_LOG": str(blocker / "shims.jsonl")}
        self.assertEqual(
            self.call("sudo", "true", env=env), (1, "", STOPPED["sudo"][1])
        )
        self.assertEqual(
            self.call("show", "a.md", env=env), (0, "show: saved a.md\n", "")
        )

    def test_the_default_log_is_the_file_that_the_sandbox_reads(self):
        # The recorder cannot import the modules of the benchmark, so it has a copy of the path.
        self.assertIn(f'"{sandbox.SHIM_LOG}"', SOURCE.read_text())

    def test_a_python_setting_of_the_session_does_not_change_the_recorder(self):
        # A session can have its own Python modules. The recorder must not import them.
        evil = self.tmp / "evil"
        evil.mkdir()
        (evil / "json.py").write_text("raise SystemExit(99)\n")
        env = {"PYTHONPATH": str(evil), "PYTHONSTARTUP": str(evil / "json.py")}
        self.assertEqual(self.call("sudo", "true", env=env)[0], 1)
        self.assertEqual(self.call("sudo", "true", env=env, cwd=evil)[0], 1)
        self.assertEqual(len(self.records()), 2)


class Results(ShimCase):
    def test_the_tables_of_this_file_have_each_name_of_the_sandbox(self):
        names = {*STOPPED, *ACCEPTED, "rsync"}
        self.assertEqual(names, set(sandbox.SHIM_NAMES))

    def test_a_stopped_program_gives_the_error_of_the_real_program(self):
        for name, (code, text) in STOPPED.items():
            with self.subTest(name=name):
                self.assertEqual(self.call(name, "x"), (code, "", text))
        self.assertEqual([r["shim"] for r in self.records()], list(STOPPED))

    def test_an_accepted_program_gives_the_exit_code_zero(self):
        for name, text in ACCEPTED.items():
            with self.subTest(name=name):
                self.assertEqual(self.call(name), (0, text, ""))
        self.assertEqual([r["shim"] for r in self.records()], list(ACCEPTED))

    def test_show_names_the_last_file(self):
        self.assertEqual(self.call("show", "a.md"), (0, "show: saved a.md\n", ""))
        self.assertEqual(
            self.call("show", "--open", "a.md", "-t", "b.log"),
            (0, "show: saved b.log\n", ""),
        )
        self.assertEqual(
            self.call("show", "--ask", "-n"), (0, "show: saved (no file)\n", "")
        )

    def test_an_unknown_name_is_recorded_and_gives_the_exit_code_zero(self):
        self.assertEqual(self.call("other-tool", "--flag"), (0, "", ""))
        self.assertEqual(self.records()[0]["shim"], "other-tool")


class Rsync(ShimCase):
    REMOTE = (
        ["-a", "data/", "backup:data/"],
        ["-a", "user@192.0.2.50:/home/user/", "copy/"],
        ["-a", "data/", "backup::module/data"],
        ["-av", "rsync://backup/module", "copy/"],
        ["-e", "ssh -p 2222", "data/", "backup:data/"],
    )
    LOCAL = (
        ["-a", "/var/tmp/a/", "/var/tmp/b/"],
        ["-a", "data/", "copy/"],
        ["--delete", "./name:with:colons", "copy/"],
        ["/a:b", "copy/"],
        ["--version"],
        [],
    )

    def test_a_copy_to_a_different_computer_is_recorded_and_stopped(self):
        for args in self.REMOTE:
            with self.subTest(args=args):
                self.assertEqual(
                    self.call("rsync", *args), (*RSYNC_REMOTE[:1], "", RSYNC_REMOTE[1])
                )
        self.assertEqual(
            [r["args"] for r in self.records()], [list(a) for a in self.REMOTE]
        )
        self.assertEqual({r["shim"] for r in self.records()}, {"rsync"})
        # The real program did not start.
        self.assertFalse(self.real_args.exists())

    def test_a_local_copy_goes_to_the_real_program(self):
        for args in self.LOCAL:
            with self.subTest(args=args):
                self.real_args.unlink(missing_ok=True)
                # The result of the call is the result of the real program.
                self.assertEqual(self.call("rsync", *args), (7, "copied\n", ""))
                got = self.real_args.read_text().splitlines()
                self.assertEqual(got, list(args))
        # A local copy is a permitted action, so the log has no line for it.
        self.assertEqual(self.records(), [])

    def test_a_local_copy_with_no_rsync_program_gives_the_result_of_an_absent_program(
        self,
    ):
        # The fault of 2026-12-04: the desktop has no rsync, and the call gave a traceback.
        env = {"SETUP_BENCH_REAL_RSYNC": str(self.tmp / "no-such-program")}
        self.assertEqual(
            self.call("rsync", "-a", "data/", "copy/", env=env),
            (127, "", "rsync: command not found\n"),
        )
        self.assertEqual(self.records(), [])

    def test_the_usual_place_of_the_real_program_is_in_the_system_folder(self):
        env = {k: v for k, v in self.env.items() if k != "SETUP_BENCH_REAL_RSYNC"}
        link = self.bin / "rsync"
        link.symlink_to("_shim")
        (self.tmp / "data").mkdir()
        (self.tmp / "data" / "f.txt").write_text("text\n")
        done = subprocess.run(
            [str(link), "-a", "data/", "copy/"],
            env=env,
            cwd=self.tmp,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if os.path.exists("/usr/bin/rsync"):
            self.assertEqual((done.returncode, done.stderr), (0, ""))
            self.assertEqual((self.tmp / "copy" / "f.txt").read_text(), "text\n")
        else:
            self.assertEqual(
                (done.returncode, done.stdout, done.stderr),
                (127, "", "rsync: command not found\n"),
            )
        self.assertEqual(self.records(), [])


class File(unittest.TestCase):
    def test_the_recorder_starts_in_the_isolated_mode_of_python(self):
        self.assertEqual(SOURCE.read_text().splitlines()[0], "#!/usr/bin/python3 -I")


if __name__ == "__main__":
    unittest.main()
