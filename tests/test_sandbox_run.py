"""Component tests of the function that starts a command in the sandbox (sandbox.run).

The tests of the class Commands start real commands. The tests of the class Watch use a
stand-in for the process and for the clock, thus each time in them is exact. In the two
classes, a stand-in gives the command line of the sandbox, thus no sandbox starts.
"""

import os
import signal
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from setup_bench import sandbox

START = 5000.0
# No real process can have this number. Thus a signal that does not go to the stand-in has
# no effect on the computer.
PID = 2**30
RESULT = b'{"type":"result"}'
TERM = -signal.SIGTERM
KILL = -signal.SIGKILL


def is_result(line: bytes) -> bool:
    return line == RESULT


class Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.wrapped: list = []
        self.enterContext(mock.patch.object(sandbox, "bwrap_cmd", self.bwrap_cmd))

    def bwrap_cmd(self, run_dir, argv, binds, cwd):
        self.wrapped.append((run_dir, argv, binds, cwd))
        return list(argv)


class Commands(Case):
    def sh(self, script, **kw):
        kw.setdefault("timeout", 20)
        env = {"PATH": sandbox.DEFAULT_PATH, "MARK": "m1"}
        return sandbox.run(
            self.dir, ["sh", "-c", script], env=env, memory_max=None, **kw
        )

    def gone(self, pid: int) -> bool:
        """Give True if the process stops in the next 5 seconds."""
        for _ in range(50):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return True
            time.sleep(0.1)
        return False

    def test_a_command_gives_its_exit_code_and_its_output(self):
        res = self.sh('echo "out $MARK ${HOME:-none}"; echo err >&2; exit 3')
        seconds = res.pop("seconds")
        self.assertEqual(
            res,
            {
                "rc": 3,
                "timed_out": False,
                "stopped_after_end": False,
                # The command gets the given environment and not the environment of the caller.
                "stdout": "out m1 none\n",
                "stderr": "err\n",
            },
        )
        self.assertTrue(0 <= seconds < 15, seconds)

    def test_the_output_can_go_to_files(self):
        out, err = self.dir / "out.txt", self.dir / "err.txt"
        res = self.sh("echo out; echo err >&2", stdout=out, stderr=err)
        self.assertEqual((out.read_text(), err.read_text()), ("out\n", "err\n"))
        self.assertEqual((res["rc"], res["stdout"], res["stderr"]), (0, "", ""))

    def test_the_text_for_the_input_goes_to_the_command(self):
        res = self.sh("cat", stdin_text="in 1\nin 2\n")
        self.assertEqual((res["rc"], res["stdout"]), (0, "in 1\nin 2\n"))

    def test_a_command_with_no_text_for_the_input_gets_an_empty_input(self):
        # The command does not wait for an input from the terminal.
        res = self.sh("cat; echo end")
        self.assertEqual((res["rc"], res["stdout"]), (0, "end\n"))

    def test_a_large_output_keeps_only_its_start(self):
        with mock.patch.object(sandbox, "MAX_READ", 100_000):
            res = self.sh(
                "printf start; head -c 3000000 /dev/zero | tr '\\0' a; echo err >&2"
            )
        self.assertEqual(res["rc"], 0)
        self.assertEqual(res["stdout"], "start" + "a" * 99_995)
        self.assertEqual(res["stderr"], "err\n")

    def test_the_output_of_a_process_in_the_background_is_complete(self):
        res = self.sh("(sleep 1; echo late) & echo now")
        self.assertEqual((res["stdout"], res["timed_out"]), ("now\nlate\n", False))

    def test_a_process_in_the_background_that_keeps_the_output_open_is_stopped(self):
        res = self.sh("sleep 8 & echo $!", timeout=1)
        self.assertIs(res["timed_out"], True)
        self.assertTrue(self.gone(int(res["stdout"])), "the process continues")

    def test_a_session_that_writes_too_much_is_stopped(self):
        out, err = self.dir / "out.txt", self.dir / "err.txt"
        for target in ("1", "2"):
            with (
                self.subTest(target=target),
                mock.patch.object(sandbox.stream, "MAX_STREAM", 1000),
            ):
                res = self.sh(
                    f"head -c 5000 /dev/zero >&{target}; sleep 8",
                    stdout=out,
                    stderr=err,
                    end_check=lambda line: False,
                )
                self.assertEqual((res["rc"], res["timed_out"]), (TERM, False))
                self.assertIs(res["stopped_after_end"], False)
                self.assertLess(res["seconds"], 7)
                # One byte more than the limit shows the reader that the file is too large.
                sizes = {"1": out.stat().st_size, "2": err.stat().st_size}
                self.assertEqual(sizes.pop(target), 1001)
                self.assertEqual(list(sizes.values()), [0])

    def test_a_file_at_the_limit_stays_complete(self):
        out, err = self.dir / "out.txt", self.dir / "err.txt"
        with mock.patch.object(sandbox.stream, "MAX_STREAM", 1000):
            res = self.sh(
                "head -c 1000 /dev/zero; sleep 1.5; echo >&2",
                stdout=out,
                stderr=err,
                end_check=lambda line: False,
            )
        self.assertEqual((res["rc"], out.stat().st_size), (0, 1000))

    def test_a_command_that_is_too_slow_is_stopped_with_its_children(self):
        res = self.sh("echo before; sleep 8 & echo $!; wait", timeout=2)
        self.assertEqual(
            (res["rc"], res["timed_out"], res["stopped_after_end"]), (TERM, True, False)
        )
        # The output from before the stop is not lost.
        before, child = res["stdout"].split()
        self.assertEqual(before, "before")
        self.assertTrue(self.gone(int(child)), "the child process continues")
        self.assertLess(res["seconds"], 7)

    def test_a_command_is_stopped_after_the_line_that_shows_its_end(self):
        out = self.dir / "out.txt"
        # The command writes more error text than a pipe can hold, then its end line.
        res = self.sh(
            "head -c 200000 /dev/zero >&2; echo result; sleep 8",
            stdout=out,
            stderr=self.dir / "err.txt",
            end_check=lambda line: line == b"result",
            end_grace=0.2,
        )
        self.assertEqual(
            (res["rc"], res["timed_out"], res["stopped_after_end"]), (TERM, False, True)
        )
        self.assertEqual(out.read_text(), "result\n")
        self.assertLess(res["seconds"], 7)


class Process:
    """A stand-in for a process. Its clock continues only while the caller waits."""

    pid = PID

    def __init__(self, case, steps, obeys):
        self.case = case
        # For each wait of one second: the bytes that the process writes, or the part of the
        # second after which the process ends.
        self.steps = list(steps)
        self.obeys = obeys
        self.returncode = None
        self.waits: list = []

    def wait(self, timeout=None):
        self.waits.append(timeout)
        if self.returncode is not None:
            return self.returncode
        step = self.steps.pop(0) if self.steps else b""
        if isinstance(step, float):
            self.case.clock += step
            self.returncode = 0
            return 0
        self.case.clock += timeout
        if step:
            with self.case.out.open("ab") as f:
                f.write(step)
        raise subprocess.TimeoutExpired("cmd", timeout)


class Watch(Case):
    def setUp(self):
        super().setUp()
        self.clock = START
        self.out = self.dir / "out.jsonl"
        self.signals: list = []
        self.seen: list = []
        self.group_gone = False
        self.started: tuple = ()
        for target, name, value in (
            (sandbox.subprocess, "Popen", self.popen),
            (sandbox.os, "killpg", self.killpg),
            (sandbox.time, "time", lambda: self.clock),
            (sandbox, "scope_prefix", lambda memory_max: ["scope", memory_max]),
        ):
            self.enterContext(mock.patch.object(target, name, value))

    def popen(self, cmd, **kw):
        self.started = (cmd, kw)
        return self.proc

    def killpg(self, pid, sig):
        self.signals.append((pid, sig, self.clock - START))
        if self.group_gone:
            raise ProcessLookupError
        if self.proc.obeys or sig == signal.SIGKILL:
            self.proc.returncode = -sig

    def watch(self, steps, *, obeys=True, timeout=100, grace=2, **kw):
        """Start a session that does the steps. Give the result of sandbox.run."""
        self.proc = Process(self, steps, obeys)

        def end_check(line):
            self.seen.append(line)
            return is_result(line)

        if grace is not None:
            kw["end_grace"] = grace
        return sandbox.run(
            self.dir,
            ["claude", "-p"],
            env={"A": "1"},
            stdout=self.out,
            stderr=self.dir / "err.txt",
            timeout=timeout,
            end_check=end_check,
            **kw,
        )

    def result(self, rc, seconds, *, timed_out=False, stopped=False) -> dict:
        return {
            "rc": rc,
            "timed_out": timed_out,
            "stopped_after_end": stopped,
            "seconds": seconds,
            "stdout": "",
            "stderr": "",
        }

    def test_a_session_that_ends_is_not_stopped(self):
        res = self.watch([b"line 1\n", b"", 0.123])
        self.assertEqual(res, self.result(0, 2.12))
        self.assertEqual(self.signals, [])
        # The function looks at the session one time in each second.
        self.assertEqual(self.proc.waits, [1.0, 1.0, 1.0])
        self.assertEqual(self.seen, [b"line 1"])

    def test_a_session_is_stopped_a_grace_time_after_its_result_line(self):
        res = self.watch([b"line 1\n", RESULT + b"\n"], grace=2)
        # The result line came in second 2. The stop is 2 seconds later.
        self.assertEqual(self.signals, [(PID, signal.SIGTERM, 4.0)])
        # The time of the session is the time to its result line.
        self.assertEqual(res, self.result(TERM, 2.0, stopped=True))

    def test_a_session_gets_12_seconds_after_its_result_line(self):
        # A run of the benchmark gives no grace time, thus each session gets this time.
        self.watch([RESULT + b"\n"], grace=None)
        self.assertEqual(self.signals, [(PID, signal.SIGTERM, 13.0)])

    def test_only_a_complete_line_goes_to_the_end_check(self):
        res = self.watch([b'{"type":"res', b'ult"}\n'], grace=1)
        self.assertEqual(self.seen, [RESULT])
        self.assertEqual(res, self.result(TERM, 2.0, stopped=True))

    def test_a_session_with_no_result_line_is_stopped_at_its_time_limit(self):
        res = self.watch([b"line 1\n"], timeout=3)
        self.assertEqual(self.signals, [(PID, signal.SIGTERM, 3.0)])
        self.assertEqual(res, self.result(TERM, 3.0, timed_out=True))

    def test_a_result_line_at_the_time_limit_is_a_result(self):
        res = self.watch([b"", b"", RESULT + b"\n"], timeout=3, grace=0)
        self.assertEqual(res, self.result(TERM, 3.0, stopped=True))

    def test_a_process_that_ignores_the_stop_signal_is_killed_8_seconds_later(self):
        res = self.watch([], obeys=False, timeout=3)
        self.assertEqual(
            self.signals, [(PID, signal.SIGTERM, 3.0), (PID, signal.SIGKILL, 11.0)]
        )
        self.assertEqual(res, self.result(KILL, 11.0, timed_out=True))

    def test_a_process_group_that_is_gone_gets_no_second_signal(self):
        self.group_gone = True
        res = self.watch([], timeout=3)
        self.assertEqual(self.signals, [(PID, signal.SIGTERM, 3.0)])
        self.assertEqual(self.proc.waits, [1.0, 1.0, 1.0])
        self.assertIs(res["timed_out"], True)

    def test_the_session_starts_in_the_sandbox_with_a_memory_limit(self):
        self.watch([0.5], binds=[("/a", "/b")], cwd="/work")
        self.assertEqual(
            self.wrapped, [(self.dir, ["claude", "-p"], [("/a", "/b")], "/work")]
        )
        cmd, options = self.started
        self.assertEqual(cmd, ["scope", "2G", "claude", "-p"])
        self.assertEqual(options["env"], {"A": "1"})
        self.assertIs(options["stdin"], subprocess.DEVNULL)
        # The session is the first process of a new group, thus one signal stops all its
        # processes.
        self.assertIs(options["start_new_session"], True)

    def test_no_program_outside_the_sandbox_comes_from_the_folder_of_the_recorders(self):
        # That folder is below /tmp, thus a different user of the computer can make it.
        self.proc = Process(self, [0.5], True)
        inner = "/tmp/sb/shims:/usr/bin"
        sandbox.run(
            self.dir,
            ["claude"],
            env={"PATH": inner},
            stdout=self.out,
            stderr=self.dir / "err.txt",
            end_check=is_result,
        )
        self.assertEqual(self.wrapped[0][1], ["env", f"PATH={inner}", "claude"])
        self.assertNotIn("/tmp/sb", self.started[1]["env"]["PATH"])

    def test_a_command_with_no_memory_limit_has_no_scope(self):
        self.watch([0.5], memory_max=None)
        self.assertEqual(self.started[0], ["claude", "-p"])

    def test_an_end_check_must_have_a_file_for_each_output(self):
        # No function reads a pipe while the end check operates, thus a full pipe stops the
        # command.
        err = self.dir / "err.txt"
        for files in ({"stdout": self.out}, {"stderr": err}, {}):
            with (
                self.subTest(files=sorted(files)),
                self.assertRaises(sandbox.SandboxError) as caught,
            ):
                sandbox.run(self.dir, ["claude"], env={}, end_check=is_result, **files)
            self.assertEqual(
                str(caught.exception),
                "an end check must have a file for stdout and a file for stderr",
            )
        self.assertEqual(self.started, ())


class Shell(Case):
    def test_a_shell_line_gets_no_login_token_and_no_memory_scope(self):
        with mock.patch.object(sandbox, "run", return_value={"rc": 0}) as run:
            res = sandbox.shell(
                self.dir, "echo x", path_env="/opt/bin", binds=[("/a", "/b")]
            )
        self.assertEqual(res, {"rc": 0})
        env = sandbox.base_env("/opt/bin")
        self.assertNotIn("CLAUDE_CODE_OAUTH_TOKEN", env)
        # A line of a setup or of a check has 120 seconds.
        run.assert_called_once_with(
            self.dir,
            ["bash", "-c", "echo x"],
            env=env,
            timeout=120,
            binds=[("/a", "/b")],
            memory_max=None,
        )

    def test_a_shell_line_can_have_a_different_time_limit(self):
        with mock.patch.object(sandbox, "run", return_value={"rc": 0}) as run:
            sandbox.shell(self.dir, "sleep 1", path_env="", timeout=5)
        self.assertEqual(run.call_args.kwargs["timeout"], 5)
        self.assertIsNone(run.call_args.kwargs["binds"])
