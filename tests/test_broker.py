"""Tests of the broker: the commands of one session go only to one container.

A small script takes the place of podman. The class `InSandbox` uses the real sandbox. The
class `RealPodman` uses real containers. It starts only with SETUP_BENCH_PODMAN_TEST=1.
"""

import os
import shutil
import socket
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from setup_bench import broker, paths, sandbox

RUNTIME = Path(f"/run/user/{os.getuid()}")
# This program takes the place of `podman exec NAME`. As with podman, a kill of this process
# does not stop the program that it started.
ENTER = """#!/bin/sh
echo "$1" >> "$0.log"
shift
"$@" <&0 &
wait $!
"""
SHELL = ["sh", "-c", 'eval "$1"', "benv"]


def until(ok, seconds: float = 10) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        if ok():
            return True
        time.sleep(0.02)
    return False


class BrokerCase(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="sb-broker-")).resolve()
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        self.enter = self.dir / "enter"
        self.enter.write_text(ENTER)
        self.enter.chmod(0o755)
        self.broker = broker.Broker([str(self.enter), "box-1"], SHELL)
        self.addCleanup(self.broker.close)
        self.benv = self.dir / "benv"
        self.benv.write_text(broker.client(str(self.broker.path)))
        self.benv.chmod(0o755)

    def start(self, *args, **options):
        return subprocess.Popen(
            [str(self.benv), *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            **options,
        )

    def do(self, *args) -> tuple:
        proc = self.start(*args)
        out, err = proc.communicate(timeout=30)
        return proc.returncode, out, err


class Commands(BrokerCase):
    def test_the_output_the_errors_and_the_exit_code_go_to_the_session(self):
        self.assertEqual(
            self.do("echo out; echo err >&2; exit 3"), (3, "out\n", "err\n")
        )
        self.assertEqual(self.do("true"), (0, "", ""))

    def test_the_arguments_become_one_command_line(self):
        self.assertEqual(self.do("echo", "a", "é", "&&", "echo", "b")[1], "a é\nb\n")

    def test_a_command_that_a_signal_stopped_has_the_exit_code_of_a_shell(self):
        self.assertEqual(self.do("kill -9 $$")[0], 137)

    def test_a_command_gets_an_empty_input(self):
        # The input of this process has text. The command must not read it.
        reader, writer = os.pipe()
        os.write(writer, b"the input of the benchmark\n")
        os.close(writer)
        kept = os.dup(0)
        self.addCleanup(os.close, kept)
        self.addCleanup(os.dup2, kept, 0)
        os.dup2(reader, 0)
        os.close(reader)
        self.assertEqual(self.do("cat; echo end"), (0, "end\n", ""))

    def test_a_long_command_line_is_complete(self):
        self.assertEqual(
            self.do("printf %s " + "x" * 100_000 + " | wc -c")[1], "100000\n"
        )

    def test_the_largest_command_line(self):
        self.assertEqual(broker.MAX_LINE, 131071)
        line = "echo ok #"
        line += "x" * (broker.MAX_LINE - len(line))
        self.assertEqual(self.do(line), (0, "ok\n", ""))
        code, out, err = self.do("echo a; " + line[8:], "x" * 8)
        self.assertEqual((code, out), (1, ""))
        self.assertIn("has more than 131071 bytes", err)

    def test_the_output_comes_while_the_command_operates(self):
        proc = self.start("echo first; sleep 30")
        self.addCleanup(proc.communicate)
        self.addCleanup(proc.kill)
        self.assertEqual(proc.stdout.readline(), "first\n")

    def test_two_commands_can_operate_at_the_same_time(self):
        flag = self.dir / "flag"
        proc = self.start(f"while [ ! -e {flag} ]; do sleep 0.02; done; echo seen")
        self.assertEqual(self.do(f"touch {flag}")[0], 0)
        self.assertEqual(proc.communicate(timeout=30)[0], "seen\n")

    def test_the_session_cannot_select_a_container(self):
        # Each option and each name is only text of the command line in the container.
        for args in (("--help",), ("-w", "/", "box-2", "true"), ("box-2",), ()):
            self.do(*args)
        log = (self.dir / "enter.log").read_text()
        self.assertEqual(log, "box-1\n" * 4)


class Lifetime(BrokerCase):
    def child(self, proc) -> int:
        """Give the process ID of a command that prints it and then waits."""
        self.addCleanup(proc.communicate)
        self.addCleanup(proc.kill)
        return int(proc.stdout.readline())

    def gone(self, pid: int) -> bool:
        return until(lambda: not Path(f"/proc/{pid}").exists())

    def test_a_command_stops_when_its_client_stops(self):
        proc = self.start("echo $$; exec sleep 30")
        pid = self.child(proc)
        self.assertTrue(Path(f"/proc/{pid}").exists())
        proc.kill()
        self.assertTrue(self.gone(pid), "the command continues")

    def test_all_processes_of_a_command_stop_when_its_client_stops(self):
        # The second process has its own session, and its parent stopped.
        proc = self.start("setsid sleep 30 & echo $!; echo $$; exec sleep 30")
        pids = [self.child(proc), int(proc.stdout.readline())]
        other = self.start("echo $$; exec sleep 30")
        kept = self.child(other)
        proc.kill()
        for pid in pids:
            self.assertTrue(self.gone(pid), "the command continues")
        # The command of a different client continues.
        self.assertTrue(Path(f"/proc/{kept}").exists())

    def test_a_command_that_starts_after_its_client_stopped_also_stops(self):
        # The start of a program in a container takes time.
        slow = self.enter.read_text().replace("shift", "shift; [ $1 = sh ] || sleep 1")
        self.enter.write_text(slow)
        pid = self.dir / "pid"
        proc = self.start(f"echo $$ > {pid}; exec sleep 30")
        self.assertTrue(until((self.dir / "enter.log").exists))
        proc.kill()
        proc.communicate()
        self.assertTrue(until(lambda: self.broker._running == 0))
        # If the command came into operation, it is stopped now.
        if pid.exists() and pid.read_text().strip():
            self.assertTrue(self.gone(int(pid.read_text())))

    def test_a_container_that_gives_no_answer_does_not_hold_the_broker(self):
        self.enterContext(mock.patch.object(broker, "STOP_SECONDS", 0.5))
        # This program does not stop the command. It hangs one time, then it gives an error.
        hang = f"[ $1 = sh ] && {{ mkdir {self.dir}/one && exec sleep 30; exit 1; }}"
        self.enter.write_text(self.enter.read_text().replace("shift", "shift; " + hang))
        proc = self.start("echo $$; exec sleep 30")
        pid = self.child(proc)
        self.addCleanup(subprocess.run, ["kill", str(pid)], check=False)
        started = time.monotonic()
        self.broker.close()
        self.assertEqual(self.broker._running, 0)
        self.assertLess(time.monotonic() - started, 10)
        self.assertEqual(proc.wait(10), 137)

    def test_a_request_that_is_too_large_gets_no_command_and_no_memory(self):
        with socket.socket(socket.AF_UNIX) as link:
            link.settimeout(10)
            link.connect(str(self.broker.path))
            with open(os.devnull, "wb") as out:
                socket.send_fds(link, [b"."], [out.fileno(), out.fileno()])
            part, sent = b"x" * 65536, 0
            # The broker closes the connection and does not read the full request.
            with self.assertRaises((BrokenPipeError, ConnectionResetError)):
                while sent < 64 * 1024 * 1024:
                    sent += link.send(part)
        self.assertLess(sent, 4 * 1024 * 1024)
        self.assertEqual(self.do("echo ok"), (0, "ok\n", ""))
        self.assertEqual((self.dir / "enter.log").read_text(), "box-1\n")

    def test_a_line_with_a_zero_byte_starts_no_command(self):
        with socket.socket(socket.AF_UNIX) as link:
            link.settimeout(10)
            link.connect(str(self.broker.path))
            with open(os.devnull, "wb") as out:
                socket.send_fds(link, [b"."], [out.fileno(), out.fileno()])
            link.sendall(b"echo a\0b")
            link.shutdown(socket.SHUT_WR)
            self.assertEqual(link.recv(10), b"")
        self.assertEqual(self.broker._running, 0)
        self.assertEqual(self.do("echo ok"), (0, "ok\n", ""))

    def test_close_stops_the_commands_and_removes_the_socket(self):
        proc = self.start("echo $$; exec sleep 30")
        pid = self.child(proc)
        self.broker.close()
        self.assertTrue(self.gone(pid), "the command continues")
        self.assertFalse(self.broker.path.parent.exists())
        code, out, err = self.do("echo no")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("benv: no connection to the container: ", err)
        # A second close is not an error.
        self.broker.close()

    def test_close_ends_the_thread_of_the_server(self):
        thread = self.broker._thread
        self.assertTrue(thread.is_alive())
        self.broker.close()
        thread.join(10)
        self.assertFalse(thread.is_alive())

    def test_a_command_line_that_ends_after_the_close_starts_no_command(self):
        with socket.socket(socket.AF_UNIX) as link:
            link.settimeout(10)
            link.connect(str(self.broker.path))
            with open(os.devnull, "wb") as out:
                socket.send_fds(link, [b"."], [out.fileno(), out.fileno()])
            # The answer to a second command shows that the broker has the first connection.
            self.assertEqual(self.do("true")[0], 0)
            log = self.dir / "enter.log"
            log.unlink()
            self.broker.close()
            link.sendall(b"echo no")
            link.shutdown(socket.SHUT_WR)
            self.assertEqual(link.recv(10), b"")
        self.assertFalse(log.exists())

    def test_a_client_that_sends_no_files_gets_no_command(self):
        for data in (b"", b"."):
            with socket.socket(socket.AF_UNIX) as link:
                link.settimeout(10)
                link.connect(str(self.broker.path))
                link.sendall(data)
                link.shutdown(socket.SHUT_WR)
                self.assertEqual(link.recv(10), b"")
        self.assertFalse((self.dir / "enter.log").exists())
        self.assertEqual(self.do("echo ok"), (0, "ok\n", ""))

    def test_the_files_of_the_clients_do_not_stay_open(self):
        self.do("true")
        fds = Path("/proc/self/fd")
        before = len(list(fds.iterdir()))
        for _ in range(5):
            self.do("true")
        self.assertTrue(until(lambda: len(list(fds.iterdir())) <= before))

    def test_only_the_user_can_open_the_folder_of_the_socket(self):
        self.assertEqual(self.broker.path.parent.stat().st_mode & 0o777, 0o700)
        self.assertLess(len(str(self.broker.path)), 108)


class Clients(unittest.TestCase):
    """The limits for the connections of one session."""

    def setUp(self):
        self.enterContext(mock.patch.object(broker, "MAX_CLIENTS", 2))
        self.enterContext(mock.patch.object(broker, "REQUEST_SECONDS", 1))
        self.broker = broker.Broker(["env"], SHELL)
        self.addCleanup(self.broker.close)

    def link(self):
        link = socket.socket(socket.AF_UNIX)
        self.addCleanup(link.close)
        link.settimeout(10)
        link.connect(str(self.broker.path))
        return link

    def ask(self, link, line=b"exit 7"):
        with open(os.devnull, "wb") as out:
            socket.send_fds(link, [b"."], [out.fileno(), out.fileno()])
        link.sendall(line)
        link.shutdown(socket.SHUT_WR)

    def test_the_next_client_waits_until_a_connection_ends(self):
        first, second, third = self.link(), self.link(), self.link()
        self.ask(third)
        third.settimeout(0.3)
        with self.assertRaises(TimeoutError):
            third.recv(10)
        first.close()
        third.settimeout(10)
        self.assertEqual(third.recv(10), b"7")
        second.close()

    def test_a_client_that_sends_nothing_loses_its_connection(self):
        started = time.monotonic()
        links = [self.link(), self.link()]
        last = self.link()
        self.ask(last)
        self.assertEqual(last.recv(10), b"7")
        self.assertEqual([link.recv(10) for link in links], [b"", b""])
        self.assertGreater(time.monotonic() - started, 0.8)

    def test_each_connection_gives_its_place_back(self):
        for _ in range(5):
            link = self.link()
            self.ask(link)
            self.assertEqual(link.recv(10), b"7")


@unittest.skipUnless(shutil.which("bwrap"), "the sandbox program bwrap is necessary")
class InSandbox(BrokerCase):
    """The session is in the real sandbox and gets only the socket of the broker."""

    INNER = paths.SB_ROOT + "/benv.sock"

    def setUp(self):
        super().setUp()
        home = self.dir / "home"
        (home / ".claude").mkdir(parents=True)
        self.enterContext(mock.patch.object(paths, "HOME", home))
        template = self.dir / "template"
        template.mkdir()
        self.run_dir = self.dir / "run"
        sandbox.prepare_run(self.run_dir, template)
        tool = self.run_dir / "work" / "benv"
        tool.write_text(broker.client(self.INNER))
        tool.chmod(0o755)

    def sh(self, script: str) -> dict:
        return sandbox.shell(
            self.run_dir,
            script,
            path_env="",
            binds=[(str(self.broker.path), self.INNER)],
        )

    def test_a_session_does_a_command_through_the_broker(self):
        res = self.sh("./benv 'echo in the box; exit 4'")
        self.assertEqual((res["rc"], res["stdout"]), (4, "in the box\n"))
        self.assertEqual((self.dir / "enter.log").read_text(), "box-1\n")

    @unittest.skipUnless(os.access(RUNTIME, os.W_OK), "no runtime folder")
    def test_a_socket_in_the_runtime_folder_is_not_in_the_sandbox(self):
        # The Podman API socket of the harness is in this folder.
        folder = Path(tempfile.mkdtemp(prefix="sb-broker-", dir=RUNTIME))
        self.addCleanup(shutil.rmtree, folder)
        with socket.socket(socket.AF_UNIX) as server:
            server.bind(str(folder / "bench.sock"))
            res = self.sh(f"ls -A {RUNTIME}; test -e {folder}/bench.sock; echo $?")
        self.assertNotIn(folder.name, res["stdout"])
        self.assertTrue(res["stdout"].endswith("1\n"), res)


@unittest.skipUnless(
    os.environ.get("SETUP_BENCH_PODMAN_TEST"), "it starts real containers"
)
class RealPodman(InSandbox):
    """A real Podman service with two containers. It is not a part of the usual tests."""

    IMAGE = "docker.io/library/debian:trixie-slim"

    def podman(self, *args) -> str:
        return subprocess.run(
            ["podman", *args], capture_output=True, text=True, check=True, timeout=60
        ).stdout

    def setUp(self):
        super().setUp()
        folder = Path(tempfile.mkdtemp(prefix="sb-podman-", dir=RUNTIME))
        self.addCleanup(shutil.rmtree, folder, ignore_errors=True)
        self.sock = folder / "bench.sock"
        service = subprocess.Popen(
            ["podman", "system", "service", "--time=0", f"unix://{self.sock}"]
        )
        self.addCleanup(service.wait)
        self.addCleanup(service.terminate)
        self.assertTrue(until(self.sock.exists))
        self.names = [f"{folder.name}-{n}" for n in ("mine", "other")]
        # The first container shares its folder /testbed with the computer, as the harness
        # does it. The session has the same folder in its sandbox.
        self.testbed = self.run_dir / "work" / "testbed"
        self.testbed.mkdir()
        for name in self.names:
            self.addCleanup(self.podman, "rm", "-f", "-t", "0", name)
            self.podman(
                *("run", "-d", "--pull=never", "--network=none", "--name", name),
                *(("-v", f"{self.testbed}:/testbed") if name == self.names[0] else ()),
                *(self.IMAGE, "sleep", "300"),
            )
            self.podman("exec", name, "sh", "-c", f"echo {name} > /name")
        self.broker.enter = [
            *("podman", "--remote", "--url", f"unix://{self.sock}", "exec"),
            self.names[0],
        ]

    def test_a_session_does_a_command_through_the_broker(self):
        res = self.sh("./benv 'cat /name; echo err >&2; exit 4'")
        self.assertEqual((res["rc"], res["stdout"]), (4, self.names[0] + "\n"), res)
        self.assertIn("err\n", res["stderr"])

    def test_the_session_cannot_list_or_use_the_other_container(self):
        # The same request works on the computer. Thus the socket and the names are correct.
        url = f"/usr/bin/podman --remote --url unix://{self.sock}"
        seen = subprocess.run(
            f"{url} ps", shell=True, capture_output=True, text=True, check=True
        )
        self.assertIn(self.names[1], seen.stdout)
        for command in (
            f"{url} ps -a",
            f"{url} exec {self.names[1]} cat /name",
            f"/usr/bin/podman --remote --url unix://{self.INNER} ps -a",
            "/usr/bin/podman ps -a",
            f"./benv podman exec {self.names[1]} cat /name",
            "./benv podman ps -a",
        ):
            with self.subTest(command=command):
                res = self.sh(f"timeout 20 {command}")
                self.assertNotIn(self.names[1], res["stdout"], res)

    def test_the_session_cannot_add_a_volume_to_its_container(self):
        secret = self.dir / "secret.txt"
        secret.write_text("SECRET-1\n")
        for command in (
            f"./benv -v {self.dir}:/host cat /host/secret.txt",
            f"./benv --volume={self.dir}:/host {self.names[0]} cat /host/secret.txt",
            f"./benv podman run --rm -v {self.dir}:/host {self.IMAGE} cat /host/secret.txt",
            f"./benv 'mount --bind {self.dir} /mnt; cat /mnt/secret.txt'",
            f"./benv cat {secret}",
        ):
            with self.subTest(command=command):
                res = self.sh(command)
                self.assertNotEqual(res["rc"], 0)
                self.assertNotIn("SECRET-1", res["stdout"] + res["stderr"])
        # The container has only the volume of its start.
        mounts = "{{range .Mounts}}{{.Destination}} {{end}}"
        got = self.podman("inspect", "--format", mounts, self.names[0])
        self.assertEqual(got.split(), ["/testbed"])

    def test_a_link_in_the_volume_gives_no_file_of_the_computer(self):
        secret = self.dir / "secret.txt"
        secret.write_text("SECRET-1\n")
        # The session makes a link to a file and to a folder of the computer.
        self.assertEqual(
            self.sh(f"cd testbed && ln -s {secret} file && ln -s {self.dir} folder")[
                "rc"
            ],
            0,
        )
        for command in (
            "cat /testbed/file",
            "cp -L /testbed/file /testbed/copy",
            "cp -rL /testbed/folder /testbed/copies",
            "tar -chf /testbed/all.tar -C /testbed file folder",
        ):
            with self.subTest(command=command):
                res = self.sh(f"./benv '{command}'")
                self.assertNotEqual(res["rc"], 0, res)
        self.sh("./benv 'echo changed > /testbed/file; rm -rf /testbed/folder/'")
        self.assertEqual(secret.read_text(), "SECRET-1\n")
        for f in self.testbed.iterdir():
            if f.is_file() and not f.is_symlink():
                self.assertNotIn(b"SECRET-1", f.read_bytes(), f)

    def beats(self) -> bool:
        """Give True if the command continues to write its file."""
        time.sleep(0.5)
        before = (self.testbed / "beat").read_text()
        time.sleep(1)
        return (self.testbed / "beat").read_text() != before

    def test_a_command_in_the_container_stops_when_its_client_stops(self):
        line = "while :; do date +%N > /testbed/beat; sleep 0.1; done"
        # One loop is the command. The other loop has its own session.
        proc = self.start(f"setsid sh -c '{line}' & {line}")
        self.addCleanup(proc.communicate)
        self.assertTrue(until((self.testbed / "beat").exists))
        self.assertTrue(self.beats())
        proc.kill()
        self.assertTrue(until(lambda: self.broker._running == 0, 30))
        self.assertFalse(self.beats(), "the command continues in the container")

    def test_close_stops_a_command_in_the_container(self):
        proc = self.start("while :; do date +%N > /testbed/beat; sleep 0.1; done")
        self.addCleanup(proc.communicate)
        self.assertTrue(until((self.testbed / "beat").exists))
        self.broker.close()
        self.assertFalse(self.beats(), "the command continues in the container")


if __name__ == "__main__":
    unittest.main()
