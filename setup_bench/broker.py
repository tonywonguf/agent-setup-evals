"""Do the commands of one session in one container.

The session is in the sandbox and must do its commands in the container of its issue. The
Podman API socket can do much more: with it, a program can control each container of the
user and read the files of the computer. Thus the session does not get that socket. It gets
the socket of a broker. A broker does one thing: it does a command line in the container that
it got at its start. The session cannot give a container name or an option of podman.

The session is not trusted. Thus a command line has a size limit, and the number of
connections at one time has a limit.

The client is the program `benv` of the session (CLIENT). For each command, it makes one
connection:
1. It sends one byte together with its stdout and its stderr (file descriptors).
2. It sends the command line and closes its side for writing.
3. It reads the exit code of the command as decimal text.
The output of the command goes directly to the files of the client.

If the client stops, the broker stops the command. A kill of the podman process stops only
that process: the command in the container continues. Thus each command gets a mark in its
environment, and the broker stops all processes in the container that have this mark. A
process that removes the mark from its environment continues. The caller must stop such a
process before it uses the files of the container (swe.py does this).
"""

import contextlib
import json
import os
import secrets
import select
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path

# The largest command line, in bytes. Linux gives one argument of a program 128 KiB, and
# this value includes the zero byte at its end.
MAX_LINE = 128 * 1024 - 1
# The number of connections that the broker has at one time. The next client waits.
MAX_CLIENTS = 32
# The time that a client has for each part of its request, in seconds.
REQUEST_SECONDS = 30
# The time that the broker uses to stop a command in the container, in seconds.
STOP_SECONDS = 20
MARK = "SETUP_BENCH_BENV"
# This script stops each process that has the text $1 as one variable of its environment.
# A process can start a new process during a pass, thus the last pass must find no process.
STOP = """for pass in 1 2 3 4 5 6 7 8 9 10; do
  found=
  for file in $(grep -lszxF -- "$1" /proc/[0-9]*/environ); do
    found=1
    file=${file#/proc/}
    kill -9 "${file%/environ}" 2>/dev/null
  done
  [ "$found" ] || exit 0
  sleep 0.05
done
"""

CLIENT = """#!/usr/bin/python3 -I
# Do a command in the Python environment of the project (the container).
import socket
import sys

line = " ".join(sys.argv[1:]).encode(errors="surrogateescape")
if len(line) > @MAX_LINE@:
    sys.exit("benv: the command line has more than @MAX_LINE@ bytes. Put it in a file.")
link = socket.socket(socket.AF_UNIX)
try:
    link.connect(@SOCKET@)
    socket.send_fds(link, [b"."], [1, 2])
    link.sendall(line)
    link.shutdown(socket.SHUT_WR)
    code = link.makefile().read()
except OSError as e:
    sys.exit(f"benv: no connection to the container: {e}")
sys.exit(int(code) if code else "benv: the command in the container gave no exit code")
"""


class Broker:
    """A server for the commands of one session. `close` stops it and its commands."""

    def __init__(self, enter: list, shell: list) -> None:
        """`enter` is the command that starts a program in the container, for example
        `podman exec NAME`. `shell` is the program that gets the line of the client as its
        last argument."""
        self.enter = enter
        self.shell = shell
        # Only this user can open the folder. The path is short, because the path of a
        # socket has a limit of 107 bytes.
        self._folder = tempfile.TemporaryDirectory(prefix="sb-benv-")
        self.path = Path(self._folder.name) / "benv.sock"
        # `_change` guards the number of commands and the flag for the close.
        self._change = threading.Condition()
        self._running = 0
        self._closed = False
        self._slots = threading.BoundedSemaphore(MAX_CLIENTS)
        self._server = socket.socket(socket.AF_UNIX)
        self._server.bind(str(self.path))
        self._server.listen(16)
        self._thread = threading.Thread(target=self._accept, daemon=True)
        self._thread.start()

    def close(self) -> None:
        """Stop the server and wait until each command is stopped."""
        with self._change:
            # The thread of each command sees this value and stops its command.
            self._closed = True
        # A shutdown wakes the thread that waits for a connection. A close does not do that.
        with contextlib.suppress(OSError):
            self._server.shutdown(socket.SHUT_RDWR)
        self._server.close()
        with self._change:
            self._change.wait_for(lambda: not self._running, STOP_SECONDS * 2)
        self._folder.cleanup()

    def _accept(self) -> None:
        while True:
            self._slots.acquire()
            try:
                link, _ = self._server.accept()
            except OSError:
                return
            link.settimeout(REQUEST_SECONDS)
            threading.Thread(target=self._serve, args=(link,), daemon=True).start()

    def _serve(self, link: socket.socket) -> None:
        fds: list = []
        # A client that stops too early is not a fault of the broker. A line with a zero byte
        # is a ValueError. Such a client gets no exit code.
        with link, contextlib.suppress(OSError, ValueError):
            try:
                _byte, fds, _flags, _address = socket.recv_fds(link, 1, 2)
                if len(fds) == 2:
                    line = link.makefile("rb").read(MAX_LINE + 1)
                    if len(line) <= MAX_LINE:
                        link.sendall(str(self._do(link, line, *fds)).encode())
            finally:
                self._slots.release()
                for fd in fds:
                    os.close(fd)

    def _do(self, link: socket.socket, line: bytes, out: int, err: int) -> int:
        """Do one command line. Give its exit code, as a shell gives it."""
        mark = f"{MARK}={secrets.token_hex(16)}"
        with self._change:
            if self._closed:
                raise OSError("the broker is closed")
            proc = subprocess.Popen(
                [*self.enter, "env", mark, *self.shell, line],
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
            )
            self._running += 1
        try:
            gone = select.poll()
            # With no event in the mask, poll shows only the end of the connection.
            gone.register(link, 0)
            while proc.poll() is None:
                if gone.poll(50) or self._closed:
                    self._stop(proc, mark)
        finally:
            with self._change:
                self._running -= 1
                self._change.notify_all()
        return proc.returncode if proc.returncode >= 0 else 128 - proc.returncode

    def _stop(self, proc: subprocess.Popen, mark: str) -> None:
        """Stop the command with this mark in the container. Then `proc` ends by itself."""
        end = time.monotonic() + STOP_SECONDS
        while proc.poll() is None and time.monotonic() < end:
            # The command is possibly not in the container yet, thus one try is not sufficient.
            with contextlib.suppress(subprocess.TimeoutExpired):
                subprocess.run(
                    [*self.enter, "sh", "-c", STOP, "stop", mark],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=STOP_SECONDS / 2,
                    check=False,
                )
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(0.2)
        # The container gives no answer. Only the process on the computer can be stopped.
        proc.kill()
        proc.wait()


def client(socket_path: str) -> str:
    """Give the text of the program that a session uses. `socket_path` is the path of the
    socket of the broker in the sandbox."""
    text = CLIENT.replace("@MAX_LINE@", str(MAX_LINE))
    return text.replace("@SOCKET@", json.dumps(socket_path))
