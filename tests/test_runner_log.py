"""Component tests of the log of a job (runner.log).

A log line goes to the screen and to the file `log.txt` of the experiment.
"""

import contextlib
import io
import os
import select
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from setup_bench import runner

REPO = Path(__file__).resolve().parent.parent
# The child process writes one log line. Then it waits for the end of its input.
CHILD = (
    "import sys; from pathlib import Path; from setup_bench import runner; "
    "runner.log(Path(sys.argv[1]), 'first line'); sys.stdin.read()"
)
# The time limit for the log line of the child process, in seconds. The line comes much
# earlier. The limit is long, because a computer with much load starts a process slowly.
LIMIT = 60


class Log(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.exp = Path(tmp.name)

    def test_a_line_goes_to_the_screen_and_to_the_file_with_its_time(self):
        screen = io.StringIO()
        with contextlib.redirect_stdout(screen):
            runner.log(self.exp, "start: 3 runs to do")
            runner.log(self.exp, "done")
        lines = screen.getvalue().splitlines()
        self.assertEqual((self.exp / "log.txt").read_text().splitlines(), lines)
        self.assertEqual([line[20:] for line in lines], ["start: 3 runs to do", "done"])
        for line in lines:
            self.assertRegex(line[:20], r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d $")

    def test_a_line_comes_at_once_when_the_output_is_a_pipe(self):
        # Python keeps the output to a pipe or to a file in a buffer. A job in the background
        # has such an output, and a person reads the progress of the job there. Thus a log
        # line must not stay in the buffer.
        child = subprocess.Popen(
            [sys.executable, "-c", CHILD, str(self.exp)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            cwd=REPO,
            env={"PATH": "/usr/bin:/bin", "HOME": str(self.exp)},
        )
        self.addCleanup(child.stdout.close)
        self.addCleanup(child.wait)
        self.addCleanup(child.stdin.close)
        # The input of the child is open, thus the child is in operation at this time.
        ready, _, _ = select.select([child.stdout], [], [], LIMIT)
        self.assertTrue(ready, f"no log line after {LIMIT} seconds")
        line = os.read(child.stdout.fileno(), 200).decode()
        self.assertEqual(line[20:], "first line\n")
