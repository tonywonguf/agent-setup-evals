"""Component tests of the locations (setup_bench/paths.py).

The module reads the environment when Python loads it. Thus each test starts a new Python
process with a given environment and reads the locations from its output.
"""

import json
import subprocess
import sys
import shutil
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
NAMES = (
    "HOME",
    "LIVE",
    "LIVE_JSON",
    "REPO",
    "TASKS",
    "ARMS",
    "DATA",
    "CACHE",
    "LIVE_MEMORY",
    "CLAUDE_BIN",
)
SCRIPT = (
    "import json; from setup_bench import paths; "
    f"print(json.dumps({{k: str(getattr(paths, k)) for k in {NAMES!r}}}))"
)


def locations(**env) -> dict:
    done = subprocess.run(
        [sys.executable, "-c", SCRIPT],
        capture_output=True,
        text=True,
        check=True,
        cwd=REPO,
        env={"PATH": "/usr/bin:/bin", **env},
    )
    return json.loads(done.stdout)


class Locations(unittest.TestCase):
    def test_with_no_other_name_each_location_comes_from_the_home_folder(self):
        self.assertEqual(
            locations(HOME="/home/someone"),
            {
                "HOME": "/home/someone",
                "LIVE": "/home/someone/.claude",
                "LIVE_JSON": "/home/someone/.claude.json",
                "REPO": str(REPO),
                "TASKS": str(REPO / "tasks"),
                "ARMS": str(REPO / "arms"),
                "DATA": "/home/someone/.local/share/setup-bench",
                "CACHE": "/home/someone/.cache/setup-bench",
                # Claude Code makes the name of this folder from the path of the home folder.
                "LIVE_MEMORY": "/home/someone/.claude/projects/-home-someone/memory",
                "CLAUDE_BIN": shutil.which("claude", path="/usr/bin:/bin") or "claude",
            },
        )

    def test_the_memory_folder_has_a_dash_for_each_special_character(self):
        self.assertEqual(
            locations(HOME="/home/john.doe_2")["LIVE_MEMORY"],
            "/home/john.doe_2/.claude/projects/-home-john-doe-2/memory",
        )

    def test_each_location_has_an_environment_name(self):
        got = locations(
            HOME="/home/someone",
            SETUP_BENCH_REAL_HOME="/real/home",
            SETUP_BENCH_LIVE="/x/live",
            SETUP_BENCH_LIVE_JSON="/x/live.json",
            SETUP_BENCH_TASKS="/x/tasks",
            SETUP_BENCH_ARMS="/x/arms",
            SETUP_BENCH_DATA="/x/data",
            SETUP_BENCH_CACHE="/x/cache",
            SETUP_BENCH_CLAUDE="/x/bin/claude",
        )
        self.assertEqual(
            got,
            {
                "HOME": "/real/home",
                "LIVE": "/x/live",
                "LIVE_JSON": "/x/live.json",
                "REPO": str(REPO),
                "TASKS": "/x/tasks",
                "ARMS": "/x/arms",
                "DATA": "/x/data",
                "CACHE": "/x/cache",
                # The memory folder is in the given live folder, with the name of the real
                # home folder.
                "LIVE_MEMORY": "/x/live/projects/-real-home/memory",
                "CLAUDE_BIN": "/x/bin/claude",
            },
        )

    def test_the_real_home_folder_gives_the_other_locations(self):
        got = locations(HOME="/sandbox/home", SETUP_BENCH_REAL_HOME="/real/home")
        self.assertEqual(
            (got["LIVE"], got["DATA"], got["CACHE"]),
            (
                "/real/home/.claude",
                "/real/home/.local/share/setup-bench",
                "/real/home/.cache/setup-bench",
            ),
        )


class SandboxPaths(unittest.TestCase):
    def test_the_paths_in_the_sandbox_are_the_same_for_each_run(self):
        # Thus the prompt cache and the token counts do not change with the run folder.
        from setup_bench import paths

        self.assertEqual(
            (paths.SB_ROOT, paths.SB_HOME, paths.SB_WORK, paths.SB_SHIMS),
            ("/tmp/sb", "/tmp/sb/home", "/tmp/sb/work", "/tmp/sb/shims"),
        )
        self.assertEqual(paths.SB_CONFIG, "/tmp/sb/home/.claude")
        # Claude Code makes this project name from the work folder.
        self.assertEqual(
            paths.SB_PROJECT, "-" + paths.SB_WORK.strip("/").replace("/", "-")
        )
