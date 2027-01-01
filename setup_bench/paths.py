"""Locations that the benchmark uses.

Each location has an environment variable, so that the tests can use temporary folders.
"""

import json
import os
import re
import shutil
from pathlib import Path

# The real home folder of the user. The sandbox gives each session a different HOME.
HOME = Path(os.environ.get("SETUP_BENCH_REAL_HOME", str(Path.home())))
# The live Claude Code config folder and the user file with the MCP servers.
LIVE = Path(os.environ.get("SETUP_BENCH_LIVE", str(HOME / ".claude")))
LIVE_JSON = Path(os.environ.get("SETUP_BENCH_LIVE_JSON", str(HOME / ".claude.json")))
# The repository (task files, arm files, documents).
REPO = Path(__file__).resolve().parent.parent
# The task files. An end-to-end test uses a small set of tasks from a different folder.
TASKS = Path(os.environ.get("SETUP_BENCH_TASKS", str(REPO / "tasks")))
# The arm files. An end-to-end test uses its own arms from a different folder.
ARMS = Path(os.environ.get("SETUP_BENCH_ARMS", str(REPO / "arms")))
# Results that must stay: baselines, gate records, A/B results.
DATA = Path(os.environ.get("SETUP_BENCH_DATA", str(HOME / ".local/share/setup-bench")))
# Data that the benchmark can make again: templates, fixtures, sandbox folders.
CACHE = Path(os.environ.get("SETUP_BENCH_CACHE", str(HOME / ".cache/setup-bench")))
# The memory folder of the sessions that start in the home folder.
LIVE_MEMORY = LIVE / "projects" / re.sub(r"[^A-Za-z0-9]", "-", str(HOME)) / "memory"

# Paths inside the sandbox. They are the same for each run, so that the prompt cache and the
# token counts do not change with the name of a run folder.
SB_ROOT = "/tmp/sb"
SB_HOME = SB_ROOT + "/home"
SB_WORK = SB_ROOT + "/work"
SB_SHIMS = SB_ROOT + "/shims"
SB_CONFIG = SB_HOME + "/.claude"
SB_PROJECT = "-tmp-sb-work"

CLAUDE_BIN = os.environ.get("SETUP_BENCH_CLAUDE") or shutil.which("claude") or "claude"


def save_json(f: Path, value: object) -> None:
    """Write a JSON file. If the write fails or stops, the old file stays complete."""
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f"{f.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=1) + "\n")
    tmp.rename(f)
