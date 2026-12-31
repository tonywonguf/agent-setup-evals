"""Stand-in for the module run_bench of the SWE-bench harness (tests of setup_bench/swe.py).

This file has the names that setup_bench/swe.py uses, with the parameters of the real module.
It starts no container. Each function adds one item to CALLS.

A component test changes the values below to change a result. An end-to-end test cannot do
that, because the command is a different process. Thus the file control.json in the folder
of this file can set the same values.
"""

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

WORK = Path("/no/such/work")
# The environment of the grader process (in the real module: os.environ plus the podman configuration).
PODMAN_ENV = {"PYTHONPATH": "/an/earlier/folder"}
CALLS: list = []
# The results that a test can change.
GRADE: dict = {"resolved": True}
PREPARE_ERROR = ""
GRADE_ERROR = ""
# With this value, an issue is resolved only if the patch has the word "fixed".
GRADE_BY_PATCH = False
# A file that gets one line with the name of each call.
CALLS_FILE = ""

_control = Path(__file__).with_name("control.json")
if _control.is_file():
    globals().update(json.loads(_control.read_text()))


def note(*call) -> None:
    CALLS.append(call)
    if CALLS_FILE:
        with open(CALLS_FILE, "a") as f:
            f.write(call[0] + "\n")


class InfraError(RuntimeError):
    """A fault of the computer or of Podman."""


@dataclass
class Workspace:
    root: Path
    container: str

    @property
    def testbed(self) -> Path:
        return self.root / "testbed"

    @property
    def run(self) -> Path:
        return self.root / "bin" / "benv"


def sh(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    note("sh", cmd)
    return subprocess.run(cmd, text=True, capture_output=True, check=False, **kw)


def wait_for_room() -> dict:
    note("wait_for_room")
    return {}


def prepare(inst: dict, name: str) -> Workspace:
    note("prepare", inst["instance_id"], name, WORK)
    if PREPARE_ERROR:
        raise InfraError(PREPARE_ERROR)
    ws = Workspace(WORK / inst["instance_id"] / name, f"bench-{name}")
    ws.testbed.mkdir(parents=True)
    # The stand-in for podman reads the folder that the container shares.
    Path(__file__).with_name(f"{ws.container}.testbed").write_text(str(ws.testbed))
    ws.run.parent.mkdir()
    ws.run.write_text("#!/usr/bin/env bash\nexec podman exec (the harness command)\n")
    # Only the owner can read this file, so that a test sees the mode that swe.py sets.
    ws.run.chmod(0o600)
    return ws


def patch_of(ws: Workspace, base: str) -> str:
    """The function of the real harness. It starts git on the computer, in a folder that the
    session can write. Thus setup-bench must not use it."""
    note("patch_of", ws.container, base)
    sh(["git", "-C", str(ws.testbed), "add", "-A"])
    return sh(["git", "-C", str(ws.testbed), "diff", "--cached", base]).stdout


def podman(*args: str, check: bool = True) -> str:
    note("podman", *args, check)
    return ""


def cleanup(ws: Workspace) -> None:
    """The function of the real harness. The path of the folder has names that the session can
    change into links. Thus setup-bench must not use it."""
    note("cleanup", ws.container)
    shutil.rmtree(ws.root, ignore_errors=True)


def base_prompt(inst: dict, ws: Workspace) -> str:
    note("base_prompt", inst["instance_id"])
    issue = inst["problem_statement"]
    return f"Fix the issue of {inst['instance_id']} in {ws.testbed}.\n{issue}"


def grade_checked(inst: dict, label: str, patch: str, out: Path) -> dict:
    note("grade_checked", inst["instance_id"], label, patch, out)
    if GRADE_ERROR:
        raise InfraError(GRADE_ERROR)
    if GRADE_BY_PATCH:
        return {"resolved": "fixed" in patch, "label": label}
    return dict(GRADE)
