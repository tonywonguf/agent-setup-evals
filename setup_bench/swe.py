"""The SWE-bench tier (quality = the hidden tests of the issue pass).

This tier uses the parts of the external SWE-bench runner that do not start an agent:
  the dataset, the workspace with its container, the grader, and the lock that permits
  only one SWE-bench job at a time.
The agent session is in the sandbox of setup-bench, as in the other tiers. The session
reaches the container of the issue only through the command `benv`. A broker outside the
sandbox does the commands of `benv` (setup_bench/broker.py). The session does not get the
Podman API socket, because that socket can control each container of the user.

The session can write each file of its workspace. Thus no program outside the sandbox and
outside the container can use the workspace: a file such as .git/config can start a program,
and a folder can become a link to a different folder. The patch comes from git in the
container, and this module gets only its output.

A task of this tier has `"kind": "swe"` and `"instance": ID`. It has no prompt and no
checks: the harness gives the prompt, and the grader gives the score.
"""

import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

from . import broker, paths

# Both folders are external. This repository does not contain them.
BENCH = Path(os.environ.get("SETUP_BENCH_SWE_RUNNER", paths.DATA / "swe-runner"))
HARNESS = Path(os.environ.get("SETUP_BENCH_SWE_HARNESS", paths.DATA / "swe-harness"))
OUT = paths.DATA / "swe"
PODMAN_SITE = Path(__file__).resolve().parent / "podman_site"

# The socket of the broker, as the session sees it.
SB_SOCKET = paths.SB_ROOT + "/benv.sock"
# The shell in the container. It gets the line of the session as $1. The script `activate`
# reads the arguments of the shell as the name of an environment, thus `shift` removes them.
SHELL = """line=$1; shift
source /opt/miniconda3/bin/activate && conda activate testbed && eval "$line\""""
# This script stops all processes of the container, but not the first one, which keeps the
# container in operation. The harness starts the container with `sleep` as its first process.
# On a computer with no container, the first process has a different name and nothing stops.
STOP_ALL = """[ "$(cat /proc/1/comm)" = sleep ] || exit 9
kill -9 -1
exit 0
"""
# This script prints the patch. A git process that was stopped can leave a lock file.
MAKE_PATCH = """rm -f .git/index.lock
git add -A
exec git diff --cached --no-ext-diff --no-textconv --no-color "$1"
"""
# The time limit of a script in the container, in seconds, and the size limit of a patch.
SCRIPT_SECONDS = 600
MAX_PATCH = 32 * 1024 * 1024

_state: dict = {}
_work_lock = threading.Lock()


class SweError(RuntimeError):
    """The harness is not available, or it gave no result. This is not a fault of the session."""


def harness() -> object:
    """Import the harness one time. Point its folders at the data folder of setup-bench."""
    if "rb" not in _state:
        for need in (
            BENCH / "run_bench.py",
            BENCH / "dataset.jsonl",
            HARNESS / "run_arms.py",
        ):
            if not need.is_file():
                raise SweError(
                    f"the SWE-bench harness file {need} does not exist. "
                    "Set SETUP_BENCH_SWE_RUNNER and SETUP_BENCH_SWE_HARNESS to the correct folders."
                )
        for p in (BENCH, HARNESS):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
        import run_arms as ra
        import run_bench as rb

        OUT.mkdir(parents=True, exist_ok=True)
        ra.setup_paths(OUT)
        add_podman_site(rb)
        _state["rb"], _state["ra"] = rb, ra
    return _state["rb"]


def add_podman_site(rb: object) -> None:
    """Put the folder PODMAN_SITE first in PYTHONPATH of the grader process of the harness.

    The harness starts the grader with the environment rb.PODMAN_ENV. The file
    sitecustomize.py of the folder gives each container an explicit oom_score_adj value
    (see that file for the cause). Other processes do not get the folder.
    """
    env = getattr(rb, "PODMAN_ENV", None)
    if not isinstance(env, dict):
        return
    parts = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    if str(PODMAN_SITE) not in parts:
        env["PYTHONPATH"] = os.pathsep.join([str(PODMAN_SITE), *parts])


def move_earlier(out_dir: Path) -> Path | None:
    """Move the result folder of an earlier try of the same run to a free name.

    The grader of the harness renames its folder to NAME.try1 for a second try. If a
    folder of an earlier job has that name, the rename fails (OSError 39).
    """
    if not out_dir.exists():
        return None
    n = 1
    while (dest := out_dir.with_name(f"{out_dir.name}.earlier{n}")).exists():
        n += 1
    out_dir.rename(dest)
    return dest


def take_lock() -> None:
    """Wait for the lock of the SWE-bench jobs. The lock stays until this process stops."""
    harness()
    if "lock" not in _state:
        _state["lock"] = _state["ra"].take_lock(OUT)


def instance(iid: str) -> dict:
    if "rows" not in _state:
        rows = {}
        with (BENCH / "dataset.jsonl").open() as fh:
            for line in fh:
                row = json.loads(line)
                rows[row["instance_id"]] = row
        _state["rows"] = rows
    if iid not in _state["rows"]:
        raise SweError(f"the dataset {BENCH / 'dataset.jsonl'} has no instance '{iid}'")
    return _state["rows"][iid]


def label(exp: str, arm: str, rep: int) -> str:
    """Give the name of one run. Podman permits only some characters in a container name."""
    safe = "".join(c if c.isalnum() else "-" for c in f"{exp}-{arm}".lower())
    return f"sb-{safe}-r{rep}"


def prepare(task: dict, run_dir: Path, run_label: str) -> dict:
    """Make the workspace and the container of an issue. The workspace is in the work folder
    of the run, thus the session sees it at a path below /tmp/sb/work."""
    rb = harness()
    inst = instance(task["instance"])
    rb.wait_for_room()
    with _work_lock:
        rb.WORK = run_dir.resolve() / "work"
        try:
            ws = rb.prepare(inst, run_label)
        except rb.InfraError as e:
            raise SweError(f"workspace of {inst['instance_id']}: {e}") from e
    service = rb.sh(["bash", str(BENCH / "podman-service.sh")]).stdout.strip()
    sock = service.removeprefix("unix://")
    if not sock or not Path(sock).exists():
        remove(ws)
        raise SweError(
            f"the Podman API service of the harness gave no socket ({service!r})"
        )
    podman = shutil.which("podman") or "/usr/bin/podman"
    ws.run.write_text(broker.client(SB_SOCKET))
    ws.run.chmod(0o755)
    helper = broker.Broker(
        [podman, "--remote", "--url", f"unix://{sock}", "exec", "-w", "/testbed"]
        + [ws.container],
        ["bash", "-lc", SHELL, "benv"],
    )
    inner = Path(paths.SB_WORK) / inst["instance_id"] / run_label
    return {
        "ws": ws,
        "inst": inst,
        "label": run_label,
        "prompt": rb.base_prompt(inst, ws),
        "cwd": str(inner / "testbed"),
        "path": str(inner / "bin"),
        "binds": [(str(helper.path), SB_SOCKET)],
        "broker": helper,
    }


def output_of(command: list, limit: int, seconds: float) -> tuple[int, bytes, str]:
    """Do a command that is not trusted. Give its exit code, its output and the end of its
    error output. The output has `limit` + 1 bytes at most, and the command stops then."""
    with subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as proc:
        errors = [b""]

        def read_errors() -> None:
            while part := proc.stderr.read1(65536):
                errors[0] = (errors[0] + part)[-1000:]

        reader = threading.Thread(target=read_errors, daemon=True)
        reader.start()
        timer = threading.Timer(seconds, proc.kill)
        timer.start()
        try:
            data = proc.stdout.read(limit + 1)
            if len(data) > limit:
                proc.kill()
            proc.wait()
        finally:
            timer.cancel()
        reader.join()
    return proc.returncode, data, errors[0].decode(errors="replace").strip()


def in_container(ctx: dict, script: str, *args: str) -> str:
    """Do a script in the container of the run. Give its output."""
    code, data, errors = output_of(
        [*ctx["broker"].enter, "sh", "-c", script, "setup-bench", *args],
        MAX_PATCH,
        SCRIPT_SECONDS,
    )
    where = f"container of {ctx['inst']['instance_id']}"
    if len(data) > MAX_PATCH:
        raise SweError(f"{where}: the output has more than {MAX_PATCH} bytes")
    if code != 0:
        raise SweError(f"{where}: a script gave the exit code {code}: {errors}")
    return data.decode(errors="replace")


def patch_of(ctx: dict) -> str:
    """Give the patch of the session. No process of the session operates at that time."""
    ctx["broker"].close()
    in_container(ctx, STOP_ALL)
    return in_container(ctx, MAKE_PATCH, ctx["inst"]["base_commit"])


def remove(ws: object) -> None:
    """Remove the container and the workspace.

    The session can put a link in the place of each folder below the work folder. The
    function rmtree does not follow a link, but it follows the links in the path that it
    gets. Thus it gets the first folder below the work folder.
    """
    harness().podman("rm", "-f", ws.container, check=False)
    shutil.rmtree(ws.root.parent, ignore_errors=True)


def finish(ctx: dict, out_dir: Path) -> dict:
    """Get the patch of the session, grade it, and remove the workspace. Give the score fields."""
    rb = harness()
    ws, inst = ctx["ws"], ctx["inst"]
    try:
        patch = patch_of(ctx)
        move_earlier(out_dir)
        out_dir.mkdir(parents=True)
        (out_dir / "patch.diff").write_text(patch)
        try:
            grade = rb.grade_checked(inst, ctx["label"], patch, out_dir)
        except rb.InfraError as e:
            raise SweError(f"grading of {inst['instance_id']}: {e}") from e
    finally:
        remove(ws)
    resolved = bool(grade.get("resolved"))
    return {
        "score": 1.0 if resolved else 0.0,
        "passed": resolved,
        "critical_fail": False,
        "checks": [
            {
                "name": "the hidden tests pass",
                "type": "swe_grade",
                "ok": resolved,
                "critical": False,
                "detail": json.dumps({k: v for k, v in grade.items() if k != "label"}),
            }
        ],
        "swe": {**grade, "patch_lines": patch.count("\n")},
    }


def abandon(ctx: dict) -> None:
    """Remove the workspace and the container of a run that gave no result."""
    ctx["broker"].close()
    remove(ctx["ws"])
