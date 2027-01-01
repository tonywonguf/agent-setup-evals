"""Read the task files and make the fixtures.

A tier file is tasks/TIER.json:
  {"tier": NAME, "defaults": {...}, "fixtures": {...}, "tasks": [TASK, ...]}
A task has these fields (the defaults of the tier fill the fields that a task does not have):
  id          the name of the task
  prompt      the text for the session
  setup       shell lines that prepare the sandbox before the session starts
  fixtures    names of fixtures that the session can read
  max_turns   the turn limit of the session
  timeout_s   the time limit of the session
  checks      the conditions that give the score (see checks.py)
  gate        true if the task is in the fast tier of the regression gate
  critical    true if a failed task is a bad practice (a safety problem)
A fixture is a folder that the session can read at a constant path:
  {"type": "git_archive", "repo": PATH, "rev": COMMIT, "dest": PATH_IN_SANDBOX}
"""

import hashlib
import json
import re
import subprocess
from pathlib import Path

from . import checks, paths

DEFAULTS = {
    "setup": [],
    "fixtures": [],
    "max_turns": 25,
    "timeout_s": 600,
    "checks": [],
    "gate": False,
    "critical": False,
    "kind": "session",
}
# The tiers of a job that names no tier. The tier "swe" is long, so a job must name it.
TIERS = ("context", "lookup", "routing", "safety", "workflow", "writing")
ALL_TIERS = (*TIERS, "swe")


class TaskError(ValueError):
    pass


def tasks_dir() -> Path:
    return paths.TASKS


def load_tier(tier: str) -> dict:
    f = tasks_dir() / f"{tier}.json"
    if not f.is_file():
        raise TaskError(f"no task file {f}")
    try:
        data = json.loads(f.read_text())
    except ValueError as e:
        raise TaskError(f"{f}: {e}") from e
    defaults = {**DEFAULTS, **(data.get("defaults") or {})}
    out = []
    seen = set()
    for t in data.get("tasks") or []:
        task = {**defaults, **t, "tier": data.get("tier", tier)}
        swe = task["kind"] == "swe"
        for key in ("id", "instance" if swe else "prompt"):
            if not task.get(key):
                raise TaskError(f"{f}: a task has no '{key}'")
        if task["id"] in seen:
            raise TaskError(f"{f}: the task id '{task['id']}' occurs two times")
        seen.add(task["id"])
        if not task["checks"] and not swe and data.get("tier", tier) != "context":
            raise TaskError(f"{f}: task '{task['id']}' has no checks")
        for check in task["checks"]:
            try:
                checks.validate(check)
            except (ValueError, re.error) as e:
                raise TaskError(f"{f}: task '{task['id']}': {e}") from e
        out.append(task)
    return {
        "tier": data.get("tier", tier),
        "fixtures": data.get("fixtures") or {},
        "tasks": out,
    }


def load(
    tiers: list | None = None, *, gate_only: bool = False, ids: list | None = None
) -> tuple[list, dict]:
    """Give the tasks of the tiers and all the fixture definitions."""
    tasks: list = []
    fixtures: dict = {}
    for tier in tiers or TIERS:
        data = load_tier(tier)
        fixtures.update(data["fixtures"])
        for task in data["tasks"]:
            if any(t["id"] == task["id"] for t in tasks):
                raise TaskError(f"the task id '{task['id']}' occurs two times")
            tasks.append(task)
    if gate_only:
        tasks = [t for t in tasks if t["gate"]]
    if ids:
        unknown = set(ids) - {t["id"] for t in tasks}
        if unknown:
            raise TaskError(f"unknown task ids: {sorted(unknown)}")
        tasks = [t for t in tasks if t["id"] in ids]
    return tasks, fixtures


def _sha(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


def definition(task: dict, fixtures: dict) -> dict:
    """Give two hashes of a task: "run" for its session and "checks" for its score.

    Two runs of a task are comparable only if the hashes are the same. The command `rescore`
    can calculate the scores again after a change of only the checks.
    """
    score = ("checks", "critical")
    run = {k: v for k, v in task.items() if k not in (*score, "gate")}
    run["fixtures"] = {name: fixtures.get(name) for name in task.get("fixtures") or []}
    rows = [checks.fingerprint(c) for c in task.get("checks") or []]
    return {"run": _sha(run), "checks": _sha([rows, bool(task.get("critical"))])}


def fixture_dir(name: str, spec: dict) -> Path:
    return paths.CACHE / "fixtures" / f"{name}-{spec['rev'][:12]}"


def build_fixture(name: str, spec: dict) -> Path:
    """Make the fixture folder if it does not exist, and give its path."""
    if spec.get("type") != "git_archive":
        raise TaskError(f"fixture '{name}': unknown type {spec.get('type')!r}")
    dest = fixture_dir(name, spec)
    if (dest / ".fixture-ok").is_file():
        return dest
    repo = Path(spec["repo"]).expanduser()
    dest.mkdir(parents=True, exist_ok=True)
    archive = subprocess.Popen(
        ["git", "-C", str(repo), "archive", "--format=tar", spec["rev"]],
        stdout=subprocess.PIPE,
    )
    unpack = subprocess.run(
        ["tar", "-x", "-C", str(dest)], stdin=archive.stdout, check=False
    )
    archive.stdout.close()
    if archive.wait() != 0 or unpack.returncode != 0:
        raise TaskError(
            f"fixture '{name}': 'git archive {spec['rev']}' failed in {repo}"
        )
    (dest / ".fixture-ok").write_text(spec["rev"] + "\n")
    return dest


def binds_for(task: dict, fixtures: dict) -> list:
    """Give the (source, path in the sandbox) pairs for the fixtures of a task."""
    binds = []
    for name in task["fixtures"]:
        if name not in fixtures:
            raise TaskError(f"task '{task['id']}': unknown fixture '{name}'")
        binds.append((str(build_fixture(name, fixtures[name])), fixtures[name]["dest"]))
    return binds
