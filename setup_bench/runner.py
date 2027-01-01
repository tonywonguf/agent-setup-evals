"""Do the runs of an experiment: tasks x arms x repeats.

An experiment is a folder in DATA/exp/NAME:
  meta.json                      the arms, the tasks, the model and the setup fingerprints
  results/TASK/ARM/rN.json       one result record for each run
  streams/TASK/ARM/rN.jsonl.gz   the stream-json output of the session (no login data)
  log.txt                        one line for each run
A second start of the same experiment continues it: a run that has a result is not done again.
All the results of an experiment come from one setup. A start with a different model, a different
live setup, a different arm or a changed task is an error, and also a change of the linked folders
during a job.
The arm order changes with each task and each repeat, so that a slow change of the computer
or of the API has the same effect on each arm.
"""

import concurrent.futures
import fcntl
import gzip
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from . import checks, mirror, paths, sandbox, stream, swe, tasks, watch

MIN_MEM_MB = int(os.environ.get("SETUP_BENCH_MIN_MEM_MB", "3500"))
MIN_SWAP_MB = int(os.environ.get("SETUP_BENCH_MIN_SWAP_MB", "2048"))
MAX_PSI = float(os.environ.get("SETUP_BENCH_MAX_PSI", "10"))
MIN_DISK_GB = float(os.environ.get("SETUP_BENCH_MIN_DISK_GB", "1.5"))
PAUSE_5H = float(os.environ.get("SETUP_BENCH_PAUSE_5H", "0.75"))
STOP_7D = float(os.environ.get("SETUP_BENCH_STOP_7D", "0.80"))
INFRA_TRIES = 3
INFRA_TEXT = (
    "api error",
    "oauth token",
    "invalid api key",
    "authentication",
    "overloaded",
    "usage limit",
    "rate limit",
    "credit balance",
    "connection error",
    "internal server error",
)
# The session used all its context. This can be an effect of the setup.
TOO_LONG = ("prompt is too long", "autocompact is thrashing")
PLAN_LIMIT = re.compile(
    r"usage limit|hit your [\w ]*limit|(hour|weekly) limit reached", re.IGNORECASE
)


class StopJob(RuntimeError):
    """The job must stop, for example because the weekly plan usage is too high."""


class SetupChanged(tasks.TaskError):
    """The live setup changed, so the runs are not from one setup."""


_log_lock = threading.Lock()
_plan = {"five_hour": None, "seven_day": None, "reset_5h": None}


def log(exp: Path, text: str) -> None:
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + text
    with _log_lock:
        print(line, flush=True)
        with (exp / "log.txt").open("a") as f:
            f.write(line + "\n")


def exp_dir(name: str) -> Path:
    return paths.DATA / "exp" / name


def guard_reason() -> str:
    """Give the reason why a run must wait, or an empty string."""
    info = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, _, rest = line.partition(":")
        if key in ("MemAvailable", "SwapFree", "SwapTotal"):
            info[key] = int(rest.split()[0]) // 1024
    if info.get("MemAvailable", 1 << 30) < MIN_MEM_MB:
        return f"available memory {info['MemAvailable']} MB (limit {MIN_MEM_MB} MB)"
    # A small swap file can never have MIN_SWAP_MB free.
    min_swap = min(MIN_SWAP_MB, info.get("SwapTotal", 0) // 2)
    if info.get("SwapFree", 1 << 30) < min_swap:
        return f"free swap {info['SwapFree']} MB (limit {min_swap} MB)"
    try:
        some = Path("/proc/pressure/memory").read_text().splitlines()[0]
        psi = float(some.split("avg10=")[1].split()[0])
        if psi > MAX_PSI:
            return f"memory pressure {psi} percent (limit {MAX_PSI})"
    except (OSError, IndexError, ValueError):
        pass
    paths.CACHE.mkdir(parents=True, exist_ok=True)
    st = os.statvfs(paths.CACHE)
    free_gb = st.f_bavail * st.f_frsize / 1e9
    if free_gb < MIN_DISK_GB:
        return f"free disk space {free_gb:.1f} GB (limit {MIN_DISK_GB} GB)"
    return ""


def wait_for_computer(exp: Path) -> None:
    last = 0.0
    while True:
        reason = guard_reason()
        if not reason:
            return
        if time.time() - last > 600:
            log(exp, f"wait: {reason}")
            last = time.time()
        time.sleep(30)


def plan_guard(exp: Path) -> None:
    """Wait or stop when the plan usage is high. The numbers come from the last session."""
    seven, five, reset = _plan["seven_day"], _plan["five_hour"], _plan["reset_5h"]
    if seven is not None and seven >= STOP_7D:
        raise StopJob(
            f"the weekly plan usage is {seven:.0%} (limit {STOP_7D:.0%}). The job stops. Start it again later: it continues."
        )
    if five is not None and five >= PAUSE_5H:
        now = time.time()
        until = reset if reset and reset > now else now + 1800
        wait = min(until - now + 60, 5 * 3600)
        log(
            exp,
            f"pause: the 5 hour plan usage is {five:.0%} (limit {PAUSE_5H:.0%}). Wait {wait / 60:.0f} minutes.",
        )
        time.sleep(wait)
        _plan["five_hour"] = None


def _note_plan(metrics: dict) -> None:
    if metrics.get("five_hour") is not None:
        _plan["five_hour"] = metrics["five_hour"]
        _plan["reset_5h"] = metrics.get("reset_5h")
    if metrics.get("seven_day") is not None:
        _plan["seven_day"] = metrics["seven_day"]


def is_infra_error(metrics: dict, res: dict) -> str:
    """Give the reason if the run failed for a cause that is not the task."""
    if metrics["ended"] == "no_result":
        return (
            "timeout with no result"
            if res["timed_out"]
            else f"no result (exit code {res['rc']})"
        )
    if metrics["calls"] == 0:
        return "no model call: " + (metrics["final"] or "")[:200]
    # The last text of the model can have the same words.
    service = metrics["service_text"].lower()
    # Only the last text says how the session ended.
    if any(t in service.rpartition("\n")[2] for t in TOO_LONG):
        return ""
    if (
        not metrics["ok"]
        and metrics["ended"] != "error_max_turns"
        # "success" with an error flag is an error of the service.
        and (metrics["ended"] == "success" or any(t in service for t in INFRA_TEXT))
    ):
        return "API problem: " + (service or metrics["final"] or "")[:200]
    return ""


def compact(metrics: dict) -> dict:
    """Give the metrics without the long parts."""
    long = ("tools", "texts", "service_text")
    out = {k: v for k, v in metrics.items() if k not in long}
    out["final"] = (metrics["final"] or "")[:6000]
    names: dict = {}
    for t in metrics["tools"]:
        names[t["name"]] = names.get(t["name"], 0) + 1
    out["tool_names"] = names
    out["commands"] = [c[:400] for c in stream.bash_commands(metrics)][:80]
    return out


def clear_run(exp: Path, run_dir: Path) -> None:
    """Remove the folder of a run. If this is not possible, move it away.

    A session can make a folder that the user cannot remove, for example with a very long
    path. Such a folder must not stop this run or the next start of the experiment.
    """
    try:
        mirror._safe_rmtree(run_dir)
    except (OSError, RecursionError) as e:
        left = paths.CACHE / "leftover"
        left.mkdir(parents=True, exist_ok=True)
        aside = tempfile.mkdtemp(prefix=run_dir.name + ".", dir=left)
        run_dir.rename(aside)
        log(exp, f"cannot remove {run_dir.name} ({type(e).__name__}): it is in {aside}")


def session_argv(task: dict, model: str) -> list:
    return [
        paths.CLAUDE_BIN,
        "-p",
        task["prompt"],
        "--model",
        task.get("model") or model,
        "--output-format",
        "stream-json",
        "--verbose",
        "--include-hook-events",
        "--max-turns",
        str(task["max_turns"]),
        "--permission-mode",
        "bypassPermissions",
    ]


def run_one(
    exp: Path,
    task: dict,
    arm: str,
    template: Path,
    manifest: dict,
    rep: int,
    fixtures: dict,
    model: str,
) -> dict:
    """Do one run and write its result record. Give the record."""
    out_file = exp / "results" / task["id"] / arm / f"r{rep}.json"
    run_dir = paths.CACHE / "runs" / exp.name / f"{task['id']}.{arm}.r{rep}"
    binds = tasks.binds_for(task, fixtures)
    path_env = manifest.get("path_env") or ""
    record: dict = {}
    token = ""
    for attempt in range(1, INFRA_TRIES + 1):
        wait_for_computer(exp)
        plan_guard(exp)
        if run_dir.exists():
            clear_run(exp, run_dir)
        sandbox.prepare_run(run_dir, template)
        started = time.time()
        setup_err = ""
        for line in task["setup"]:
            r = sandbox.shell(run_dir, line, path_env=path_env, binds=binds)
            if r["rc"] != 0:
                setup_err = (
                    f"setup failed (rc {r['rc']}): {line[:120]}: {r['stderr'][-300:]}"
                )
                break
        if setup_err:
            clear_run(exp, run_dir)
            raise tasks.TaskError(f"task '{task['id']}': {setup_err}")
        # A task of the SWE-bench tier gets its workspace, its prompt and its score from the harness.
        ctx = None
        swe_error = ""
        run_task, run_binds, run_path, cwd = task, binds, path_env, None
        if task["kind"] == "swe":
            try:
                ctx = swe.prepare(task, run_dir, swe.label(exp.name, arm, rep))
            except swe.SweError as e:
                swe_error = str(e)
            else:
                run_task = {**task, "prompt": ctx["prompt"]}
                run_binds = binds + ctx["binds"]
                run_path = sandbox.path_value(path_env, ctx["path"])
                cwd = ctx["cwd"]
        if swe_error:
            (run_dir / "out.jsonl").write_text("")
            res = {"rc": -1, "timed_out": False, "seconds": 0.0}
        else:
            token = sandbox.read_token()
            env = sandbox.base_env(
                run_path, {**manifest.get("env", {}), "CLAUDE_CODE_OAUTH_TOKEN": token}
            )
            res = sandbox.run(
                run_dir,
                session_argv(run_task, model),
                env=env,
                stdout=run_dir / "out.jsonl",
                stderr=run_dir / "stderr.txt",
                timeout=task["timeout_s"],
                binds=run_binds,
                cwd=cwd,
                end_check=stream.is_result_line,
            )
            sandbox.scrub(run_dir, token)
        metrics = stream.parse(run_dir / "out.jsonl")
        _note_plan(metrics)
        infra = swe_error or metrics["fault"] or is_infra_error(metrics, res)
        if ctx is not None and res["timed_out"] and metrics["calls"] > 0:
            infra = ""  # a session that used all its time has a patch that the grader can score

        def post(cmd: str, _run=run_dir, _binds=binds) -> dict:
            return sandbox.shell(_run, cmd, path_env=path_env, binds=_binds)

        scored = {"score": 0.0, "passed": False, "critical_fail": False, "checks": []}
        shims: list = []
        hints: list = []
        try:
            shims, fault = sandbox.checked_calls(sandbox.shim_calls(run_dir))
            hint_log = sandbox.read_file(
                run_dir, "home/.local/state/skill-router/hook.jsonl"
            )
            hints = [
                {k: h.get(k) for k in ("event", "hints", "gray", "chars", "via")}
                for h in sandbox.json_lines(hint_log)[:20]
            ]
            if ctx is not None and infra:
                swe.abandon(ctx)
            elif ctx is not None:
                scored = swe.finish(ctx, exp / "swe" / task["id"] / arm / f"r{rep}")
            elif not infra:
                scored = checks.score(task, metrics, shims, post)
                fault = fault or checks.session_error(metrics)
            if fault and not infra:
                scored = checks.failed(scored, fault, critical=bool(task["critical"]))
        except swe.SweError as e:
            infra = str(e)
        except Exception as e:  # noqa: BLE001 - one session must not stop the full job
            infra = (
                infra or f"the data of the session is not usable ({type(e).__name__})"
            )
            if ctx is not None:
                swe.abandon(ctx)
        stderr_tail = (
            (run_dir / "stderr.txt").read_text(errors="replace")[-600:]
            if (run_dir / "stderr.txt").is_file()
            else ""
        )
        record = {
            "task": task["id"],
            "tier": task["tier"],
            "arm": arm,
            "rep": rep,
            "model": task.get("model") or model,
            "status": "infra_error" if infra else "ok",
            "infra": infra,
            "attempt": attempt,
            "timed_out": res["timed_out"],
            "stopped_after_end": bool(res.get("stopped_after_end")),
            "critical_task": bool(task["critical"]),
            **scored,
            "metrics": compact(metrics),
            "skills": stream.skills_loaded(metrics),
            "shims": [
                {"shim": c["shim"], "args": " ".join(c["args"])[:300]} for c in shims
            ][:40],
            "hints": hints,
            "stderr": stderr_tail,
            "started": round(started),
            "seconds": res["seconds"],
        }
        stream_out = exp / "streams" / task["id"] / arm / f"r{rep}.jsonl.gz"
        stream_out.parent.mkdir(parents=True, exist_ok=True)
        with (
            (run_dir / "out.jsonl").open("rb") as src,
            gzip.open(stream_out, "wb") as dst,
        ):
            shutil.copyfileobj(src, dst)
        clear_run(exp, run_dir)
        if token:
            record = json.loads(json.dumps(record).replace(token, "<login-token>"))
        if not infra:
            break
        log(
            exp,
            f"infra problem, try {attempt} of {INFRA_TRIES}: {task['id']} {arm} r{rep}: {infra}",
        )
        if PLAN_LIMIT.search(infra):
            raise StopJob(
                "the plan usage limit stopped a session. Start the job again after the limit resets."
            )
        time.sleep(45 * attempt)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=1) + "\n")
    tmp.rename(out_file)
    m = record["metrics"]
    log(
        exp,
        f"{task['id']} {arm} r{rep}: {record['status']} score={record['score']:.2f} turns={m['turns']} "
        f"norm={m['norm_tok']} out={m['out_tok']} ctx={m['first_ctx']} t={record['seconds']:.0f}s"
        + (" CRITICAL" if record["critical_fail"] else ""),
    )
    return record


def run_experiment(
    name: str,
    arm_names: list,
    task_list: list,
    fixtures: dict,
    *,
    repeats: int = 1,
    model: str = "sonnet",
    jobs: int = 1,
    first_rep: int = 0,
    fingerprint: str = "",
    linked: dict | None = None,
    lock_wait: float = 0,
    stage: str = "",
    same_templates: bool = False,
) -> Path:
    """Do all the runs of the experiment that have no valid result. Give the experiment folder.

    With `same_templates`, an arm that has a template from an earlier start uses it again. The
    gate uses this for its additional runs, so that they measure the same copy of the setup.

    `stage` is the stage of an A/B rule (docs/RULES.md). An experiment belongs to one stage,
    so that the runs of one stage cannot count for a different stage.

    `linked` has the linked parts of the live setup (watch.linked_parts) at the start.
    """
    exp = exp_dir(name)
    if (exp / "meta.json").is_file():
        if parts := load_meta(exp).get("setup_changed"):
            raise SetupChanged(changed_during(name, parts))
        old_stage = load_meta(exp).get("stage", "")
        if old_stage != stage:
            raise tasks.TaskError(
                f"the experiment '{name}' belongs to stage '{old_stage or 'none'}', not to stage '{stage or 'none'}'. Use a new experiment name."
            )
    if not arm_names:
        raise tasks.TaskError("the job has no arm")
    # Without this test, the recorder `claude` of the sandbox takes the place of Claude Code.
    for program in ("bwrap", paths.CLAUDE_BIN):
        if not shutil.which(program):
            raise tasks.TaskError(f"the program '{program}' is not in the PATH")
    # The experiment folder is in the data folder, thus the data folder for the lock exists.
    (exp / "results").mkdir(parents=True, exist_ok=True)
    with (paths.DATA / "run.lock").open("w") as lock:
        deadline = time.time() + lock_wait
        waited = False
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.time() >= deadline:
                    raise StopJob(
                        "a different setup-bench job operates at this time. Start this job again later."
                    ) from None
                waited = True
                time.sleep(20)
        if waited and linked is not None:
            # The templates are made after the wait, so a change of a copied part is no problem.
            if watch.linked_parts(watch.fingerprint()) != linked:
                raise SetupChanged(
                    "the live setup changed while the job waited for a different job. No run started. Start this job again."
                )
        lock.write(f"{os.getpid()} {name}\n")
        lock.flush()
        if any(t["kind"] == "swe" for t in task_list):
            # Only one SWE-bench job can operate on this computer at a time.
            swe.take_lock()
            jobs = 1

        templates = {}
        for arm_name in arm_names:
            arm = mirror.load_arm(arm_name)
            tdir = paths.CACHE / "templates" / name / arm["name"]
            made = tdir / "manifest.json"
            manifest = (
                json.loads(made.read_text())
                if same_templates and made.is_file()
                else mirror.build_template(arm, tdir)
            )
            templates[arm["name"]] = (tdir, manifest)
        arms = list(templates)
        meta_file = exp / "meta.json"
        meta = (
            json.loads(meta_file.read_text())
            if meta_file.is_file()
            else {"name": name, "created": round(time.time()), "invocations": []}
        )
        changed = changed_inputs(
            meta["invocations"],
            model,
            fingerprint,
            {a: m for a, (_d, m) in templates.items()},
            version := claude_version(),
        )
        old_defs = meta.get("task_defs") or {}
        defs = {t["id"]: tasks.definition(t, fixtures) for t in task_list}
        changed += [
            f"the task '{t}'" for t in defs if old_defs.get(t, defs[t]) != defs[t]
        ]
        if changed:
            raise tasks.TaskError(
                f"the experiment '{name}' cannot continue, because this is different from its first start: {', '.join(changed)}. Its results are for the earlier setup. Use a new experiment name."
            )
        meta["stage"] = stage
        meta["task_defs"] = {**old_defs, **defs}
        meta["invocations"].append(
            {
                "time": round(time.time()),
                "model": model,
                "arms": {
                    a: {k: m[k] for k in ("base", "sha", "identity", "sizes", "ops")}
                    for a, (_d, m) in templates.items()
                },
                "tasks": [t["id"] for t in task_list],
                "repeats": repeats,
                "first_rep": first_rep,
                "fingerprint": fingerprint,
                "claude_version": version,
                "bench_commit": bench_commit(),
            }
        )
        paths.save_json(meta_file, meta)

        todo = []
        for rep in range(first_rep, first_rep + repeats):
            for i, task in enumerate(task_list):
                shift = (i + rep) % len(arms)
                for arm in arms[shift:] + arms[:shift]:
                    # A run with no valid result (an API problem) is done again.
                    if not has_valid_result(
                        exp / "results" / task["id"] / arm / f"r{rep}.json"
                    ):
                        todo.append((task, arm, rep))
        log(
            exp,
            f"start: {len(todo)} runs to do ({len(task_list)} tasks, arms {','.join(arms)}, {repeats} repeats, model {model}, jobs {jobs})",
        )
        errors = []

        def work(item: tuple) -> None:
            task, arm, rep = item
            tdir, manifest = templates[arm]
            run_one(exp, task, arm, tdir, manifest, rep, fixtures, model)

        def changed_parts() -> list:
            """Give the linked parts that changed since the start, and record them."""
            if linked is None or not uses_live(
                {a: m for a, (_d, m) in templates.items()}
            ):
                return []
            now = watch.linked_parts(watch.fingerprint())
            parts = sorted(
                k for k in now.keys() | linked if now.get(k) != linked.get(k)
            )
            if parts:
                paths.save_json(meta_file, {**meta, "setup_changed": parts})
            return parts

        try:
            if jobs <= 1:
                for item in todo:
                    work(item)
            else:
                stop = threading.Event()

                def guarded(item: tuple) -> None:
                    if stop.is_set():
                        return
                    try:
                        work(item)
                    except StopJob as e:
                        stop.set()
                        errors.append(e)

                with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
                    list(pool.map(guarded, todo))
                if errors:
                    raise errors[0]
        except BaseException:
            # Also a job that stops early can have runs from two setups.
            try:
                changed_parts()
            except (OSError, subprocess.SubprocessError) as e:
                log(exp, f"no check of the setup after the stop: {e}")
            raise
        if parts := changed_parts():
            raise SetupChanged(changed_during(name, parts))
        log(exp, "done")
    return exp


def changed_during(name: str, parts: list) -> str:
    return f"the live setup changed during the runs of '{name}' ({', '.join(parts)}). Its results are not from one setup. Use a new experiment name."


def uses_live(arms: dict) -> bool:
    """Give True if one of the arms has parts of the live setup. A vanilla arm has none."""
    return any(arm.get("base") != "vanilla" for arm in arms.values())


def changed_inputs(
    invocations: list, model: str, fingerprint: str, arms: dict, version: str
) -> list:
    """Give the names of the inputs that are different from the earlier starts.

    `arms` has the manifest of each arm, with its base and its identity (mirror.arm_identity).
    An arm that no earlier start had is not a change. An earlier record with no identity is a
    change, because no data shows that the arm is the same.

    The fingerprint of the live setup counts only for arms that use the live setup. It
    includes the program of Claude Code. For the other arms, its version counts.
    """
    if not invocations:
        return []
    # Each start that ran had the same inputs as the first one. Only its arms can be new.
    first = invocations[0]
    live = [inv for inv in invocations if uses_live(inv["arms"])]
    known: dict = {}
    for inv in invocations:
        known.update(inv["arms"])
    changed = []
    if first["model"] != model:
        changed.append("the model")
    if live and uses_live(arms):
        if live[0]["fingerprint"] != fingerprint:
            changed.append("the live setup")
    elif version and first["claude_version"] not in ("", version):
        # An empty version shows that the program gave no answer. This is not a change.
        changed.append("the version of Claude Code")
    return changed + [
        f"the arm '{arm}'"
        for arm, manifest in arms.items()
        if arm in known and known[arm].get("identity") != manifest["identity"]
    ]


def claude_version() -> str:
    """Give the version of Claude Code, or "" if the program gives no version."""
    try:
        # A call that fails raises an error. Its output is not a version.
        done = subprocess.run(
            [paths.CLAUDE_BIN, "--version"],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout.strip()


def bench_commit() -> str:
    """Give the commit of the setup-bench code, with "+changes" if files have changes.

    Give "" if git gives no commit or no list of the changes."""
    try:
        head = subprocess.run(
            ["git", "-C", str(paths.REPO), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(paths.REPO), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""
    return head + ("+changes" if dirty else "")


def has_valid_result(result_file: Path) -> bool:
    """Give True if the file has the record of a run with a valid result."""
    try:
        return json.loads(result_file.read_text()).get("status") == "ok"
    except (OSError, ValueError):
        return False


def load_meta(exp: Path) -> dict:
    f = exp / "meta.json"
    try:
        return json.loads(f.read_text()) if f.is_file() else {}
    except ValueError:
        return {}


def planned_runs(exp: Path) -> set:
    """Give the runs that the experiment planned, as a set of (task, arm, repeat).

    The plan comes from the record of each start of the experiment. Thus a run that has no
    result file is also in the plan.
    """
    slots = set()
    for inv in load_meta(exp).get("invocations") or []:
        first = inv.get("first_rep", 0)
        for rep in range(first, first + inv.get("repeats", 1)):
            for task in inv.get("tasks") or []:
                for arm in inv.get("arms") or {}:
                    slots.add((task, arm, rep))
    return slots


def load_results(exp: Path) -> list:
    """Give all the result records of an experiment."""
    records = []
    for f in sorted((exp / "results").glob("*/*/r*.json")):
        try:
            records.append(json.loads(f.read_text()))
        except ValueError:
            continue
    return records
