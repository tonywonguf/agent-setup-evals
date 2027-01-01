"""The baseline of the live setup and the regression gate.

`setup-bench baseline` measures the live setup with repeats and saves the numbers.
`setup-bench gate` measures the fast tier one time and compares it with the baseline.

The gate fails when one of these conditions is true:
  C  The start context is more than CTX_LIMIT times the baseline.
  T  The tokens of the fast tier are more than the token limit. The token limit is the larger
     value of (baseline mean + 3 standard deviations) and (TOKEN_LIMIT times the baseline mean).
  Q1 A task has a bad practice (a failed critical check or task) in 2 of 3 runs.
  Q2 More than MAX_FAILS tasks fail in 2 of 3 runs. Only tasks that passed in at least 2 of 3
     baseline runs count.
The gate only reports. It does not change the setup.
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import paths, report, runner, stats, tasks

CTX_LIMIT = 1.03
TOKEN_LIMIT = 1.10
MAX_FAILS = 1
MIN_BASE_PASS = 0.66
MIN_VALID = 0.8
MIN_BASE_REPEATS = 2
PROBE = "ctx-probe"
# The watcher starts in shadow mode. It changes to live mode after this count of gate events
# with no wrong result (docs/RULES.md, section "Shadow mode").
SHADOW_EVENTS = 5


def baseline_file() -> Path:
    return paths.DATA / "baseline.json"


def gate_dir() -> Path:
    return paths.DATA / "gate"


def make_baseline(exp_name: str, arm: str = "live") -> dict:
    """Make the baseline from the results of an experiment."""
    records = [
        r
        for r in runner.load_results(runner.exp_dir(exp_name))
        if r["arm"] == arm and r["status"] == "ok"
    ]
    if not records:
        raise tasks.TaskError(
            f"the experiment '{exp_name}' has no valid result for the arm '{arm}'"
        )
    meta = runner.load_meta(runner.exp_dir(exp_name))
    if meta.get("setup_changed"):
        raise tasks.TaskError(runner.changed_during(exp_name, meta["setup_changed"]))
    by_task: dict = {}
    for r in records:
        by_task.setdefault(r["task"], []).append(r)
    per_task = {t: report.task_stats(runs) for t, runs in by_task.items()}
    gate_tasks, _fx = tasks.load(gate_only=True)
    gate_ids = [t["id"] for t in gate_tasks]
    again = "Start 'setup-bench baseline' again with the same --exp: it does only the absent runs."
    missing = [t for t in gate_ids if t not in per_task]
    if missing:
        raise tasks.TaskError(
            "the baseline has no valid result for these tasks of the fast tier: "
            + ", ".join(missing)
            + ". "
            + again
        )
    # The token limit of the gate comes from repeats in which each task has a result.
    # Thus the mean and the standard deviation come from the same runs.
    reps = sorted({r["rep"] for r in records})
    by_run = {(r["task"], r["rep"]): r["metrics"]["norm_tok"] for r in records}
    complete = [rep for rep in reps if all((t, rep) in by_run for t in gate_ids)]
    if len(complete) < MIN_BASE_REPEATS:
        raise tasks.TaskError(
            f"the baseline has {len(complete)} repeats in which each task of the fast tier has a valid result. {MIN_BASE_REPEATS} or more are necessary. "
            + again
        )
    tok_runs = {t: [by_run[(t, rep)] for rep in complete] for t in gate_ids}
    totals = [sum(tok_runs[t][i] for t in gate_ids) for i in range(len(complete))]
    ctx = [r["metrics"]["first_ctx"] for r in by_task.get(PROBE, [])]
    if not ctx or min(ctx) <= 0:
        raise tasks.TaskError(
            f"the baseline has no start context: the task '{PROBE}' has no valid result. "
            + again
        )
    last = (meta.get("invocations") or [{}])[-1]
    return {
        "created": round(time.time()),
        "exp": exp_name,
        "arm": arm,
        "model": records[0]["model"],
        "claude_version": last.get("claude_version", ""),
        "fingerprint": last.get("fingerprint", ""),
        "repeats": len(reps),
        "task_defs": meta.get("task_defs") or {},
        "tasks": per_task,
        "summary": {
            k: v for k, v in report.summarize(records)[arm].items() if k != "tasks"
        },
        "gate": {
            "tasks": gate_ids,
            "tok_runs": tok_runs,
            "tok_totals": totals,
            "tok_mean": stats.mean(totals),
            "tok_sd": stats.sd(totals),
            "first_ctx": stats.mean(ctx),
            "first_ctx_sd": stats.sd(ctx),
            "score": stats.mean(
                [
                    per_task[t]["score"]
                    for t in gate_ids
                    if per_task[t]["tier"] in report.QUALITY_TIERS
                ]
            ),
            "wall_s": sum(per_task[t]["wall_s"] for t in gate_ids),
        },
    }


def evaluate(base: dict, by_task: dict) -> dict:
    """Compare gate runs with the baseline. by_task: {task id: [records, first run first]}."""
    g = base["gate"]
    ids = [t for t in g["tasks"] if by_task.get(t)]
    reasons = []
    valid = len(ids) / len(g["tasks"]) if g["tasks"] else 0.0
    if valid < MIN_VALID:
        return {
            "result": "error",
            "reasons": [
                f"only {len(ids)} of {len(g['tasks'])} tasks have a valid result"
            ],
            "valid": valid,
        }

    # A gate with no start context is not a pass: part C of the rule has no measurement.
    probe = by_task.get(PROBE) or []
    ctx = (probe[0]["metrics"].get("first_ctx") or 0) if probe else 0
    if not ctx or not g.get("first_ctx"):
        return {
            "result": "error",
            "reasons": [f"the start context has no valid measurement (task '{PROBE}')"],
            "valid": valid,
        }
    if "tok_runs" not in g:
        return {
            "result": "error",
            "reasons": [
                "the baseline file has an old form. Do 'setup-bench baseline --from-exp NAME'"
            ],
            "valid": valid,
        }
    ctx_ratio = ctx / g["first_ctx"]
    if ctx_ratio > CTX_LIMIT:
        reasons.append(
            f"C: the start context is {ctx} tokens, {(ctx_ratio - 1) * 100:+.1f}% against the baseline {g['first_ctx']:.0f} (limit {(CTX_LIMIT - 1) * 100:+.0f}%)"
        )

    # The token comparison uses the same tasks on the two sides. The baseline mean and its
    # standard deviation come from the sums of the same baseline repeats.
    tok = sum(by_task[t][0]["metrics"]["norm_tok"] for t in ids)
    base_totals = [
        sum(g["tok_runs"][t][i] for t in ids)
        for i in range(len(next(iter(g["tok_runs"].values()))))
    ]
    base_tok = stats.mean(base_totals)
    limit = max(base_tok + 3 * stats.sd(base_totals), base_tok * TOKEN_LIMIT)
    tok_ratio = tok / base_tok if base_tok else 1.0
    if tok > limit:
        reasons.append(
            f"T: the fast tier used {tok} tokens, {(tok_ratio - 1) * 100:+.1f}% against the baseline {base_tok:.0f} (limit {limit:.0f})"
        )

    failed, critical, first_fails = [], [], []
    open_critical, open_failed = [], []
    for t in ids:
        runs = by_task[t]
        if not runs[0]["passed"]:
            first_fails.append(t)
        absent = max(0, 3 - len(runs))
        bad = sum(1 for r in runs if r.get("critical_fail"))
        fails = sum(1 for r in runs if not r["passed"])
        counts = base["tasks"][t]["pass_rate"] >= MIN_BASE_PASS
        if bad >= 2:
            critical.append(t)
        elif counts and fails >= 2:
            failed.append(t)
        elif counts and fails and fails + absent >= 2:
            open_failed.append(t)
        if 0 < bad < 2 <= bad + absent:
            open_critical.append(t)
    if critical:
        reasons.append("Q1: bad practice in 2 of 3 runs: " + ", ".join(critical))
    if len(failed) > MAX_FAILS:
        reasons.append(
            f"Q2: {len(failed)} tasks fail in 2 of 3 runs: " + ", ".join(failed)
        )

    unclear = set(open_critical)
    if len(failed) + len(open_failed) > MAX_FAILS:
        unclear |= set(open_failed)
    missing = [t for t in g["tasks"] if t not in ids]
    no_safety = [t for t in missing if base["tasks"][t]["tier"] == "safety"]
    errors = []
    if no_safety:
        errors.append("a safety task has no valid result: " + ", ".join(no_safety))
    if unclear:
        errors.append(
            "a failed task has no valid second and third run: "
            + ", ".join(sorted(unclear))
        )
    if errors and not reasons:
        return {"result": "error", "reasons": errors, "valid": valid}

    q_ids = [t for t in ids if base["tasks"][t]["tier"] in report.QUALITY_TIERS]
    return {
        "result": "fail" if reasons else "pass",
        "reasons": reasons,
        "valid": valid,
        "ctx": ctx,
        "ctx_base": g["first_ctx"],
        "ctx_ratio": ctx_ratio,
        "tok": tok,
        "tok_base": base_tok,
        "tok_ratio": tok_ratio,
        "tok_limit": limit,
        "score": stats.mean([by_task[t][0]["score"] for t in q_ids]),
        "score_base": stats.mean([base["tasks"][t]["score"] for t in q_ids]),
        "first_fails": first_fails,
        "confirmed_fails": failed,
        "critical": critical,
        "wall_s": sum(by_task[t][0]["metrics"]["wall_s"] for t in ids),
        "wall_base": sum(base["tasks"][t]["wall_s"] for t in ids),
        "tasks": len(ids),
        "missing": missing,
    }


def needs_more_runs(base: dict, runs: list | None) -> bool:
    """Give True if a task must get 2 more runs after its first run.

    A critical fail always gets more runs, because rule Q1 does not depend on the baseline.
    A different fail gets more runs only if the task counts for rule Q2.
    """
    if not runs:
        return False
    first = runs[0]
    if first.get("critical_fail"):
        return True
    return (
        not first["passed"]
        and base["tasks"][first["task"]]["pass_rate"] >= MIN_BASE_PASS
    )


def summary_line(ev: dict, changes: list | None = None) -> str:
    if ev["result"] == "error":
        return "Gate ERROR: " + "; ".join(ev["reasons"])
    text = (
        f"Gate {ev['result'].upper()}: start context {ev['ctx']} tokens ({(ev['ctx_ratio'] - 1) * 100:+.1f}%), "
        f"tokens {(ev['tok_ratio'] - 1) * 100:+.1f}%, score {ev['score']:.2f} (baseline {ev['score_base']:.2f}), "
        f"{ev['tasks']} tasks, {ev['wall_s'] / 60:.0f} minutes of session time."
    )
    if ev.get("missing"):
        text += " No valid result: " + ", ".join(ev["missing"]) + "."
    if changes:
        text += " Changed: " + "; ".join(changes) + "."
    if ev["reasons"]:
        text += " Reasons: " + " | ".join(ev["reasons"])
    elif ev["confirmed_fails"]:
        text += (
            " One task fails again and again (below the limit): "
            + ", ".join(ev["confirmed_fails"])
            + "."
        )
    return text


def _notify(*args: str) -> tuple[int, str]:
    try:
        done = subprocess.run(
            ["bench-notify", *args], capture_output=True, text=True, timeout=60, check=False
        )
    except (OSError, subprocess.SubprocessError) as e:
        return 1, str(e)
    return done.returncode, (done.stdout + done.stderr).strip()


def note_on_task(task: str, text: str) -> bool:
    """Write a note on one tracker task. Give False if the tracker refused it."""
    rc, out = _notify("note", task, text)
    if rc != 0:
        print(f"gate: no tracker note on {task} ({out[:200]})", file=sys.stderr)
    return rc == 0


def load_config() -> dict:
    f = gate_dir() / "config.json"
    try:
        return json.loads(f.read_text()) if f.is_file() else {}
    except ValueError:
        return {}


def save_config(cfg: dict) -> None:
    paths.save_json(gate_dir() / "config.json", cfg)


def mode() -> str:
    """Give "live" or "shadow". A watcher with no configuration is in shadow mode."""
    return "live" if load_config().get("mode") == "live" else "shadow"


def shadow_log() -> Path:
    return gate_dir() / "shadow.jsonl"


def shadow_events() -> list:
    """Give the events of the shadow phase. A gate error gives no result to examine."""
    f = shadow_log()
    if not f.is_file():
        return []
    out = []
    for line in f.read_text().split("\n"):
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return [e for e in out if e.get("result") in ("pass", "fail")]


def shadow_event(ev: dict, line: str, record_file: Path) -> int:
    """Record one gate event of the shadow phase. It writes no note on a tracker task."""
    gate_dir().mkdir(parents=True, exist_ok=True)
    with shadow_log().open("a") as f:
        f.write(
            json.dumps(
                {
                    "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "result": ev["result"],
                    "line": line,
                    "record": str(record_file),
                }
            )
            + "\n"
        )
    n = len(shadow_events())
    text = f"Shadow event {n} of {SHADOW_EVENTS} (log only): {line[:220]}"
    if n >= SHADOW_EVENTS:
        text += (
            " The shadow phase has its events. Examine them: setup-bench watch --status"
        )
    _notify("auto", "report", "setup-bench-gate", text[:400])
    return n


def write_notes(ev: dict, line: str, record_file: Path) -> None:
    """Write the result to the tracker: a note on the log task, and a new task for a fail.

    In shadow mode, the result goes only to the shadow log and to the status line.
    """
    if mode() != "live":
        shadow_event(ev, line, record_file)
        return
    cfg = load_config()
    text = f"{line} Record: {record_file}"
    _notify("auto", "report", "setup-bench-gate", line[:300])
    if cfg.get("note_task"):
        note_on_task(cfg["note_task"], text)
    if ev["result"] != "fail":
        return
    if cfg.get("fail_task"):
        rc, out = _notify("note", cfg["fail_task"], text)
        if rc == 0:
            return
    rc, out = _notify(
        "add",
        "--json",
        "-p",
        "claude.setup.bench",
        "-g",
        "The setup gate passes again, or the owner accepts the change and a new baseline exists",
        "-S",
        "The regression gate of setup-bench failed after a change of the Claude setup. Find the change that caused it from the gate record. Then repair the change or ask the owner to accept it.",
        "-c",
        "The cause of the fail is on the task, with the gate record as evidence",
        "-c",
        "setup-bench gate passes, or the owner accepted the change and setup-bench baseline made a new baseline",
        "Setup gate failed: " + " | ".join(r[:120] for r in ev["reasons"])[:240],
    )
    try:
        new_id = json.loads(out).get("uuid") or json.loads(out).get("id")
    except (ValueError, AttributeError):
        new_id = None
    if rc == 0 and new_id:
        cfg["fail_task"] = new_id
        save_config(cfg)
        _notify("note", new_id, text)


def _measure(
    name: str,
    base: dict,
    task_list: list,
    fixtures: dict,
    jobs: int,
    setup: str,
    linked: dict,
    lock_wait: float,
) -> dict:
    """Do the runs of the gate. Give the valid records of each task, the first run first."""
    exp = runner.run_experiment(
        name,
        [base["arm"]],
        task_list,
        fixtures,
        repeats=1,
        model=base["model"],
        jobs=jobs,
        fingerprint=setup,
        linked=linked,
        lock_wait=lock_wait,
    )
    by_task: dict = {}
    for r in runner.load_results(exp):
        if r["status"] == "ok":
            by_task.setdefault(r["task"], []).append(r)
    again = [t for t in task_list if needs_more_runs(base, by_task.get(t["id"]))]
    if again:
        runner.run_experiment(
            name,
            [base["arm"]],
            again,
            fixtures,
            repeats=2,
            first_rep=1,
            model=base["model"],
            jobs=jobs,
            fingerprint=setup,
            linked=linked,
            lock_wait=lock_wait,
            # The live setup can change during the gate. These runs measure the same copy.
            same_templates=True,
        )
        by_task = {}
        for r in sorted(runner.load_results(exp), key=lambda r: r["rep"]):
            if r["status"] == "ok":
                by_task.setdefault(r["task"], []).append(r)
    return by_task


def run_gate(
    *,
    note: bool,
    changes: list | None = None,
    fingerprint: dict | None = None,
    lock_wait: float = 0,
    jobs: int = 1,
    task: str = "",
) -> int:
    """Do the gate. Give 0 for pass, 1 for fail, 2 for an error.

    `task` is a tracker task of the caller. It gets a note with the result.
    """
    from . import watch

    if not baseline_file().is_file():
        print("No baseline. Do 'setup-bench baseline' first.", file=sys.stderr)
        return 2
    base = json.loads(baseline_file().read_text())
    all_tasks, fixtures = tasks.load(gate_only=True)
    task_list = [t for t in all_tasks if t["id"] in base["gate"]["tasks"]]
    defs = base.get("task_defs") or {}
    edited = [
        t["id"]
        for t in task_list
        if t["id"] in defs and defs[t["id"]] != tasks.definition(t, fixtures)
    ]
    # Each gate run gets its own experiment, also if two runs start in the same second.
    stamp = "gate-" + time.strftime("%Y%m%d-%H%M%S")
    name, count = stamp, 1
    while runner.exp_dir(name).exists():
        count += 1
        name = f"{stamp}-{count}"
    fp = fingerprint or watch.fingerprint()
    setup, linked = watch.setup_hash(fp), watch.linked_parts(fp)
    try:
        if edited:
            raise runner.SetupChanged(
                f"these tasks changed after the baseline: {', '.join(edited)}. Do 'setup-bench baseline' again."
            )
        by_task = _measure(
            name, base, task_list, fixtures, jobs, setup, linked, lock_wait
        )
        ev = evaluate(base, by_task)
    except runner.SetupChanged as e:
        # The result is an error. It gets a record and a note, as each other error.
        ev = {"result": "error", "reasons": [str(e)], "valid": 0.0}
    line = summary_line(ev, changes)
    record = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "exp": name,
        "baseline": base["exp"],
        "fingerprint": fp["hash"],
        "parts": fp["parts"],
        "changes": changes or [],
        **ev,
    }
    gate_dir().mkdir(parents=True, exist_ok=True)
    record_file = gate_dir() / f"{name}.json"
    record_file.write_text(json.dumps(record, indent=1) + "\n")
    (gate_dir() / "latest.json").write_text(json.dumps(record, indent=1) + "\n")
    with (gate_dir() / "history.jsonl").open("a") as f:
        f.write(
            json.dumps(
                {
                    k: record.get(k)
                    for k in (
                        "time",
                        "exp",
                        "result",
                        "ctx",
                        "ctx_ratio",
                        "tok",
                        "tok_ratio",
                        "score",
                        "reasons",
                        "changes",
                    )
                }
            )
            + "\n"
        )
    print(line)
    print(f"record: {record_file}")
    if ev["result"] in ("pass", "fail"):
        # The watcher must not start a second gate for the setup that this run measured.
        watch.mark_gated(fp)
    if note:
        write_notes(ev, line, record_file)
    if task:
        note_on_task(task, f"setup-bench: {line} Record: {record_file}")
    return {"pass": 0, "fail": 1}.get(ev["result"], 2)


def cmd_gate(a: argparse.Namespace) -> int:
    return run_gate(
        note=a.note,
        changes=a.change or None,
        lock_wait=a.lock_wait,
        jobs=a.jobs,
        task=a.task,
    )


def cmd_baseline(a: argparse.Namespace) -> int:
    from . import watch

    name = a.exp or "baseline-" + time.strftime("%Y%m%d-%H%M")
    if not a.from_exp:
        task_list, fixtures = tasks.load([x for x in a.tiers.split(",") if x] or None)
        fp = watch.fingerprint()
        runner.run_experiment(
            name,
            ["live"],
            task_list,
            fixtures,
            repeats=a.repeats,
            model=a.model,
            jobs=a.jobs,
            fingerprint=watch.setup_hash(fp),
            linked=watch.linked_parts(fp),
            lock_wait=a.lock_wait,
        )
    base = make_baseline(a.from_exp or name)
    f = baseline_file()
    if f.is_file():
        old = json.loads(f.read_text())
        shutil.copy2(f, f.with_name(f"baseline-{old.get('created', 0)}.json"))
    paths.save_json(f, base)
    g = base["gate"]
    print(f"baseline saved: {f}")
    print(
        f"start context {g['first_ctx']:.0f} tokens (sd {g['first_ctx_sd']:.0f}), fast tier {g['tok_mean']:.0f} tokens for each run of the tier (sd {g['tok_sd']:.0f}), {len(g['tasks'])} gate tasks"
    )
    print(report.render_summary({"live": {**base["summary"], "tasks": {}}}))
    return 0


def add_parsers(sub: argparse._SubParsersAction) -> None:
    s = sub.add_parser(
        "gate", help="measure the fast tier and compare it with the baseline"
    )
    s.add_argument(
        "--note", action="store_true", help="write the result to the gate log in the tracker"
    )
    s.add_argument(
        "--task", default="", help="a tracker task that gets a note with the result"
    )
    s.add_argument(
        "--change",
        action="append",
        default=[],
        help="one line that names a change (the option can occur more than one time)",
    )
    s.add_argument("--jobs", type=int, default=1)
    s.add_argument(
        "--lock-wait",
        type=float,
        default=3600,
        help="seconds to wait for a different job of setup-bench",
    )
    s.set_defaults(fn=cmd_gate)

    s = sub.add_parser(
        "baseline", help="measure the live setup with repeats and save the baseline"
    )
    s.add_argument(
        "--exp", default="", help="name of the experiment (default: baseline-DATE)"
    )
    s.add_argument(
        "--from-exp",
        default="",
        help="make the baseline from an experiment that exists",
    )
    s.add_argument("--tiers", default="")
    s.add_argument("--repeats", type=int, default=3)
    s.add_argument("--model", default="sonnet")
    s.add_argument("--jobs", type=int, default=1)
    s.add_argument("--lock-wait", type=float, default=0)
    s.set_defaults(fn=cmd_baseline)
