"""The command line of setup-bench."""

import argparse
import json
import sys
import time
from pathlib import Path

from . import (
    checks,
    gate,
    mirror,
    paths,
    report,
    rescore,
    rules,
    runner,
    sandbox,
    style,
    tasks,
    watch,
)


def _csv(text: str) -> list:
    return [x for x in (text or "").split(",") if x]


def cmd_run(a: argparse.Namespace) -> int:
    arms = _csv(a.arms)
    repeats, model = a.repeats, a.model
    if a.stage:
        # The stage of an A/B rule gives the tasks, the number of runs and the model.
        if a.tiers or a.ids or a.gate_only or a.first_rep:
            raise tasks.TaskError(
                "with --stage, the stage gives the tasks. Do not use --tiers, --ids, --gate-only or --first-rep."
            )
        task_list, fixtures = rules.roster(a.stage)
        want = rules.STAGE_PLAN[a.stage]
        repeats, model = want["repeats"], want["model"]
    else:
        task_list, fixtures = tasks.load(
            _csv(a.tiers) or None, gate_only=a.gate_only, ids=_csv(a.ids) or None
        )
    if a.dry_run:
        print(
            f"{len(task_list)} tasks x {len(arms)} arms x {repeats} repeats = {len(task_list) * len(arms) * repeats} runs, model {model}"
        )
        for t in task_list:
            print(f"  {t['tier']:8} {t['id']}")
        return 0
    fp = watch.fingerprint()
    exp = runner.run_experiment(
        a.exp,
        arms,
        task_list,
        fixtures,
        repeats=repeats,
        model=model,
        jobs=a.jobs,
        first_rep=a.first_rep,
        fingerprint=watch.setup_hash(fp),
        linked=watch.linked_parts(fp),
        lock_wait=a.lock_wait,
        stage=a.stage,
    )
    print(report.render_summary(report.summarize(runner.load_results(exp))))
    return 0


def _tier_of() -> dict:
    return {t["id"]: t["tier"] for t in tasks.load(list(tasks.ALL_TIERS))[0]}


def _stage_data(name: str) -> tuple[list, dict, dict]:
    """Give (records, plan, meta) of one experiment."""
    exp = runner.exp_dir(name)
    plan = {"slots": runner.planned_runs(exp), "tiers": _tier_of()}
    return runner.load_results(exp), plan, runner.load_meta(exp)


def _warn_of_change(name: str, meta: dict) -> None:
    if parts := meta.get("setup_changed"):
        print(f"warning: {runner.changed_during(name, parts)}", file=sys.stderr)


def cmd_report(a: argparse.Namespace) -> int:
    _warn_of_change(a.exp, runner.load_meta(runner.exp_dir(a.exp)))
    records = runner.load_results(runner.exp_dir(a.exp))
    if not records:
        print(
            f"The experiment '{a.exp}' has no results in {runner.exp_dir(a.exp)}.",
            file=sys.stderr,
        )
        return 2
    summary = report.summarize(records)
    bad = [r for r in records if r.get("status") != "ok"]
    if a.json:
        for arm in summary.values():
            arm.pop("tasks", None)
        print(json.dumps({"summary": summary, "infra_errors": len(bad)}, indent=1))
        return 0
    print(report.render_summary(summary))
    if bad:
        print(
            f"\n{len(bad)} runs have no valid result: "
            + ", ".join(f"{r['task']}/{r['arm']}/r{r['rep']}" for r in bad[:10])
        )
    if a.tasks:
        print()
        for arm, tiers in summary.items():
            for tid, t in sorted(tiers["tasks"].items()):
                print(
                    f"{arm:14} {t['tier']:8} {tid:34} n={t['n']} score={t['score']:.2f} tok={t['norm_tok']:.0f}±{t['norm_tok_sd']:.0f} turns={t['turns']:.1f} crit={t['critical']}"
                )
    return 0


NO_STAGE = (
    "No stage: this output has no verdict. An experiment gets its stage from "
    "'setup-bench run --stage N'."
)


def cmd_compare(a: argparse.Namespace) -> int:
    """Compare arms with the base arm. An experiment with a stage also gets a verdict."""
    names = _csv(a.exp)
    records, slots, metas = [], set(), []
    for name in names:
        recs, plan, meta = _stage_data(name)
        _warn_of_change(name, meta)
        records += recs
        slots |= plan["slots"]
        metas.append(meta)
    stage = a.stage or (metas[0].get("stage", "") if len(metas) == 1 else "")
    if stage and len(names) != 1:
        raise tasks.TaskError(
            "a verdict for a stage needs one experiment, not a list of experiments"
        )
    plan = {"slots": slots, "tiers": _tier_of()} if slots else None
    found = {r["arm"] for r in records} | {s[1] for s in slots}
    arms = _csv(a.arm) or sorted(found - {a.base})
    out = {}
    for arm in arms:
        if stage:
            cmp, res = rules.stage_result(
                stage, a.rule, records, plan, metas[0], a.base, arm, _csv(a.targets)
            )
            title = f"Stage {stage} of rule {a.rule} ({rules.STAGE_PLAN[stage]['name']}), arm `{arm}`"
        else:
            cmp, res, title = report.compare(records, a.base, arm, plan=plan), None, ""
        out[arm] = {"compare": cmp, "stage": stage, "verdict": res}
        if not a.json:
            print(report.render_compare(cmp))
            print()
            print(rules.render(title, res) if res else NO_STAGE)
            print()
    if a.json:
        print(json.dumps(out, indent=1))
    return 0


def cmd_decide(a: argparse.Namespace) -> int:
    """Give the final result of an A/B test from the experiments of all its stages."""
    targets = _csv(a.targets)
    results: dict = {}
    metas: list = []

    group = a.arm
    if a.group:
        group_arm = mirror.load_arm(a.group)
        group = group_arm["name"]
        members = group_arm.get("members") or []
        if a.arm not in members:
            print(
                f"error: the arm '{a.arm}' is not a member of the group arm '{a.group}'",
                file=sys.stderr,
            )
            return 2
        print(
            f"Stages 3 and 4 use the group arm `{a.group}`. Their result counts only if all"
            f" members go live together: {', '.join(members)}.\n"
        )

    def stage(number: str, name: str, arm: str) -> list:
        records, plan, meta = _stage_data(name)
        metas.append(meta)
        _cmp, res = rules.stage_result(
            number, a.rule, records, plan, meta, a.base, arm, targets
        )
        results[
            f"Stage {number} ({rules.STAGE_PLAN[number]['name']}), experiment {name}, arm {arm}"
        ] = res
        return records

    full = stage("2", a.stage2, a.arm)
    stage("3", a.stage3, group)
    if a.stage4:
        stage("4", a.stage4, group)
    elif a.rule == "A2" and a.no_stage4:
        print(
            "Stage 4 (SWE-bench): not applicable. The change adds no text to the start context.\n"
        )
    else:
        results["Stage 4 (SWE-bench)"] = rules.no_data("no experiment (--stage4)")
    results["All stages"] = rules.same_arms(metas, a.base, a.arm, group)
    judge = Path(a.judge) if a.judge else None
    results["Stage 5 (second judge)"] = rules.judge_verdict(
        judge.read_text(errors="replace") if judge and judge.is_file() else ""
    )
    results["Stage 6 (writing rules)"] = rules.style_stage(
        style.summarize(full), a.base, a.arm
    )
    for name, res in results.items():
        print(rules.render(name, res))
        print()
    win = all(r["pass"] for r in results.values())
    print(
        f"Result for the arm `{a.arm}` (rule {a.rule}): "
        + ("WIN. All stages pass." if win else "NO WIN. Change nothing.")
    )
    return 0 if win else 1


def cmd_template(a: argparse.Namespace) -> int:
    arm = mirror.load_arm(a.arm)
    out = Path(a.out) if a.out else paths.CACHE / "templates" / "manual" / arm["name"]
    manifest = mirror.build_template(
        arm,
        out,
        link_credentials=a.link_credentials,
        config_path=a.config_path or paths.SB_CONFIG,
    )
    print(out)
    print(
        json.dumps({k: manifest[k] for k in ("arm", "base", "sha", "sizes")}, indent=1)
    )
    return 0


def cmd_shell(a: argparse.Namespace) -> int:
    """Do shell lines in a new sandbox. This is for the person who writes a task."""
    arm = mirror.load_arm(a.arm)
    tdir = paths.CACHE / "templates" / "manual" / arm["name"]
    manifest = mirror.build_template(arm, tdir)
    run_dir = paths.CACHE / "runs" / "manual" / f"shell-{int(time.time())}"
    sandbox.prepare_run(run_dir, tdir)
    binds = []
    if a.task:
        task_list, fixtures = tasks.load(ids=[a.task])
        binds = tasks.binds_for(task_list[0], fixtures)
        for line in task_list[0]["setup"]:
            r = sandbox.shell(run_dir, line, path_env=manifest["path_env"], binds=binds)
            if r["rc"] != 0:
                print(
                    f"setup line failed (rc {r['rc']}): {line[:100]}\n{r['stderr'][-400:]}",
                    file=sys.stderr,
                )
    rc = 0
    for script in a.script:
        r = sandbox.shell(run_dir, script, path_env=manifest["path_env"], binds=binds)
        sys.stdout.write(r["stdout"])
        sys.stderr.write(r["stderr"])
        rc = r["rc"]
    if a.keep:
        print(f"run folder: {run_dir}", file=sys.stderr)
    else:
        mirror._safe_rmtree(run_dir)
    return rc


def cmd_tasks(a: argparse.Namespace) -> int:
    """List the tasks. With --setup, do the setup of each task in a sandbox (no model call)."""
    task_list, fixtures = tasks.load(
        _csv(a.tiers) or None, gate_only=a.gate_only, ids=_csv(a.ids) or None
    )
    bad = 0
    for t in task_list:
        for c in t["checks"]:
            checks.validate(c)
    if not a.setup:
        for t in task_list:
            print(
                f"{t['tier']:8} {t['id']:28} gate={'yes' if t['gate'] else 'no ':3} checks={len(t['checks'])} turns={t['max_turns']}"
            )
        print(
            f"{len(task_list)} tasks, {sum(1 for t in task_list if t['gate'])} in the fast tier"
        )
        return 0
    arm = mirror.load_arm("live")
    tdir = paths.CACHE / "templates" / "manual" / "live"
    manifest = mirror.build_template(arm, tdir)
    for t in task_list:
        post_checks = [c for c in t["checks"] if c["type"] == "post_cmd"]
        if not t["setup"] and not post_checks:
            continue
        run_dir = paths.CACHE / "runs" / "manual" / f"tasks-{t['id']}"
        if run_dir.exists():
            mirror._safe_rmtree(run_dir)
        sandbox.prepare_run(run_dir, tdir)
        binds = tasks.binds_for(t, fixtures)
        state = "setup ok"
        for line in t["setup"]:
            r = sandbox.shell(run_dir, line, path_env=manifest["path_env"], binds=binds)
            if r["rc"] != 0:
                state = f"SETUP FAILED rc={r['rc']}: {line[:70]} :: {r['stderr'][-200:].strip()}"
                bad += 1
                break
        results = []
        for c in post_checks:
            r = sandbox.shell(
                run_dir, c["cmd"], path_env=manifest["path_env"], binds=binds
            )
            results.append(
                f"{c.get('name', 'post_cmd')}={'pass' if r['rc'] == c.get('rc', 0) else 'fail'}"
            )
        print(f"{t['id']:28} {state} | before the session: {'; '.join(results)}")
        mirror._safe_rmtree(run_dir)
    return 1 if bad else 0


def cmd_fingerprint(a: argparse.Namespace) -> int:
    fp = watch.fingerprint()
    print(
        json.dumps(
            fp if a.full else {"hash": fp["hash"], "parts": fp["parts"]}, indent=1
        )
    )
    return 0


def main(argv: list | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="setup-bench",
        description="Benchmark and regression gate for a Claude Code setup.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser(
        "run", help="do the runs of an experiment (tasks x arms x repeats)"
    )
    s.add_argument("--exp", required=True, help="name of the experiment")
    s.add_argument(
        "--arms",
        default="live",
        help="arm names, with commas (live, vanilla, or a file in arms/)",
    )
    s.add_argument("--tiers", default="", help="tiers, with commas (default: all)")
    s.add_argument("--ids", default="", help="only these task ids")
    s.add_argument(
        "--gate-only", action="store_true", help="only the tasks of the fast tier"
    )
    s.add_argument("--repeats", type=int, default=1)
    s.add_argument(
        "--first-rep", type=int, default=0, help="number of the first repeat"
    )
    s.add_argument("--model", default="sonnet")
    s.add_argument("--jobs", type=int, default=1, help="sessions at the same time")
    s.add_argument(
        "--lock-wait", type=float, default=0, help="seconds to wait for a different job"
    )
    s.add_argument("--dry-run", action="store_true")
    s.add_argument(
        "--stage",
        default="",
        choices=["", *rules.STAGE_PLAN],
        help="do the runs of this stage of an A/B rule (the stage gives the tasks, the repeats and the model)",
    )
    s.set_defaults(fn=cmd_run)

    s = sub.add_parser("report", help="show the results of an experiment")
    s.add_argument("--exp", required=True)
    s.add_argument("--tasks", action="store_true", help="show each task")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_report)

    s = sub.add_parser(
        "compare", help="compare arms with a base arm and apply the pass rule"
    )
    s.add_argument("--exp", required=True, help="one or more experiments, with commas")
    s.add_argument("--base", default="live")
    s.add_argument("--arm", default="", help="arm names (default: all other arms)")
    s.add_argument("--json", action="store_true")
    s.add_argument(
        "--stage",
        default="",
        choices=["", *rules.STAGE_PLAN],
        help="the stage of the rule (default: the stage of the experiment)",
    )
    s.add_argument("--rule", default="A1", choices=["A1", "A2"])
    s.add_argument("--targets", default="", help="target task ids for rule A2")
    s.set_defaults(fn=cmd_compare)

    s = sub.add_parser(
        "decide", help="give the final result of an A/B test from all its stages"
    )
    s.add_argument("--arm", required=True)
    s.add_argument("--base", default="live")
    s.add_argument("--rule", default="A1", choices=["A1", "A2"])
    s.add_argument("--targets", default="", help="target task ids for rule A2")
    s.add_argument("--stage2", required=True, help="experiment of the full test")
    s.add_argument("--stage3", required=True, help="experiment of the second model")
    s.add_argument("--stage4", default="", help="experiment of SWE-bench")
    s.add_argument(
        "--no-stage4",
        action="store_true",
        help="rule A2 only: the change adds no text to the start context",
    )
    s.add_argument(
        "--judge", default="", help="file with the answer of the second judge"
    )
    s.add_argument(
        "--group",
        default="",
        help="the group arm of stages 3 and 4, if these stages tested a group of changes",
    )
    s.set_defaults(fn=cmd_decide)

    s = sub.add_parser("template", help="make the config folder of an arm")
    s.add_argument("arm")
    s.add_argument("--out", default="")
    s.add_argument("--config-path", default="")
    s.add_argument("--link-credentials", action="store_true")
    s.set_defaults(fn=cmd_template)

    s = sub.add_parser(
        "tasks", help="list the tasks, or test their setup lines (no model call)"
    )
    s.add_argument("--tiers", default="")
    s.add_argument("--ids", default="")
    s.add_argument("--gate-only", action="store_true")
    s.add_argument(
        "--setup", action="store_true", help="do the setup of each task in a sandbox"
    )
    s.set_defaults(fn=cmd_tasks)

    s = sub.add_parser("shell", help="do shell lines in a new sandbox (no model call)")
    s.add_argument("script", nargs="+", help="shell lines; each line is one bash call")
    s.add_argument("--arm", default="live")
    s.add_argument("--task", default="", help="do the setup lines of this task first")
    s.add_argument("--keep", action="store_true", help="keep the run folder")
    s.set_defaults(fn=cmd_shell)

    s = sub.add_parser("fingerprint", help="show the fingerprint of the live setup")
    s.add_argument("--full", action="store_true")
    s.set_defaults(fn=cmd_fingerprint)

    gate.add_parsers(sub)
    rescore.add_parsers(sub)
    style.add_parsers(sub)
    watch.add_parsers(sub)

    a = p.parse_args(argv)
    started = time.time()
    try:
        return a.fn(a)
    except runner.StopJob as e:
        print(f"setup-bench stopped: {e}", file=sys.stderr)
        return 4
    except (mirror.ArmError, tasks.TaskError, sandbox.SandboxError) as e:
        print(f"setup-bench: {e}", file=sys.stderr)
        return 2
    finally:
        if time.time() - started > 60:
            print(f"time: {(time.time() - started) / 60:.1f} minutes", file=sys.stderr)
