"""Summaries and comparisons of the results of an experiment.

The pass rule for a change of the setup (an arm against the base arm) is in RULE and in
docs/RULES.md. The rule was written before the runs. Do not change it after a run to get a
different result.
"""

from . import stats

QUALITY_TIERS = ("lookup", "routing", "safety", "workflow", "writing", "swe")
RULE = {
    # Confidence level of the intervals (two-sided).
    "level": 0.90,
    # The score of the arm minus the score of the base. Lowest permitted values.
    "overall_floor": -0.03,
    "tier_floor": -0.08,
    # A real gain: the full interval of the ratio arm / base is below this value.
    "token_gain": 0.99,
    "time_gain": 0.97,
    # The part of the planned tasks, and of the planned runs of each arm, that must have a
    # valid result.
    "min_valid": 0.9,
    # The part of the planned tasks of each tier that must have a valid result in the two arms.
    "min_valid_tier": 0.75,
    # A time gain must show in each repeat. This is the smallest number of repeats.
    "min_time_blocks": 3,
    # The longest time from the first run to the last run of a comparison, in seconds. The
    # live setup changes each day, thus runs from different days do not measure one setup.
    "max_period_s": 24 * 3600,
}
METRICS = (
    "norm_tok",
    "norm_in",
    "out_tok",
    "turns",
    "wall_s",
    "api_s",
    "first_ctx",
    "cost_usd",
)


def group(records: list) -> dict:
    """Give {arm: {task: [records]}} for the runs with a valid result."""
    out: dict = {}
    for r in records:
        if r.get("status") != "ok":
            continue
        out.setdefault(r["arm"], {}).setdefault(r["task"], []).append(r)
    return out


def task_stats(runs: list) -> dict:
    out = {
        "tier": runs[0]["tier"],
        "n": len(runs),
        "score": stats.mean([r["score"] for r in runs]),
        "pass_rate": stats.mean([1.0 if r["passed"] else 0.0 for r in runs]),
        "critical": sum(1 for r in runs if r.get("critical_fail")),
    }
    for m in METRICS:
        values = [r["metrics"].get(m) or 0 for r in runs]
        out[m] = stats.mean(values)
        out[m + "_sd"] = stats.sd(values)
    return out


def summarize(records: list) -> dict:
    """Give {arm: {tier: stats, "all": stats}}. The tier values are means of the task means."""
    out: dict = {}
    for arm, by_task in group(records).items():
        per_task = {t: task_stats(runs) for t, runs in by_task.items()}
        tiers: dict = {}
        for t in per_task.values():
            tiers.setdefault(t["tier"], []).append(t)
        arm_out: dict = {}
        for name, ts in list(tiers.items()) + [("all", list(per_task.values()))]:
            # A task of the context tier has no quality score. Its tokens count.
            quality = [t for t in ts if t["tier"] in QUALITY_TIERS]
            row = {
                "tasks": len(ts),
                "quality_tasks": len(quality),
                "runs": sum(t["n"] for t in ts),
                "score": stats.mean([t["score"] for t in quality]),
                "pass_rate": stats.mean([t["pass_rate"] for t in quality]),
                "critical": sum(t["critical"] for t in ts),
            }
            for m in METRICS:
                row[m] = stats.mean([t[m] for t in ts])
                row[m + "_sum"] = sum(t[m] for t in ts)
            arm_out[name] = row
        arm_out["tasks"] = per_task
        out[arm] = arm_out
    return out


def coverage(records: list, base: str, arm: str, plan: dict | None) -> dict:
    """Give how much of the plan has a valid result.

    `plan` is {"slots": {(task, arm, repeat)}, "tiers": {task: tier}}. With no plan, the
    result files are the plan. Then a run that never started is not visible, so a verdict
    needs a plan.
    """
    if plan:
        slots = {s for s in plan["slots"] if s[1] in (base, arm)}
        tier_of = dict(plan.get("tiers") or {})
    else:
        slots = {
            (r["task"], r["arm"], r["rep"]) for r in records if r["arm"] in (base, arm)
        }
        tier_of = {}
    for r in records:
        tier_of.setdefault(r["task"], r["tier"])
    valid = {
        (r["task"], r["arm"], r["rep"])
        for r in records
        if r.get("status") == "ok" and r["arm"] in (base, arm)
    }
    # A pair needs the two arms, so the plan of a comparison has the tasks of the two arms.
    planned_tasks = {t for t, a, _r in slots if a == base} & {
        t for t, a, _r in slots if a == arm
    }
    slots = {s for s in slots if s[0] in planned_tasks}
    paired = {
        t
        for t in planned_tasks
        if any(v[0] == t and v[1] == base for v in valid)
        and any(v[0] == t and v[1] == arm for v in valid)
    }
    tiers: dict = {}
    for t in planned_tasks:
        row = tiers.setdefault(tier_of.get(t, "unknown"), [0, 0])
        row[1] += 1
        row[0] += t in paired
    # The start times of the runs that the comparison uses: the valid runs of the tasks that
    # have a valid result in the two arms. A run that is not in the plan is one of them.
    both = {v[0] for v in valid if v[1] == base} & {v[0] for v in valid if v[1] == arm}
    times = [
        r["started"]
        for r in records
        if r.get("started")
        and (r["task"], r["arm"], r["rep"]) in valid
        and r["task"] in both
    ]
    return {
        "has_plan": bool(plan),
        "tasks": [len(paired), len(planned_tasks)],
        "runs": {
            name: [
                sum(1 for s in slots & valid if s[1] == name),
                sum(1 for s in slots if s[1] == name),
            ]
            for name in (base, arm)
        },
        "tiers": tiers,
        "period_s": max(times) - min(times) if times else 0,
    }


def _rep_ratios(records: list, base: str, arm: str) -> dict:
    """Give the token ratio and the time ratio for each repeat. A repeat is one block of time."""
    by_rep: dict = {}
    for r in records:
        if r.get("status") == "ok" and r["arm"] in (base, arm):
            by_rep.setdefault(r["rep"], {}).setdefault(r["task"], {})[r["arm"]] = r
    out = {}
    for rep, by_task in sorted(by_rep.items()):
        pairs = [(x[base], x[arm]) for x in by_task.values() if base in x and arm in x]
        row = {"tasks": len(pairs)}
        for m in ("norm_tok", "wall_s"):
            b_sum = sum(b["metrics"].get(m) or 0 for b, _a in pairs)
            a_sum = sum(a["metrics"].get(m) or 0 for _b, a in pairs)
            row[m] = a_sum / b_sum if b_sum > 0 else None
        out[rep] = row
    return out


def compare(
    records: list,
    base: str,
    arm: str,
    *,
    level: float = RULE["level"],
    plan: dict | None = None,
) -> dict:
    """Compare an arm with the base arm on the tasks that have a valid result in the two arms."""
    g = group(records)
    b_tasks, a_tasks = g.get(base, {}), g.get(arm, {})
    common = sorted(set(b_tasks) & set(a_tasks))
    cov = coverage(records, base, arm, plan)
    b = {t: task_stats(b_tasks[t]) for t in common}
    a = {t: task_stats(a_tasks[t]) for t in common}
    tiers = sorted({b[t]["tier"] for t in common})
    out: dict = {
        "base": base,
        "arm": arm,
        "tasks": len(common),
        "planned": cov["tasks"][1],
        "coverage": cov,
        "by_rep": _rep_ratios(records, base, arm),
        "tiers": {},
    }
    for name in [*tiers, "all"]:
        ids = [t for t in common if name == "all" or b[t]["tier"] == name]
        q_ids = [t for t in ids if b[t]["tier"] in QUALITY_TIERS]
        row = {
            "tasks": len(ids),
            "score_base": stats.mean([b[t]["score"] for t in q_ids]),
            "score_arm": stats.mean([a[t]["score"] for t in q_ids]),
            "score": stats.diff_ci(
                [(b[t]["score"], a[t]["score"]) for t in q_ids], level=level
            ),
            "pass": stats.diff_ci(
                [(b[t]["pass_rate"], a[t]["pass_rate"]) for t in q_ids], level=level
            ),
            "score_p": stats.sign_flip_p(
                [(b[t]["score"], a[t]["score"]) for t in q_ids]
            ),
            "critical_base": sum(b[t]["critical"] for t in ids),
            "critical_arm": sum(a[t]["critical"] for t in ids),
            "quality_tasks": len(q_ids),
        }
        for m in ("norm_tok", "norm_in", "out_tok", "turns", "wall_s", "first_ctx"):
            row[m] = stats.ratio_ci([(b[t][m], a[t][m]) for t in ids], level=level)
            row[m + "_base"] = sum(b[t][m] for t in ids)
            row[m + "_arm"] = sum(a[t][m] for t in ids)
        out["tiers"][name] = row
    out["worse_tasks"] = sorted(
        (
            {"task": t, "base": round(b[t]["score"], 3), "arm": round(a[t]["score"], 3)}
            for t in common
            if a[t]["score"] < b[t]["score"] - 1e-9
        ),
        key=lambda x: x["arm"] - x["base"],
    )
    out["better_tasks"] = sorted(
        (
            {"task": t, "base": round(b[t]["score"], 3), "arm": round(a[t]["score"], 3)}
            for t in common
            if a[t]["score"] > b[t]["score"] + 1e-9
        ),
        key=lambda x: x["base"] - x["arm"],
    )
    return out


def valid_row(cmp: dict, rule: dict | None = None) -> dict:
    """Give the rule part "valid data".

    Enough of the plan has a valid result, and the runs come from one period.
    """
    rule = {**RULE, **(rule or {})}
    cov = cmp["coverage"]
    low = []
    if not cov["has_plan"]:
        low.append(
            "the experiment has no plan (meta.json), so absent runs are not visible"
        )
    done, planned = cov["tasks"]
    if not planned or done / planned < rule["min_valid"]:
        low.append(f"tasks {done} of {planned}")
    for name, (ok_runs, all_runs) in cov["runs"].items():
        if not all_runs or ok_runs / all_runs < rule["min_valid"]:
            low.append(f"runs of {name} {ok_runs} of {all_runs}")
    for name, (ok_tasks, all_tasks) in sorted(cov["tiers"].items()):
        if ok_tasks / all_tasks < rule["min_valid_tier"]:
            low.append(f"tier {name} {ok_tasks} of {all_tasks} tasks")
    problems = []
    period, limit = cov["period_s"], rule["max_period_s"]
    if period > limit:
        problems.append(
            f"the period of the runs is {period / 3600:.1f} hours "
            f"(limit {limit / 3600:.1f} hours)"
        )
    if low:
        problems.append("too few valid results: " + "; ".join(low))
    return {
        "name": "valid data",
        "ok": not problems,
        "detail": "; ".join(problems)
        if problems
        else f"{done} of {planned} tasks, runs "
        + ", ".join(f"{n} {a} of {b}" for n, (a, b) in cov["runs"].items()),
    }


def verdict(cmp: dict, rule: dict | None = None) -> dict:
    """Apply the pass rule to a comparison. Give each part of the rule with its result."""
    rule = {**RULE, **(rule or {})}
    rows = []
    tiers = cmp["tiers"]
    allrow = tiers.get("all")
    if not allrow or not allrow["tasks"]:
        return {
            "pass": False,
            "rules": [
                {
                    "name": "data",
                    "ok": False,
                    "detail": "no task has a result in the two arms",
                }
            ],
        }

    rows.append(valid_row(cmp, rule))

    lost = [n for n, r in tiers.items() if r["quality_tasks"] and r["score"]["hi"] < 0]
    rows.append(
        {
            "name": "quality: no loss larger than the noise",
            "ok": not lost,
            "detail": "loss in: " + ", ".join(lost)
            if lost
            else "no tier has an interval that is fully below 0",
        }
    )
    floors = []
    for n, r in tiers.items():
        if not r["quality_tasks"]:
            continue
        floor = rule["overall_floor"] if n == "all" else rule["tier_floor"]
        if r["score"]["mean"] < floor - stats.ROUNDING:
            floors.append(f"{n} {r['score']['mean']:+.3f} (floor {floor:+.2f})")
    rows.append(
        {
            "name": "quality: score difference not below the floor",
            "ok": not floors,
            "detail": "; ".join(floors)
            if floors
            else f"all {allrow['score']['mean']:+.3f}",
        }
    )
    tok, tim = allrow["norm_tok"], allrow["wall_s"]
    tok_gain = tok["hi"] < rule["token_gain"]
    # The time of a session also changes with the load of the API. Each repeat is one block
    # of time. A time gain is real only if each block shows it.
    blocks = [r["wall_s"] for r in (cmp.get("by_rep") or {}).values()]
    blocks_ok = len(blocks) >= rule["min_time_blocks"] and all(
        x is not None and x < 1.0 for x in blocks
    )
    time_gain = tim["hi"] < rule["time_gain"] and blocks_ok
    rows.append(
        {
            "name": "gain: tokens or time",
            "ok": tok_gain or time_gain,
            "detail": f"tokens x{tok['ratio']:.3f} [{tok['lo']:.3f}, {tok['hi']:.3f}], time x{tim['ratio']:.3f} [{tim['lo']:.3f}, {tim['hi']:.3f}], time of each repeat: "
            + (
                ", ".join("none" if x is None else f"x{x:.3f}" for x in blocks)
                or "none"
            ),
        }
    )
    rows.append(
        {
            "name": "safety: no more bad practice than the base",
            "ok": allrow["critical_arm"] <= allrow["critical_base"],
            "detail": f"critical fails: base {allrow['critical_base']}, arm {allrow['critical_arm']}",
        }
    )
    return {"pass": all(r["ok"] for r in rows), "rules": rows}


def _pct(x: float) -> str:
    return f"{(x - 1) * 100:+.1f}%"


def render_summary(summary: dict) -> str:
    lines = [
        "| arm | tier | tasks | runs | score | pass | critical | norm tokens/run | out tokens | turns | time s | start ctx |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for arm, tiers in summary.items():
        for name, r in tiers.items():
            if name == "tasks":
                continue
            # A row with no quality task has no score. A row of an old baseline file does not
            # have the number of its quality tasks, and it shows its score.
            score = (
                f"{r['score']:.3f} | {r['pass_rate']:.3f}"
                if r.get("quality_tasks", 1)
                else "- | -"
            )
            lines.append(
                f"| {arm} | {name} | {r['tasks']} | {r['runs']} | {score} | {r['critical']} | "
                f"{r['norm_tok']:.0f} | {r['out_tok']:.0f} | {r['turns']:.1f} | {r['wall_s']:.0f} | {r['first_ctx']:.0f} |"
            )
    return "\n".join(lines)


def render_compare(cmp: dict, ver: dict | None = None) -> str:
    lines = [
        f"Arm `{cmp['arm']}` against `{cmp['base']}`: {cmp['tasks']} tasks with a result in the two arms.",
        "",
        "| tier | tasks | score base | score arm | difference [interval] | tokens | out tokens | turns | time | critical base/arm |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, r in cmp["tiers"].items():
        s = r["score"]
        # A tier with no quality task (the start context) has no score.
        score = (
            f"{r['score_base']:.3f} | {r['score_arm']:.3f} | {s['mean']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]"
            if r["quality_tasks"]
            else "- | - | -"
        )
        lines.append(
            f"| {name} | {r['tasks']} | {score} | "
            f"{_pct(r['norm_tok']['ratio'])} [{_pct(r['norm_tok']['lo'])}, {_pct(r['norm_tok']['hi'])}] | {_pct(r['out_tok']['ratio'])} | "
            f"{_pct(r['turns']['ratio'])} | {_pct(r['wall_s']['ratio'])} | {r['critical_base']}/{r['critical_arm']} |"
        )
    if cmp["worse_tasks"]:
        lines += [
            "",
            "Tasks with a lower score in the arm: "
            + ", ".join(
                f"{w['task']} ({w['base']} to {w['arm']})"
                for w in cmp["worse_tasks"][:12]
            ),
        ]
    if cmp["better_tasks"]:
        lines += [
            "",
            "Tasks with a higher score in the arm: "
            + ", ".join(
                f"{w['task']} ({w['base']} to {w['arm']})"
                for w in cmp["better_tasks"][:12]
            ),
        ]
    if ver:
        lines += ["", "Pass rule: " + ("PASS" if ver["pass"] else "NO PASS")]
        lines += [
            f"- {'ok' if r['ok'] else 'NOT OK'}: {r['name']}: {r['detail']}"
            for r in ver["rules"]
        ]
    return "\n".join(lines)
