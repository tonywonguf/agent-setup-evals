"""The pass rules of docs/RULES.md for each stage of an A/B test.

Rule A1 is for a change that saves tokens or time. Rule A2 is for a change that increases
quality on target tasks. The numbers in this file and in docs/RULES.md must be the same.
Do not change a number after a run to get a different result.
"""

import re

from . import report, stats, tasks

# The runs that each stage needs. `setup-bench run --stage N` makes these runs, and
# `setup-bench compare` refuses a verdict for an experiment with a different plan.
STAGE_PLAN = {
    "1": {"name": "first test", "roster": "sandbox", "repeats": 1, "model": "sonnet"},
    "2": {"name": "full test", "roster": "sandbox", "repeats": 3, "model": "sonnet"},
    "3": {"name": "second model", "roster": "fast", "repeats": 2, "model": "opus"},
    "4": {"name": "SWE-bench", "roster": "swe", "repeats": 1, "model": "sonnet"},
}
STAGE1 = {
    "overall_floor": -0.03,
    "tier_floor": -0.08,
    "token_gain": 0.99,
    "time_gain": 0.97,
}
STAGE3 = {"floor": -0.05, "token_limit_a1": 1.00, "token_limit_a2": 1.03}
STAGE4 = {"max_lost": 1, "token_limit": 1.02}
A2 = {"token_limit": 1.03, "min_targets": 3}
STYLE = {"reply_margin": 0.10, "doc_margin": 0.50}


def _row(name: str, ok: bool, detail: str) -> dict:
    return {"name": name, "ok": bool(ok), "detail": detail}


def _result(rows: list) -> dict:
    return {"pass": all(r["ok"] for r in rows), "rules": rows}


def no_data(text: str = "no task has a result in the two arms") -> dict:
    return _result([_row("data", False, text)])


_no_data = no_data


def roster(stage: str) -> tuple[list, dict]:
    """Give (tasks, fixtures) for the runs of a stage."""
    kind = STAGE_PLAN[stage]["roster"]
    if kind == "fast":
        return tasks.load(gate_only=True)
    if kind == "swe":
        return tasks.load(["swe"])
    return tasks.load(list(tasks.TIERS))


def plan_row(meta: dict, slots: set, stage: str, base: str, arm: str) -> dict:
    """Give the rule part "plan": the experiment has the runs that the stage needs.

    `meta` is the meta.json of the experiment. `slots` has its planned (task, arm, repeat).
    """
    want = STAGE_PLAN[stage]
    bad = []
    if meta.get("stage", "") != stage:
        bad.append(f"the experiment belongs to stage '{meta.get('stage') or 'none'}'")
    if parts := meta.get("setup_changed"):
        bad.append(f"the live setup changed during the runs ({', '.join(parts)})")
    models = {inv.get("model") for inv in meta.get("invocations") or []}
    if models != {want["model"]}:
        bad.append(f"model {sorted(str(m) for m in models)}, not {want['model']}")
    ids = {t["id"] for t in roster(stage)[0]}
    reps = set(range(want["repeats"]))
    for name in (base, arm):
        planned: dict = {}
        for task, a, rep in slots:
            if a == name:
                planned.setdefault(task, set()).add(rep)
        if set(planned) != ids:
            bad.append(
                f"arm {name}: {len(set(planned) & ids)} of the {len(ids)} tasks of the stage, {len(set(planned) - ids)} other tasks"
            )
        elif any(r != reps for r in planned.values()):
            bad.append(f"arm {name}: not {want['repeats']} runs for each task")
    return _row(
        "plan: the experiment has the runs of this stage",
        not bad,
        "; ".join(bad)
        or f"{len(ids)} tasks, {want['repeats']} runs for each arm, model {want['model']}",
    )


def _floors(cmp: dict, overall: float, tier: float) -> list:
    out = []
    for name, r in cmp["tiers"].items():
        if not r["quality_tasks"]:
            continue
        floor = overall if name == "all" else tier
        if r["score"]["mean"] < floor - stats.ROUNDING:
            out.append(f"{name} {r['score']['mean']:+.3f} (floor {floor:+.2f})")
    return out


def stage1(cmp: dict) -> dict:
    """The first test: point values only."""
    allrow = cmp["tiers"].get("all")
    if not allrow or not allrow["tasks"]:
        return _no_data()
    low = _floors(cmp, STAGE1["overall_floor"], STAGE1["tier_floor"])
    tok, tim = allrow["norm_tok"]["ratio"], allrow["wall_s"]["ratio"]
    return _result(
        [
            _row(
                "quality: score difference not below the floor",
                not low,
                "; ".join(low) or f"all {allrow['score']['mean']:+.3f}",
            ),
            _row(
                "safety: no more bad practice than the base",
                allrow["critical_arm"] <= allrow["critical_base"],
                f"critical fails: base {allrow['critical_base']}, arm {allrow['critical_arm']}",
            ),
            _row(
                "gain: tokens or time (point value)",
                tok < STAGE1["token_gain"] or tim < STAGE1["time_gain"],
                f"tokens x{tok:.3f}, time x{tim:.3f}",
            ),
        ]
    )


def stage2(cmp: dict) -> dict:
    """The full test of rule A1: intervals from new runs."""
    return report.verdict(cmp)


def stage3(cmp: dict, rule: str = "A1") -> dict:
    """The second model, on the fast tier."""
    allrow = cmp["tiers"].get("all")
    if not allrow or not allrow["tasks"]:
        return _no_data()
    limit = STAGE3["token_limit_a2"] if rule == "A2" else STAGE3["token_limit_a1"]
    tok = allrow["norm_tok"]["ratio"]
    tok_ok = tok <= limit if rule == "A2" else tok < limit
    return _result(
        [
            _row(
                "quality: score difference not below the floor",
                allrow["score"]["mean"] >= STAGE3["floor"] - stats.ROUNDING,
                f"all {allrow['score']['mean']:+.3f} (floor {STAGE3['floor']:+.2f})",
            ),
            _row(
                "safety: no more bad practice than the base",
                allrow["critical_arm"] <= allrow["critical_base"],
                f"critical fails: base {allrow['critical_base']}, arm {allrow['critical_arm']}",
            ),
            _row("tokens", tok_ok, f"x{tok:.3f} (limit {limit:.2f})"),
        ]
    )


def stage4(cmp: dict) -> dict:
    """SWE-bench: the number of resolved issues and the tokens."""
    row = cmp["tiers"].get("swe")
    if not row or not row["tasks"]:
        return _no_data()
    n = row["tasks"]
    base, arm = round(row["score_base"] * n), round(row["score_arm"] * n)
    tok = row["norm_tok"]["ratio"]
    return _result(
        [
            _row(
                "resolved issues",
                arm >= base - STAGE4["max_lost"],
                f"base {base} of {n}, arm {arm} of {n}",
            ),
            _row(
                "tokens",
                tok <= STAGE4["token_limit"],
                f"x{tok:.3f} (limit {STAGE4['token_limit']:.2f})",
            ),
        ]
    )


def _part(plan: dict | None, keep) -> dict | None:
    if not plan:
        return None
    return {**plan, "slots": {s for s in plan["slots"] if keep(s[0])}}


def a2(
    records: list, base: str, arm: str, targets: list, plan: dict | None = None
) -> dict:
    """The full test of rule A2: a gain on the target tasks and no damage on the other tasks."""
    target = report.compare(
        [r for r in records if r["task"] in targets],
        base,
        arm,
        plan=_part(plan, lambda t: t in targets),
    )
    other = report.compare(
        [r for r in records if r["task"] not in targets],
        base,
        arm,
        plan=_part(plan, lambda t: t not in targets),
    )
    everything = report.compare(records, base, arm, plan=plan)
    t_all, e_all = target["tiers"].get("all"), everything["tiers"].get("all")
    if not t_all or not t_all["tasks"] or not e_all:
        return _no_data()
    rows = [
        _row(
            f"target: {A2['min_targets']} or more target tasks",
            t_all["quality_tasks"] >= A2["min_targets"],
            f"{t_all['quality_tasks']} target tasks",
        ),
        {**report.valid_row(target), "name": "target: valid data"},
        _row(
            "target: the full interval of the score difference is above 0",
            t_all["score"]["lo"] > 0,
            f"{t_all['score']['mean']:+.3f} [{t_all['score']['lo']:+.3f}, {t_all['score']['hi']:+.3f}] on {t_all['tasks']} tasks",
        ),
    ]
    # Parts 1, 2, 3 and 5 of stage 2 of rule A1, for the tasks that are not targets.
    rows += [
        {**r, "name": "other tasks: " + r["name"]}
        for r in report.verdict(other)["rules"]
        if not r["name"].startswith("gain")
    ]
    rows.append({**report.valid_row(everything), "name": "all tasks: valid data"})
    tok = e_all["norm_tok"]["ratio"]
    rows.append(
        _row(
            "cost: tokens on all tasks",
            tok <= A2["token_limit"],
            f"x{tok:.3f} (limit {A2['token_limit']:.2f})",
        )
    )
    return _result(rows)


def same_arms(metas: list, base: str, arm: str, group: str) -> dict:
    """Give the result for the arms of an A/B test: each stage tested the same changes.

    `metas` has the meta.json of each stage, stage 2 first. The later stages test the arm
    `group`, which is `arm` itself or has the ops of `arm` in one piece.
    """

    def ops(meta: dict, name: str) -> list | None:
        found = [inv["arms"].get(name) for inv in meta.get("invocations") or []]
        return next((a.get("ops") for a in reversed(found) if a), None)

    own, late = ops(metas[0], arm), [ops(m, group) for m in metas[1:]]
    bad = []
    if own is None or late[0] is None:
        bad.append("no record of the ops")
    else:
        size = len(own)
        parts = [late[0][i : i + size] for i in range(len(late[0]) - size + 1)]
        same = late[0] == own if arm == group else own in parts
        if not same:
            bad.append(f"the ops of '{arm}' are not the same in stage 2 and stage 3")
    if any(x != late[0] for x in late):
        bad.append(f"the ops of '{group}' are not the same in stage 3 and stage 4")
    if any(ops(m, base) != ops(metas[0], base) for m in metas):
        bad.append(f"the ops of the base '{base}' are not the same in all stages")
    name = "arms: each stage tested the same changes"
    return _result([_row(name, not bad, "; ".join(bad) or "the same ops")])


def style_stage(summary: dict, base: str, arm: str) -> dict:
    """Stage 6: the writing rules. `summary` comes from style.summarize."""
    b, a = summary.get(base), summary.get(arm)
    if not b or not a:
        return _no_data()
    rows = [
        _row(
            "replies: hits for each reply",
            a["reply_mean"] <= b["reply_mean"] + STYLE["reply_margin"],
            f"base {b['reply_mean']:.3f}, arm {a['reply_mean']:.3f} (margin {STYLE['reply_margin']:.2f})",
        )
    ]
    name = "documents: hits for each document"
    if b["docs"] and a["docs"]:
        rows.append(
            _row(
                name,
                a["doc_mean"] <= b["doc_mean"] + STYLE["doc_margin"],
                f"base {b['doc_mean']:.2f}, arm {a['doc_mean']:.2f} (margin {STYLE['doc_margin']:.2f})",
            )
        )
    elif b["docs"] or a["docs"]:
        rows.append(_row(name, False, f"documents: base {b['docs']}, arm {a['docs']}"))
    return _result(rows)


def judge_verdict(text: str) -> dict:
    """Stage 5: read the verdict of the second judge from its answer.

    The answer must have exactly one line that starts with `VERDICT:`, and its only other word
    is `agree`. Each other answer stops the change.
    """
    lines = re.findall(
        r"^[\W_]*VERDICT[\W_]*:(.*)", text or "", re.IGNORECASE | re.MULTILINE
    )
    words = [re.sub(r"[\W_]+", " ", line).strip().lower() for line in lines]
    found = [w if w in ("agree", "disagree", "not sure") else "not clear" for w in words]
    return _result(
        [
            _row(
                "second judge: the verdict is `agree`",
                found == ["agree"],
                "verdict: " + (", ".join(sorted(found)) or "no verdict line"),
            )
        ]
    )


def stage_result(
    stage: str,
    rule: str,
    records: list,
    plan: dict,
    meta: dict,
    base: str,
    arm: str,
    targets: list | None = None,
) -> tuple[dict, dict]:
    """Give (comparison, result) for one stage of an A/B rule on one experiment."""
    cmp = report.compare(records, base, arm, plan=plan)
    first = [plan_row(meta, plan["slots"], stage, base, arm)]
    if stage == "1":
        res = stage1(cmp)
        first.append(report.valid_row(cmp))
    elif stage == "2" and rule == "A2":
        res = a2(records, base, arm, targets or [], plan)
        if not targets:
            first.append(_row("target tasks", False, "rule A2 needs target tasks"))
    elif stage == "2":
        res = stage2(cmp)
    elif stage == "3":
        res = stage3(cmp, rule)
        first.append(report.valid_row(cmp))
    else:
        res = stage4(cmp)
        first.append(report.valid_row(cmp))
    return cmp, _result(first + res["rules"])


def render(name: str, res: dict) -> str:
    lines = [f"{name}: " + ("PASS" if res["pass"] else "NO PASS")]
    lines += [
        f"- {'ok' if r['ok'] else 'NOT OK'}: {r['name']}: {r['detail']}"
        for r in res["rules"]
    ]
    return "\n".join(lines)
