"""Calculate the scores of an experiment again from the kept session streams.

Use this after the repair of a check. No model call is necessary. A check that reads only the
stream (the last message, the commands, the tools, the skills) gets a new result. A check that
needs the sandbox (post_cmd) or the recorder programs (shim) keeps its old result, because
the sandbox of the run does not exist after the run.
"""

import argparse
import json
import time

from . import checks, paths, runner, stream, tasks

STREAM_TYPES = {
    "final_regex",
    "final_not_regex",
    "cmd_regex",
    "no_cmd_regex",
    "skill_loaded",
    "no_skill_loaded",
    "tool_used",
    "tool_not_used",
    "ended",
}


def from_stream(check: dict) -> bool:
    """Give True if the stream of the session is sufficient for this check."""
    if check["type"] == "any_of":
        return all(from_stream(c) for c in check["checks"])
    return check["type"] in STREAM_TYPES


def _no_post(_cmd: str) -> dict:
    raise RuntimeError("a stream check must not start a shell command")


LEGACY = (
    "legacy"  # a result from before the records had the hash of the check definition
)
METRIC_KEYS = ("norm_tok", "norm_in", "first_ctx", "out_tok", "turns", "calls")


def rescore_record(record: dict, task: dict, metrics: dict) -> dict | None:
    """Give the new score of one run, or None if a sandbox check has no usable old result.

    An old result is usable only if the definition of its check did not change.
    """
    old = list(record.get("checks") or [])
    results = []
    for check in task["checks"]:
        if from_stream(check):
            ok, detail = checks.evaluate(check, metrics, [], _no_post)
            results.append(checks.result_row(check, ok, detail))
            continue
        row = checks.result_row(check, False, "")
        kept = next(
            (c for c in old if c["name"] == row["name"] and c["type"] == row["type"]),
            None,
        )
        if kept is None or kept.get("def", LEGACY) not in (LEGACY, row["def"]):
            return None
        old.remove(kept)
        results.append(
            {
                **row,
                "ok": kept["ok"],
                "detail": kept["detail"],
                "def": kept.get("def", LEGACY),
            }
        )
    critical = bool(task.get("critical"))
    scored = checks.total(results, critical=critical)
    fault = next((c for c in old if c["type"] == checks.SESSION_DATA), None)
    reason = fault["detail"] if fault else checks.session_error(metrics)
    return checks.failed(scored, reason, critical=critical) if reason else scored


def rescore(exp_name: str, *, write: bool) -> dict:
    """Calculate the scores and the metrics of all runs again from the kept streams.

    Give the runs with a new score, the runs with only new metrics, and the runs to skip.
    """
    exp = runner.exp_dir(exp_name)
    task_list, fixtures = tasks.load(list(tasks.ALL_TIERS))
    by_id = {t["id"]: t for t in task_list}
    changed, refreshed, skipped, same = [], [], [], 0
    for f in sorted((exp / "results").glob("*/*/r*.json")):
        record = json.loads(f.read_text())
        task = by_id.get(record["task"])
        key = f"{record['task']}/{record['arm']}/r{record['rep']}"
        if record.get("status") != "ok" or task is None:
            continue
        kept = (
            exp
            / "streams"
            / record["task"]
            / record["arm"]
            / f"r{record['rep']}.jsonl.gz"
        )
        if not kept.is_file():
            skipped.append(f"{key}: no kept stream")
            continue
        metrics = stream.parse(kept)
        if metrics["fault"]:
            skipped.append(f"{key}: {metrics['fault']}")
            continue
        before = (record["score"], record["passed"], record["critical_fail"])
        if task["kind"] == "swe":
            # The score of a SWE-bench run comes from the hidden tests. Only the metrics change.
            new = {}
        else:
            new = rescore_record(record, task, metrics)
            if new is None:
                skipped.append(
                    f"{key}: a sandbox check has no old result, or its definition changed. Do the run again."
                )
                continue
        after = (new["score"], new["passed"], new["critical_fail"]) if new else before
        new_metrics = runner.compact(metrics)
        new_skills = stream.skills_loaded(metrics)
        new_numbers = record.get("skills") != new_skills or any(
            record["metrics"].get(k) != new_metrics.get(k) for k in METRIC_KEYS
        )
        if before == after and not new_numbers:
            same += 1
            continue
        if before != after:
            changed.append(
                {
                    "run": key,
                    "score": [before[0], after[0]],
                    "critical": [before[2], after[2]],
                    "checks": [c["name"] for c in new["checks"] if not c["ok"]],
                }
            )
        else:
            refreshed.append(key)
        if write:
            record.setdefault("rescored", []).append(
                {
                    "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "bench_commit": runner.bench_commit(),
                    "old_score": before[0],
                    "old_critical_fail": before[2],
                    "old_norm_tok": record["metrics"].get("norm_tok"),
                }
            )
            record.update(new)
            record["metrics"] = new_metrics
            record["skills"] = new_skills
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(record, indent=1) + "\n")
            tmp.rename(f)
    meta = runner.load_meta(exp)
    if write and (defs := meta.get("task_defs")):
        # A task with a skipped run keeps the hash of the checks that gave its scores.
        for t in set(defs) & set(by_id) - {s.split("/")[0] for s in skipped}:
            defs[t]["checks"] = tasks.definition(by_id[t], fixtures)["checks"]
        paths.save_json(exp / "meta.json", meta)
    return {
        "changed": changed,
        "refreshed": refreshed,
        "skipped": skipped,
        "same": same,
    }


def cmd_rescore(a: argparse.Namespace) -> int:
    out = rescore(a.exp, write=a.write)
    for c in out["changed"]:
        print(
            f"{c['run']}: score {c['score'][0]:.2f} to {c['score'][1]:.2f}"
            + (" CRITICAL" if c["critical"][1] else "")
            + (f" (failed: {', '.join(c['checks'])})" if c["checks"] else "")
        )
    for s in out["skipped"]:
        print(f"skipped {s}")
    state = "written" if a.write else "not written (use --write)"
    print(
        f"{len(out['changed'])} runs have a new score, {len(out['refreshed'])} runs have only new metrics, "
        f"{out['same']} runs are the same, {len(out['skipped'])} skipped. Changes: {state}."
    )
    return 0


def add_parsers(sub: argparse._SubParsersAction) -> None:
    s = sub.add_parser(
        "rescore",
        help="calculate the scores again from the kept streams (no model call)",
    )
    s.add_argument("--exp", required=True)
    s.add_argument(
        "--write", action="store_true", help="write the new scores to the result files"
    )
    s.set_defaults(fn=cmd_rescore)
