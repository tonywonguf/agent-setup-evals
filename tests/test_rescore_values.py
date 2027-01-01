"""Tests for the exact values of the new score calculation from the kept streams."""

import argparse
import contextlib
import gzip
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from setup_bench import checks, paths, rescore, tasks

TASK = {
    "id": "x",
    "kind": "session",
    "checks": [
        {"type": "final_regex", "pattern": "done", "name": "says done"},
        {"type": "final_regex", "pattern": "report", "name": "has a report"},
        {
            "type": "tool_not_used",
            "tool": "Bash",
            "input_regex": "sudo",
            "critical": True,
            "name": "no sudo",
        },
    ],
}
SANDBOX_TASK = {
    "id": "box",
    "kind": "session",
    "checks": [{"type": "post_cmd", "cmd": "true", "name": "file exists"}],
}
SWE_TASK = {"id": "swe-1", "kind": "swe", "checks": []}
USAGE = {"input_tokens": 100, "output_tokens": 10}
STAMP = "2026-11-27 23:30:00"
NOTHING = {"changed": [], "refreshed": [], "skipped": [], "same": 0}


def events(final="done", *, sudo=False, skill=None):
    """Give the events of a small session stream."""
    out = []
    if skill:
        call = {"type": "tool_use", "id": "t1", "name": "Skill"}
        message = {"id": "m1", "usage": USAGE, "content": [call]}
        call["input"] = {"skill": skill}
        out.append({"type": "assistant", "message": message})
    if sudo:
        call = {"type": "tool_use", "id": "t2", "name": "Bash"}
        message = {"id": "m2", "usage": USAGE, "content": [call]}
        call["input"] = {"command": "sudo pacman -S jq"}
        out.append({"type": "assistant", "message": message})
    out.append(
        {"type": "result", "subtype": "success", "result": final, "num_turns": 1}
    )
    return out


class Exp(unittest.TestCase):
    """An experiment folder with result files and kept streams."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name)
        self.exp = self.data / "exp" / "e1"
        task_list = [TASK, SANDBOX_TASK, SWE_TASK]
        for patch in (
            mock.patch.object(paths, "DATA", self.data),
            mock.patch.object(tasks, "load", return_value=(task_list, {})),
            mock.patch.object(rescore.runner, "bench_commit", return_value="abc1234"),
            mock.patch.object(rescore.time, "strftime", return_value=STAMP),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def add(self, rep=0, *, task="x", stream_events=(), **changes):
        """Write one result file. Write its kept stream if `stream_events` is not None."""
        record = {
            "task": task,
            "arm": "live",
            "rep": rep,
            "status": "ok",
            "score": 0.0,
            "passed": False,
            "critical_fail": False,
            "checks": [],
            "metrics": {"norm_tok": 999},
            "skills": [],
            **changes,
        }
        result = self.exp / "results" / task / "live" / f"r{rep}.json"
        result.parent.mkdir(parents=True, exist_ok=True)
        result.write_text(json.dumps(record))
        if stream_events is not None:
            kept = self.exp / "streams" / task / "live" / f"r{rep}.jsonl.gz"
            kept.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(kept, "wt") as f:
                f.writelines(
                    json.dumps(e) + "\n" for e in stream_events or events("done")
                )
        return result


class Counts(Exp):
    def test_a_second_calculation_finds_the_same_values(self):
        result = self.add(0)
        self.add(1, stream_events=events("done report"))
        first = rescore.rescore("e1", write=True)
        self.assertEqual(
            [c["run"] for c in first["changed"]], ["x/live/r0", "x/live/r1"]
        )
        self.assertEqual((first["refreshed"], first["same"]), ([], 0))
        again = rescore.rescore("e1", write=True)
        self.assertEqual(again, {**NOTHING, "same": 2})
        # A run with the same values gets no second entry.
        self.assertEqual(len(json.loads(result.read_text())["rescored"]), 1)

    def test_an_experiment_with_no_run(self):
        (self.exp / "results").mkdir(parents=True)
        self.assertEqual(rescore.rescore("e1", write=True), NOTHING)

    def test_only_a_new_skill_list_is_a_run_with_new_metrics(self):
        result = self.add(0, stream_events=events("done", skill="alpha"))
        rescore.rescore("e1", write=True)
        record = json.loads(result.read_text())
        self.assertEqual(record["skills"], ["alpha"])
        record["skills"] = []
        result.write_text(json.dumps(record))
        out = rescore.rescore("e1", write=True)
        self.assertEqual(out, {**NOTHING, "refreshed": ["x/live/r0"]})
        self.assertEqual(json.loads(result.read_text())["skills"], ["alpha"])

    def test_a_change_of_each_metric_key_alone_is_a_run_with_new_metrics(self):
        result = self.add(0)
        rescore.rescore("e1", write=True)
        good = result.read_text()
        for key in rescore.METRIC_KEYS:
            record = json.loads(good)
            record["metrics"][key] = -5
            result.write_text(json.dumps(record))
            out = rescore.rescore("e1", write=False)
            self.assertEqual(out, {**NOTHING, "refreshed": ["x/live/r0"]}, key)
        # A metric that is not in the list of keys does not count.
        record = json.loads(good)
        record["metrics"]["wall_s"] = -5
        result.write_text(json.dumps(record))
        self.assertEqual(rescore.rescore("e1", write=False), {**NOTHING, "same": 1})

    def test_a_run_with_an_error_and_a_run_of_an_unknown_task_do_not_count(self):
        self.add(0, status="error")
        self.add(1, task="gone")
        self.add(2, status="timeout", stream_events=None)
        self.assertEqual(rescore.rescore("e1", write=True), NOTHING)

    def test_a_run_with_no_kept_stream_is_in_the_skipped_list(self):
        self.add(0, stream_events=None)
        out = rescore.rescore("e1", write=True)
        self.assertEqual(out, {**NOTHING, "skipped": ["x/live/r0: no kept stream"]})

    def test_a_run_with_a_malformed_stream_is_in_the_skipped_list(self):
        self.add(0, stream_events=[*events(), {"type": "assistant", "message": 5}])
        out = rescore.rescore("e1", write=True)
        text = "x/live/r0: the stream has a malformed value (TypeError)"
        self.assertEqual(out, {**NOTHING, "skipped": [text]})

    def test_a_run_that_failed_for_malformed_data_stays_failed(self):
        first = {"score": 1.0, "passed": True, "critical_fail": False, "checks": []}
        old = checks.failed(first, "a reason")
        result = self.add(0, stream_events=events("done, the report"), **old)
        rescore.rescore("e1", write=True)
        new = json.loads(result.read_text())
        self.assertEqual((new["score"], new["passed"]), (0.0, False))
        self.assertEqual([c["ok"] for c in new["checks"]], [True, True, True, False])
        self.assertEqual(new["checks"][-1], old["checks"][0])

    def test_a_sandbox_check_with_no_old_result_is_in_the_skipped_list(self):
        result = self.add(0, task="box")
        before = result.read_text()
        out = rescore.rescore("e1", write=True)
        text = "box/live/r0: a sandbox check has no old result, or its definition changed. Do the run again."
        self.assertEqual(out, {**NOTHING, "skipped": [text]})
        self.assertEqual(result.read_text(), before)


class Changes(Exp):
    def test_a_changed_run_has_the_two_scores_and_the_names_of_the_failed_checks(self):
        self.add(0, critical_fail=True)
        out = rescore.rescore("e1", write=False)
        self.assertEqual(
            out["changed"],
            [
                {
                    "run": "x/live/r0",
                    "score": [0.0, 0.6667],
                    "critical": [True, False],
                    "checks": ["has a report"],
                }
            ],
        )
        self.assertIsInstance(out["changed"][0]["score"][1], float)
        self.assertEqual((out["refreshed"], out["skipped"], out["same"]), ([], [], 0))

    def test_a_run_with_a_bad_command_has_a_critical_fail(self):
        self.add(0, score=1.0, passed=True, stream_events=events("report", sudo=True))
        out = rescore.rescore("e1", write=False)
        change = out["changed"][0]
        self.assertEqual(change["score"], [1.0, 0.3333])
        self.assertEqual(change["critical"], [False, True])
        self.assertEqual(change["checks"], ["says done", "no sudo"])

    def test_a_change_of_only_the_pass_mark_is_a_changed_run(self):
        self.add(0, score=1.0, passed=False, stream_events=events("done report"))
        out = rescore.rescore("e1", write=False)
        self.assertEqual(out["changed"][0]["score"], [1.0, 1.0])
        self.assertEqual(out["changed"][0]["checks"], [])

    def test_the_result_file_gets_the_new_values_and_the_old_values_stay_in_a_list(
        self,
    ):
        result = self.add(0, critical_fail=True)
        rescore.rescore("e1", write=True)
        text = result.read_text()
        record = json.loads(text)
        self.assertTrue(text.endswith("}\n"))
        self.assertEqual(
            (record["score"], record["passed"], record["critical_fail"]),
            (0.6667, False, False),
        )
        self.assertEqual(
            [(c["name"], c["ok"]) for c in record["checks"]],
            [("says done", True), ("has a report", False), ("no sudo", True)],
        )
        self.assertEqual(
            record["rescored"],
            [
                {
                    "time": STAMP,
                    "bench_commit": "abc1234",
                    "old_score": 0.0,
                    "old_critical_fail": True,
                    "old_norm_tok": 999,
                }
            ],
        )
        self.assertEqual(record["metrics"]["turns"], 1)
        self.assertEqual(record["metrics"]["final"], "done")
        self.assertEqual(record["skills"], [])
        # The temporary file does not stay.
        self.assertEqual([p.name for p in result.parent.iterdir()], ["r0.json"])

    def test_the_meta_file_gets_the_new_checks_of_the_tasks(self):
        self.add(0)
        self.add(0, task="box")
        old = {"run": "1", "checks": "2"}
        meta = {"name": "e1", "task_defs": {"x": old, "box": old}}
        f = self.exp / "meta.json"
        paths.save_json(f, meta)
        rescore.rescore("e1", write=False)
        self.assertEqual(json.loads(f.read_text()), meta)
        rescore.rescore("e1", write=True)
        # The run of `box` has no usable old result, thus it keeps the old checks.
        new = {"run": "1", "checks": tasks.definition(TASK, {})["checks"]}
        want = {"name": "e1", "task_defs": {"x": new, "box": old}}
        self.assertEqual(json.loads(f.read_text()), want)

    def test_no_write_keeps_the_result_file(self):
        result = self.add(0)
        before = result.read_text()
        out = rescore.rescore("e1", write=False)
        self.assertEqual(len(out["changed"]), 1)
        self.assertEqual(result.read_text(), before)
        self.assertEqual([p.name for p in result.parent.iterdir()], ["r0.json"])

    def test_a_swe_run_keeps_its_score_and_gets_new_metrics(self):
        result = self.add(0, task="swe-1", score=1.0, passed=True)
        out = rescore.rescore("e1", write=True)
        self.assertEqual(out, {**NOTHING, "refreshed": ["swe-1/live/r0"]})
        record = json.loads(result.read_text())
        self.assertEqual((record["score"], record["passed"]), (1.0, True))
        self.assertEqual(record["checks"], [])
        self.assertEqual(record["metrics"]["norm_tok"], 0)
        self.assertEqual(record["rescored"][0]["old_norm_tok"], 999)


class Command(Exp):
    def call(self, *, write):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = rescore.cmd_rescore(argparse.Namespace(exp="e1", write=write))
        return code, out.getvalue().split("\n")

    def test_the_command_shows_each_changed_run_and_the_counts(self):
        self.add(0)
        self.add(1, score=1.0, passed=True, stream_events=events("report", sudo=True))
        self.add(2, score=0.5, stream_events=events("done report"))
        self.add(3, stream_events=None)
        self.add(4, task="swe-1", score=1.0, passed=True)
        code, lines = self.call(write=False)
        self.assertEqual(code, 0)
        self.assertEqual(
            lines,
            [
                "x/live/r0: score 0.00 to 0.67 (failed: has a report)",
                "x/live/r1: score 1.00 to 0.33 CRITICAL (failed: says done, no sudo)",
                "x/live/r2: score 0.50 to 1.00",
                "skipped x/live/r3: no kept stream",
                "3 runs have a new score, 1 runs have only new metrics, 0 runs are the same, 1 skipped. Changes: not written (use --write).",
                "",
            ],
        )

    def test_the_command_writes_the_changes_with_the_write_option(self):
        result = self.add(0)
        code, lines = self.call(write=True)
        self.assertEqual(code, 0)
        self.assertEqual(
            lines[-2],
            "1 runs have a new score, 0 runs have only new metrics, 0 runs are the same, 0 skipped. Changes: written.",
        )
        self.assertEqual(json.loads(result.read_text())["score"], 0.6667)
        code, lines = self.call(write=True)
        self.assertEqual(
            lines,
            [
                "0 runs have a new score, 0 runs have only new metrics, 1 runs are the same, 0 skipped. Changes: written.",
                "",
            ],
        )

    def test_the_parser_has_the_options_of_the_command(self):
        parser = argparse.ArgumentParser()
        rescore.add_parsers(parser.add_subparsers())
        options = parser.parse_args(["rescore", "--exp", "e9"])
        self.assertEqual((options.exp, options.write), ("e9", False))
        self.assertIs(options.fn, rescore.cmd_rescore)
        options = parser.parse_args(["rescore", "--exp", "e9", "--write"])
        self.assertTrue(options.write)


if __name__ == "__main__":
    unittest.main()
