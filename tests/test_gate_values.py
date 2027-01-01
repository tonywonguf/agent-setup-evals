"""Tests for the exact limits, texts, files and exit codes of the regression gate."""

import argparse
import contextlib
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from setup_bench import gate, paths, runner, tasks, watch
from tests.test_gate import IDS, baseline, full_disk, gate_runs, result_record, run

STAMP = "20261127-230000"
LIVE = {"hash": "h-live", "parts": {"skills": "s1"}, "lines": {}}
PASS_TEXT = (
    "Gate PASS: start context 45600 tokens (+20.0%), tokens -10.0%, score 0.95 "
    "(baseline 0.98), 17 tasks, 60 minutes of session time."
)


def fixed_time(fmt, *_args):
    """Give a fixed time in each format that the gate uses."""
    return {
        "%Y%m%d-%H%M%S": STAMP,
        "%Y%m%d-%H%M": "20261127-2300",
        "%Y-%m-%d %H:%M:%S": "2026-11-27 23:00:00",
    }[fmt]


def small_base(count):
    """Give a baseline with the context probe and `count` other tasks."""
    base = baseline()
    keep = ["ctx-probe", *IDS[:count]]
    base["gate"]["tasks"] = keep
    base["gate"]["tok_runs"] = {t: base["gate"]["tok_runs"][t] for t in keep}
    return base


def all_runs(tok):
    """Give one good run with `tok` tokens for each task."""
    return {t: [run(tok=tok)] for t in ["ctx-probe", *IDS]}


def summary_event(**changes):
    return {
        "result": "pass",
        "ctx": 45600,
        "ctx_ratio": 1.2,
        "tok_ratio": 0.9,
        "score": 0.951,
        "score_base": 0.978,
        "tasks": 17,
        "wall_s": 3600,
        "reasons": [],
        "confirmed_fails": [],
        **changes,
    }


def write_results(data, exp, records):
    for r in records:
        f = data / "exp" / exp / "results" / r["task"] / r["arm"] / f"r{r['rep']}.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(r))


def base_records():
    """Give 3 complete repeats of a fast tier with the context probe and the task `a`."""
    out = []
    for rep, tok in enumerate((1000, 1100, 1200)):
        out.append(result_record("ctx-probe", rep, 100, tier="context"))
        out.append(result_record("a", rep, tok))
    return out


class Bench:
    """A stand-in for the runner. It writes one result file for each run of the plan."""

    def __init__(self, data):
        self.data = data
        self.calls = []
        # {(task, repeat): changes of the result record}
        self.results = {}

    def __call__(self, name, arms, task_list, fixtures, **options):
        self.calls.append(
            {
                "name": name,
                "arms": arms,
                "tasks": [t["id"] for t in task_list],
                "fixtures": fixtures,
                **options,
            }
        )
        first = options.get("first_rep", 0)
        records = [
            {
                **result_record(t["id"], rep, 1000, tier=t["tier"]),
                **self.results.get((t["id"], rep), {}),
            }
            for t in task_list
            for rep in range(first, first + options["repeats"])
        ]
        write_results(self.data, name, records)
        return self.data / "exp" / name


class Files(unittest.TestCase):
    def test_each_file_of_the_gate_is_in_the_data_folder(self):
        with mock.patch.object(paths, "DATA", Path("/x/data")):
            self.assertEqual(gate.baseline_file(), Path("/x/data/baseline.json"))
            self.assertEqual(gate.gate_dir(), Path("/x/data/gate"))
            self.assertEqual(gate.shadow_log(), Path("/x/data/gate/shadow.jsonl"))

    def test_the_configuration_is_saved_in_a_folder_that_does_not_exist(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(paths, "DATA", Path(tmp) / "a" / "b"),
        ):
            gate.save_config({"mode": "live"})
            gate.save_config({"mode": "live", "note_task": "T1"})
            self.assertEqual(gate.load_config(), {"mode": "live", "note_task": "T1"})

    def test_a_shadow_event_is_saved_in_a_folder_that_does_not_exist(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(paths, "DATA", Path(tmp) / "a" / "b"),
            mock.patch.object(gate, "_notify", return_value=(0, "")),
        ):
            count = gate.shadow_event(
                {"result": "pass"}, "Gate PASS: text", Path("/x/gate-1.json")
            )
            self.assertEqual(count, 1)
            self.assertEqual(gate.shadow_events()[0]["record"], "/x/gate-1.json")


class MakeBaselineValues(unittest.TestCase):
    GATE = (
        [{"id": "ctx-probe", "tier": "context"}, {"id": "a", "tier": "lookup"}],
        {},
    )

    def make(self, records, meta=None):
        """Make a baseline from the records. Give the baseline and the stand-in of tasks.load."""
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(paths, "DATA", Path(tmp)),
            mock.patch.object(tasks, "load", return_value=self.GATE) as load,
        ):
            write_results(Path(tmp), "b", records)
            if meta:
                paths.save_json(runner.exp_dir("b") / "meta.json", meta)
            return gate.make_baseline("b"), load

    def test_the_baseline_has_the_definitions_of_the_tasks(self):
        defs = {"a": {"run": "1", "checks": "2"}}
        base, _load = self.make(base_records(), {"task_defs": defs})
        self.assertEqual(base["task_defs"], defs)

    def test_an_experiment_with_a_change_of_the_setup_gives_no_baseline(self):
        with self.assertRaisesRegex(tasks.TaskError, "the live setup changed"):
            self.make(base_records(), {"setup_changed": ["hooks"]})

    def test_the_fast_tier_is_the_list_of_the_gate_tasks(self):
        _base, load = self.make(base_records())
        load.assert_called_once_with(gate_only=True)

    def test_a_start_context_of_one_token_is_a_measurement(self):
        records = [
            {**r, "metrics": {**r["metrics"], "first_ctx": 1}} for r in base_records()
        ]
        base, _load = self.make(records)
        self.assertEqual(base["gate"]["first_ctx"], 1)

    def test_the_model_comes_from_the_first_record(self):
        # The records are in the sequence of their paths. The first is the task `a`, repeat 0.
        records = [
            {**r, "model": "opus"} if (r["task"], r["rep"]) == ("a", 0) else r
            for r in base_records()
        ]
        base, _load = self.make(records)
        self.assertEqual(base["model"], "opus")

    def test_the_summary_has_each_tier_and_no_table_of_the_tasks(self):
        base, _load = self.make(base_records())
        self.assertEqual(set(base["summary"]), {"context", "lookup", "all"})
        self.assertEqual(base["summary"]["all"]["runs"], 6)

    def test_the_score_uses_only_the_quality_tiers(self):
        records = [
            {**r, "score": 0.0} if r["task"] == "ctx-probe" else r
            for r in base_records()
        ]
        base, _load = self.make(records)
        self.assertEqual(base["gate"]["score"], 1.0)
        self.assertEqual(base["gate"]["wall_s"], 10.0)


class EvaluateLimits(unittest.TestCase):
    def test_the_valid_part_is_a_ratio(self):
        self.assertEqual(gate.evaluate(baseline(), gate_runs())["valid"], 1.0)
        runs = {t: [run()] for t in ["ctx-probe", *IDS[:7]]}
        self.assertEqual(
            gate.evaluate(baseline(), runs),
            {
                "result": "error",
                "reasons": ["only 8 of 11 tasks have a valid result"],
                "valid": 8 / 11,
            },
        )

    def test_a_baseline_with_no_gate_task_is_an_error(self):
        base = baseline()
        base["gate"]["tasks"] = []
        self.assertEqual(
            gate.evaluate(base, gate_runs()),
            {
                "result": "error",
                "reasons": ["only 0 of 0 tasks have a valid result"],
                "valid": 0.0,
            },
        )

    def test_four_valid_results_of_five_are_sufficient(self):
        runs = {t: [run()] for t in ["ctx-probe", *IDS[:3]]}
        ev = gate.evaluate(small_base(4), runs)
        self.assertEqual(ev["result"], "pass", ev["reasons"])
        self.assertEqual(ev["valid"], 0.8)
        self.assertEqual(ev["tasks"], 4)
        del runs["t2"]
        self.assertEqual(gate.evaluate(small_base(4), runs)["result"], "error")

    def test_no_measurement_of_the_start_context_has_its_reason(self):
        runs = gate_runs()
        del runs["ctx-probe"]
        self.assertEqual(
            gate.evaluate(baseline(), runs)["reasons"],
            ["the start context has no valid measurement (task 'ctx-probe')"],
        )

    def test_an_old_baseline_file_has_its_reason(self):
        base = baseline()
        del base["gate"]["tok_runs"]
        self.assertEqual(
            gate.evaluate(base, gate_runs())["reasons"],
            [
                "the baseline file has an old form. Do 'setup-bench baseline --from-exp NAME'"
            ],
        )

    def test_c_a_start_context_at_the_limit_passes(self):
        base = baseline(ctx=100.0)
        at = gate.evaluate(base, gate_runs(**{"ctx-probe": [run(ctx=103)]}))
        self.assertEqual(at["ctx_ratio"], gate.CTX_LIMIT)
        self.assertEqual(at["result"], "pass")
        above = gate.evaluate(base, gate_runs(**{"ctx-probe": [run(ctx=104)]}))
        self.assertEqual(above["result"], "fail")

    def test_c_the_reason_has_the_numbers(self):
        ev = gate.evaluate(baseline(), gate_runs(**{"ctx-probe": [run(ctx=45600)]}))
        self.assertEqual(
            ev["reasons"],
            [
                "C: the start context is 45600 tokens, +20.0% against the baseline 38000 (limit +3%)"
            ],
        )

    def test_t_the_limit_is_three_standard_deviations_above_the_mean(self):
        # The sums of the 3 baseline repeats are 594,000, 660,000 and 726,000.
        ev = gate.evaluate(baseline(noise=0.1), gate_runs())
        self.assertAlmostEqual(ev["tok_limit"], 660000 + 3 * 66000, places=3)
        # 3 standard deviations are 20% of the mean. Thus 23% more tokens is a fail.
        runs = {t: [run(tok=60000 * 1.23)] for t in IDS}
        bad = gate.evaluate(baseline(noise=0.2 / 3), gate_runs(**runs))
        self.assertEqual(bad["result"], "fail")
        self.assertAlmostEqual(bad["tok_limit"], 792000, places=3)

    def test_t_the_token_ratio(self):
        self.assertAlmostEqual(
            gate.evaluate(baseline(), all_runs(66000))["tok_ratio"], 1.1
        )

    def test_t_a_baseline_with_no_tokens_has_the_ratio_one(self):
        ev = gate.evaluate(baseline(tok=0.0), all_runs(0))
        self.assertEqual(ev["tok_ratio"], 1.0)
        self.assertEqual(ev["result"], "pass", ev["reasons"])

    def test_t_tokens_at_the_limit_pass(self):
        base = baseline(noise=0.0)
        limit = gate.evaluate(base, gate_runs())["tok_limit"]
        self.assertAlmostEqual(limit, 660000 * gate.TOKEN_LIMIT, places=3)
        runs = all_runs(0.0)
        runs["t0"] = [run(tok=limit)]
        at = gate.evaluate(base, runs)
        self.assertEqual(at["tok"], limit)
        self.assertEqual(at["result"], "pass", at["reasons"])
        runs["t0"] = [run(tok=limit + 1)]
        self.assertEqual(gate.evaluate(base, runs)["result"], "fail")

    def test_t_the_reason_has_the_numbers(self):
        ev = gate.evaluate(baseline(noise=0.0), all_runs(72000))
        self.assertEqual(
            ev["reasons"],
            [
                "T: the fast tier used 792000 tokens, +20.0% against the baseline 660000 (limit 726000)"
            ],
        )

    def test_q1_the_reason_names_the_task(self):
        bad = [run(False, critical=True), run(False, critical=True), run()]
        ev = gate.evaluate(baseline(), gate_runs(t3=bad))
        self.assertEqual(ev["reasons"], ["Q1: bad practice in 2 of 3 runs: t3"])
        self.assertEqual(ev["critical"], ["t3"])

    def test_q2_a_baseline_pass_rate_at_the_limit_counts(self):
        fail = [run(False), run(False), run()]
        ev = gate.evaluate(
            baseline(pass_rate=gate.MIN_BASE_PASS), gate_runs(t0=fail, t1=fail)
        )
        self.assertEqual(ev["reasons"], ["Q2: 2 tasks fail in 2 of 3 runs: t0, t1"])
        self.assertEqual(ev["confirmed_fails"], ["t0", "t1"])

    def test_q2_one_bad_run_of_three_is_not_a_fail_of_the_task(self):
        once = [run(False), run(), run()]
        ev = gate.evaluate(baseline(), gate_runs(t0=once, t1=once))
        self.assertEqual(ev["result"], "pass", ev["reasons"])
        self.assertEqual(ev["confirmed_fails"], [])
        self.assertEqual(ev["first_fails"], ["t0", "t1"])

    def test_the_score_uses_only_the_quality_tiers(self):
        probe = {**run(), "score": 0.0}
        ev = gate.evaluate(
            baseline(), gate_runs(**{"ctx-probe": [probe]}, t0=[run(False)])
        )
        self.assertAlmostEqual(ev["score"], 0.95)
        self.assertEqual(ev["score_base"], 1.0)

    def test_a_first_fail_gets_more_runs_at_the_limit_of_the_pass_rate(self):
        at = baseline(pass_rate=gate.MIN_BASE_PASS)
        self.assertTrue(gate.needs_more_runs(at, [run(False)]))
        self.assertFalse(gate.needs_more_runs(baseline(pass_rate=0.65), [run(False)]))


class SummaryLine(unittest.TestCase):
    def test_a_pass(self):
        self.assertEqual(gate.summary_line(summary_event()), PASS_TEXT)

    def test_the_changes_are_before_the_reasons(self):
        ev = summary_event(result="fail", reasons=["C: a", "T: b"])
        self.assertEqual(
            gate.summary_line(ev, ["skills (2 lines)", "hooks (1 line)"]),
            PASS_TEXT.replace("Gate PASS", "Gate FAIL")
            + " Changed: skills (2 lines); hooks (1 line). Reasons: C: a | T: b",
        )

    def test_a_pass_names_a_task_that_fails_again_and_again(self):
        ev = summary_event(confirmed_fails=["t3"])
        self.assertEqual(
            gate.summary_line(ev),
            PASS_TEXT + " One task fails again and again (below the limit): t3.",
        )

    def test_an_error(self):
        ev = {"result": "error", "reasons": ["a", "b"]}
        self.assertEqual(gate.summary_line(ev, ["skills"]), "Gate ERROR: a; b")


class TrackerCall(unittest.TestCase):
    def test_the_command_and_its_result(self):
        done = mock.Mock(returncode=3, stdout=" out\n", stderr="err \n")
        with mock.patch.object(gate.subprocess, "run", return_value=done) as call:
            self.assertEqual(gate._notify("note", "T1", "text"), (3, "out\nerr"))
        call.assert_called_once_with(
            ["bench-notify", "note", "T1", "text"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )

    def test_no_program_or_no_answer_gives_the_code_1(self):
        with mock.patch.object(
            gate.subprocess, "run", side_effect=FileNotFoundError("no bench-notify")
        ):
            self.assertEqual(gate._notify("note"), (1, "no bench-notify"))
        late = subprocess.TimeoutExpired("bench-notify", 60)
        with mock.patch.object(gate.subprocess, "run", side_effect=late):
            code, text = gate._notify("note")
        self.assertEqual(code, 1)
        self.assertIn("timed out after 60 seconds", text)


class NoteOnTask(unittest.TestCase):
    def note(self, result):
        """Write a note with a stand-in for the tracker. Give the result and the error text."""
        err = io.StringIO()
        with (
            mock.patch.object(gate, "_notify", return_value=result) as call,
            contextlib.redirect_stderr(err),
        ):
            ok = gate.note_on_task("T1", "text")
        call.assert_called_once_with("note", "T1", "text")
        return ok, err.getvalue()

    def test_a_note_that_notify_accepts(self):
        self.assertEqual(self.note((0, "note added")), (True, ""))

    def test_a_note_that_notify_refuses(self):
        self.assertEqual(
            self.note((1, "no such task")),
            (False, "gate: no tracker note on T1 (no such task)\n"),
        )
        self.assertEqual(
            self.note((2, "x" * 300)),
            (False, "gate: no tracker note on T1 (" + "x" * 200 + ")\n"),
        )


class FailTask(unittest.TestCase):
    """A fail in live mode makes one tracker task, and only if the tracker gives its id."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.calls = []
        self.answers = {"add": (0, '{"uuid": "t-new"}')}

        def notify(*args):
            self.calls.append(args)
            return self.answers.get(args[0], self.answers.get(args[:2], (0, "")))

        for patch in (
            mock.patch.object(paths, "DATA", Path(tmp.name)),
            mock.patch.object(gate, "_notify", notify),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        gate.save_config({"mode": "live"})

    def fail(self):
        ev = {"result": "fail", "reasons": ["Q1: bad practice"]}
        gate.write_notes(ev, "Gate FAIL: text", Path("/x/gate-1.json"))
        return [c[0] for c in self.calls]

    def test_the_new_task_gets_the_note_and_is_in_the_configuration(self):
        self.assertEqual(self.fail(), ["auto", "add", "note"])
        self.assertEqual(
            self.calls[0][1:], ("report", "setup-bench-gate", "Gate FAIL: text")
        )
        self.assertEqual(self.calls[1][-1], "Setup gate failed: Q1: bad practice")
        self.assertEqual(
            self.calls[2], ("note", "t-new", "Gate FAIL: text Record: /x/gate-1.json")
        )
        self.assertEqual(gate.load_config(), {"mode": "live", "fail_task": "t-new"})

    def test_a_task_that_notify_refused_is_not_in_the_configuration(self):
        self.answers["add"] = (1, '{"uuid": "t-new"}')
        self.assertEqual(self.fail(), ["auto", "add"])
        self.assertEqual(gate.load_config(), {"mode": "live"})

    def test_an_answer_with_no_task_id_is_not_in_the_configuration(self):
        for answer in ("not json", "[1]", "{}"):
            self.calls.clear()
            self.answers["add"] = (0, answer)
            self.assertEqual(self.fail(), ["auto", "add"], answer)
            self.assertEqual(gate.load_config(), {"mode": "live"}, answer)

    def test_the_task_id_can_have_the_name_id(self):
        self.answers["add"] = (0, '{"id": "t-9"}')
        self.fail()
        self.assertEqual(gate.load_config()["fail_task"], "t-9")

    def test_a_fail_task_that_notify_refuses_gets_a_new_task(self):
        gate.save_config({"mode": "live", "fail_task": "t-old"})
        self.answers[("note", "t-old")] = (1, "the task is closed")
        self.assertEqual(self.fail(), ["auto", "note", "add", "note"])
        self.assertEqual(gate.load_config()["fail_task"], "t-new")


class GateHarness(unittest.TestCase):
    """The gate and the baseline command with a stand-in for the runner and for the tracker."""

    TASKS = (
        {"id": "ctx-probe", "tier": "context"},
        {"id": "a", "tier": "lookup"},
        {"id": "b", "tier": "lookup"},
    )

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name)
        self.bench = Bench(self.data)
        self.notes = []
        self.marked = []

        def notify(*args):
            self.notes.append(args)
            return 0, ""

        # The task `new-task` is not in the baseline.
        self.load = mock.Mock(
            return_value=([*self.TASKS, {"id": "new-task", "tier": "lookup"}], {"f": 1})
        )
        for patch in (
            mock.patch.object(paths, "DATA", self.data),
            mock.patch.object(tasks, "load", self.load),
            mock.patch.object(runner, "run_experiment", self.bench),
            mock.patch.object(watch, "fingerprint", return_value=LIVE),
            # The experiment gets the hash of the content, and the record gets the other one.
            mock.patch.object(watch, "setup_hash", lambda fp: "content-" + fp["hash"]),
            mock.patch.object(watch, "mark_gated", self.marked.append),
            mock.patch.object(gate, "_notify", notify),
            mock.patch.object(gate.time, "strftime", fixed_time),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def save_baseline(self):
        ids = [t["id"] for t in self.TASKS]
        base = {
            "exp": "base",
            "arm": "live",
            "model": "sonnet",
            "gate": {
                "tasks": ids,
                "tok_runs": {t: [1000, 1000, 1000] for t in ids},
                "first_ctx": 38000.0,
            },
            "tasks": {
                t["id"]: {
                    "tier": t["tier"],
                    "score": 1.0,
                    "pass_rate": 1.0,
                    "wall_s": 5.0,
                }
                for t in self.TASKS
            },
        }
        gate.baseline_file().write_text(json.dumps(base))

    def do(self, function, *args, **options):
        """Do a command. Give its exit code, its output and its error output."""
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = function(*args, **options)
        return code, out.getvalue(), err.getvalue()

    def record(self, name="latest"):
        return json.loads((self.data / "gate" / f"{name}.json").read_text())


class RunGate(GateHarness):
    def setUp(self):
        super().setUp()
        self.save_baseline()

    def test_no_baseline_gives_the_code_2_and_no_run(self):
        gate.baseline_file().unlink()
        self.assertEqual(
            self.do(gate.run_gate, note=False),
            (2, "", "No baseline. Do 'setup-bench baseline' first.\n"),
        )
        self.assertEqual(self.bench.calls, [])

    def test_a_pass(self):
        code, out, err = self.do(gate.run_gate, note=False)
        self.assertEqual((code, err), (0, ""))
        name = "gate-" + STAMP
        self.load.assert_called_once_with(gate_only=True)
        self.assertEqual(
            self.bench.calls,
            [
                {
                    "name": name,
                    "arms": ["live"],
                    "tasks": ["ctx-probe", "a", "b"],
                    "fixtures": {"f": 1},
                    "repeats": 1,
                    "model": "sonnet",
                    "jobs": 1,
                    "fingerprint": "content-h-live",
                    "linked": {},
                    "lock_wait": 0,
                }
            ],
        )
        record_file = self.data / "gate" / f"{name}.json"
        line = (
            "Gate PASS: start context 38000 tokens (+0.0%), tokens +0.0%, score 1.00 "
            "(baseline 1.00), 3 tasks, 0 minutes of session time."
        )
        self.assertEqual(out, f"{line}\nrecord: {record_file}\n")
        record = self.record(name)
        self.assertEqual(record, self.record("latest"))
        self.assertEqual(
            {k: record[k] for k in ("time", "exp", "baseline", "result", "changes")},
            {
                "time": "2026-11-27 23:00:00",
                "exp": name,
                "baseline": "base",
                "result": "pass",
                "changes": [],
            },
        )
        self.assertEqual(record["fingerprint"], "h-live")
        self.assertEqual(record["parts"], {"skills": "s1"})
        history = (self.data / "gate" / "history.jsonl").read_text()
        self.assertTrue(history.endswith("\n"))
        self.assertEqual(
            json.loads(history),
            {
                "time": "2026-11-27 23:00:00",
                "exp": name,
                "result": "pass",
                "ctx": 38000,
                "ctx_ratio": 1.0,
                "tok": 3000,
                "tok_ratio": 1.0,
                "score": 1.0,
                "reasons": [],
                "changes": [],
            },
        )
        # The watcher must not start a second gate for this setup.
        self.assertEqual(self.marked, [LIVE])
        self.assertEqual(self.notes, [])

    def test_a_task_that_changed_after_the_baseline_is_an_error(self):
        base = json.loads(gate.baseline_file().read_text())
        defs = {t["id"]: tasks.definition(t, {}) for t in self.TASKS}
        paths.save_json(gate.baseline_file(), {**base, "task_defs": defs})
        self.assertEqual(self.do(gate.run_gate, note=False)[0], 0)
        self.bench.calls.clear()
        defs["b"] = {**defs["b"], "checks": "other"}
        paths.save_json(gate.baseline_file(), {**base, "task_defs": defs})
        code, out, _err = self.do(gate.run_gate, note=False)
        self.assertEqual(code, 2)
        self.assertIn("changed after the baseline: b", out)
        self.assertEqual(self.bench.calls, [])

    def test_a_setup_that_changed_during_the_gate_gets_a_record(self):
        error = runner.SetupChanged("the setup changed: hooks")
        with mock.patch.object(gate.runner, "run_experiment", side_effect=error):
            code, out, _err = self.do(gate.run_gate, note=False)
        self.assertEqual(code, 2)
        self.assertIn("Gate ERROR: the setup changed: hooks", out)
        latest = json.loads((gate.gate_dir() / "latest.json").read_text())
        self.assertEqual(latest["result"], "error")
        self.assertEqual(self.marked, [])

    def test_the_options_go_to_the_runner_and_to_the_record(self):
        given = {"hash": "h-given", "parts": {"hooks": "h1"}, "lines": {}}
        code, out, _err = self.do(
            gate.run_gate,
            note=False,
            changes=["skills (2 lines)"],
            fingerprint=given,
            lock_wait=30,
            jobs=2,
        )
        self.assertEqual(code, 0)
        call = self.bench.calls[0]
        self.assertEqual(
            (call["jobs"], call["lock_wait"], call["fingerprint"]),
            (2, 30, "content-h-given"),
        )
        self.assertIn(" Changed: skills (2 lines).", out)
        record = self.record()
        self.assertEqual(record["fingerprint"], "h-given")
        self.assertEqual(record["parts"], {"hooks": "h1"})
        self.assertEqual(record["changes"], ["skills (2 lines)"])
        self.assertEqual(self.marked, [given])

    def test_a_first_fail_gets_two_more_runs_of_the_task(self):
        self.bench.results["a", 0] = {"passed": False, "score": 0.5}
        code, _out, _err = self.do(gate.run_gate, note=False, jobs=2, lock_wait=30)
        self.assertEqual(code, 0)
        self.assertEqual(len(self.bench.calls), 2)
        self.assertEqual(
            self.bench.calls[1],
            {
                "name": "gate-" + STAMP,
                "arms": ["live"],
                "tasks": ["a"],
                "fixtures": {"f": 1},
                "repeats": 2,
                "first_rep": 1,
                "model": "sonnet",
                "jobs": 2,
                "fingerprint": "content-h-live",
                "linked": {},
                "lock_wait": 30,
                "same_templates": True,
            },
        )
        record = self.record()
        self.assertEqual(record["result"], "pass")
        self.assertEqual(record["first_fails"], ["a"])
        self.assertEqual(record["confirmed_fails"], [])

    def test_a_task_that_fails_again_is_in_the_record(self):
        self.bench.results["a", 0] = {"passed": False, "score": 0.5}
        self.bench.results["a", 2] = {"passed": False, "score": 0.5}
        code, out, _err = self.do(gate.run_gate, note=False)
        self.assertEqual(code, 0)
        self.assertEqual(self.record()["confirmed_fails"], ["a"])
        self.assertIn("One task fails again and again (below the limit): a.", out)

    def test_a_fail_gives_the_code_1(self):
        self.bench.results["ctx-probe", 0] = {
            "metrics": {"norm_tok": 1000, "first_ctx": 45600, "wall_s": 5.0}
        }
        code, out, _err = self.do(gate.run_gate, note=False)
        self.assertEqual(code, 1)
        self.assertTrue(
            out.startswith("Gate FAIL: start context 45600 tokens (+20.0%)")
        )
        self.assertEqual(self.record()["result"], "fail")
        self.assertEqual(self.marked, [LIVE])

    def test_an_error_gives_the_code_2_and_the_watcher_can_start_the_gate_again(self):
        self.bench.results["ctx-probe", 0] = {"status": "infra_error"}
        self.bench.results["a", 0] = {"status": "infra_error"}
        code, out, _err = self.do(gate.run_gate, note=False)
        self.assertEqual(code, 2)
        self.assertTrue(
            out.startswith("Gate ERROR: only 1 of 3 tasks have a valid result\n"), out
        )
        self.assertEqual(self.record()["result"], "error")
        self.assertEqual(self.marked, [])

    def test_each_run_in_the_same_second_has_its_own_record(self):
        for _ in range(3):
            self.assertEqual(self.do(gate.run_gate, note=False)[0], 0)
        names = [c["name"] for c in self.bench.calls]
        self.assertEqual(names, ["gate-" + STAMP, f"gate-{STAMP}-2", f"gate-{STAMP}-3"])
        for name in names:
            self.assertEqual(self.record(name)["exp"], name)
        history = (self.data / "gate" / "history.jsonl").read_text().splitlines()
        self.assertEqual([json.loads(line)["exp"] for line in history], names)

    def test_the_notes_go_to_the_shadow_log_and_to_the_task_of_the_caller(self):
        code, out, _err = self.do(gate.run_gate, note=True, task="T1")
        self.assertEqual(code, 0)
        line, record_line = out.splitlines()
        record_file = record_line.removeprefix("record: ")
        self.assertEqual(
            self.notes,
            [
                (
                    "auto",
                    "report",
                    "setup-bench-gate",
                    f"Shadow event 1 of 5 (log only): {line[:220]}",
                ),
                ("note", "T1", f"setup-bench: {line} Record: {record_file}"),
            ],
        )
        self.assertEqual(gate.shadow_events()[0]["record"], record_file)

    def test_with_no_note_option_the_shadow_log_stays_empty(self):
        self.do(gate.run_gate, note=False)
        self.assertEqual(gate.shadow_events(), [])


class Commands(GateHarness):
    def baseline_cmd(self, **options):
        args = argparse.Namespace(
            **{
                "exp": "",
                "from_exp": "",
                "tiers": "",
                "repeats": 3,
                "model": "sonnet",
                "jobs": 1,
                "lock_wait": 0,
                **options,
            }
        )
        return self.do(gate.cmd_baseline, args)

    def test_the_gate_command_gives_its_options_to_the_gate(self):
        args = argparse.Namespace(
            note=True, change=["skills"], lock_wait=5, jobs=2, task="T1"
        )
        with mock.patch.object(gate, "run_gate", return_value=7) as run_gate:
            self.assertEqual(gate.cmd_gate(args), 7)
            run_gate.assert_called_once_with(
                note=True, changes=["skills"], lock_wait=5, jobs=2, task="T1"
            )
            run_gate.reset_mock()
            args.change = []
            gate.cmd_gate(args)
            self.assertIsNone(run_gate.call_args.kwargs["changes"])

    def test_a_new_baseline_does_the_runs_and_saves_the_file(self):
        code, out, _err = self.baseline_cmd(
            exp="mine", tiers="lookup,,context", model="opus", jobs=2, lock_wait=9
        )
        self.assertEqual(code, 0)
        self.assertEqual(self.load.call_args_list[0], mock.call(["lookup", "context"]))
        self.assertEqual(
            self.bench.calls,
            [
                {
                    "name": "mine",
                    "arms": ["live"],
                    "tasks": ["ctx-probe", "a", "b", "new-task"],
                    "fixtures": {"f": 1},
                    "repeats": 3,
                    "model": "opus",
                    "jobs": 2,
                    "fingerprint": "content-h-live",
                    "linked": {},
                    "lock_wait": 9,
                }
            ],
        )
        text = gate.baseline_file().read_text()
        self.assertTrue(text.endswith("}\n"))
        self.assertEqual(json.loads(text)["exp"], "mine")
        self.assertTrue(
            out.startswith(
                f"baseline saved: {gate.baseline_file()}\n"
                "start context 38000 tokens (sd 0), fast tier 4000 tokens for each run "
                "of the tier (sd 0), 4 gate tasks\n| arm | tier |"
            ),
            out,
        )
        self.assertIn("| live | all | 4 | 12 |", out)

    def test_the_default_name_has_the_time_and_the_default_is_each_tier(self):
        self.baseline_cmd()
        self.assertEqual(self.bench.calls[0]["name"], "baseline-20261127-2300")
        self.assertEqual(self.load.call_args_list[0], mock.call(None))
        self.assertEqual(
            json.loads(gate.baseline_file().read_text())["exp"],
            "baseline-20261127-2300",
        )

    def test_a_baseline_from_an_experiment_does_no_run(self):
        write_results(
            self.data,
            "old",
            [
                result_record(t["id"], rep, 1000, tier=t["tier"])
                for t in [*self.TASKS, {"id": "new-task", "tier": "lookup"}]
                for rep in range(2)
            ],
        )
        code, _out, _err = self.baseline_cmd(from_exp="old", exp="other")
        self.assertEqual(code, 0)
        self.assertEqual(self.bench.calls, [])
        base = json.loads(gate.baseline_file().read_text())
        self.assertEqual((base["exp"], base["repeats"]), ("old", 2))

    def test_a_full_disk_keeps_the_old_baseline(self):
        text = json.dumps({"created": 123, "exp": "first"})
        gate.baseline_file().write_text(text)
        with full_disk("baseline.json"), self.assertRaises(OSError):
            self.baseline_cmd(exp="second")
        self.assertEqual(gate.baseline_file().read_text(), text)

    def test_the_old_baseline_file_stays_with_its_time_in_the_name(self):
        gate.baseline_file().write_text(json.dumps({"created": 123, "exp": "first"}))
        self.baseline_cmd(exp="second")
        old = json.loads((self.data / "baseline-123.json").read_text())
        self.assertEqual(old["exp"], "first")
        # A file with no time gets the number 0.
        gate.baseline_file().write_text(json.dumps({"exp": "no time"}))
        self.baseline_cmd(exp="third")
        old = json.loads((self.data / "baseline-0.json").read_text())
        self.assertEqual(old["exp"], "no time")
        self.assertEqual(json.loads(gate.baseline_file().read_text())["exp"], "third")


if __name__ == "__main__":
    unittest.main()
