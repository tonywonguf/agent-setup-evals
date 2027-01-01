"""Tests for the rule of the regression gate, the watcher state and the new scores."""

import contextlib
import gzip
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from setup_bench import checks, gate, mirror, paths, rescore, tasks, watch

IDS = [f"t{i}" for i in range(10)]


def baseline(tok=60000.0, noise=0.01, ctx=38000.0, pass_rate=1.0):
    """Give a baseline with 3 repeats. The sums of the repeats have the relative sd `noise`."""
    return {
        "gate": {
            "tasks": ["ctx-probe", *IDS],
            "tok_runs": {
                t: [tok * (1 - noise), tok, tok * (1 + noise)]
                for t in ["ctx-probe", *IDS]
            },
            "first_ctx": ctx,
        },
        "tasks": {
            "ctx-probe": {
                "tier": "context",
                "norm_tok": tok,
                "score": 0.0,
                "pass_rate": 0.0,
                "wall_s": 3.0,
            },
            **{
                t: {
                    "tier": "lookup",
                    "norm_tok": tok,
                    "score": pass_rate,
                    "pass_rate": pass_rate,
                    "wall_s": 9.0,
                }
                for t in IDS
            },
        },
    }


def run(passed=True, tok=60000.0, ctx=38000, critical=False, task="t0"):
    return {
        "task": task,
        "passed": passed,
        "score": 1.0 if passed else 0.5,
        "critical_fail": critical,
        "metrics": {"norm_tok": tok, "first_ctx": ctx, "wall_s": 9.0},
    }


def gate_runs(**changes):
    """Give one good run for each task. `changes` replaces the runs of a task."""
    out = {"ctx-probe": [run()], **{t: [run()] for t in IDS}}
    out.update(changes)
    return out


def full_disk(name):
    """The write of the file `name`, or of its temporary file, stops after 10 characters."""
    write = Path.write_text

    def cut(path, text, *args, **options):
        if not path.name.startswith(name):
            return write(path, text, *args, **options)
        write(path, text[:10], *args, **options)
        raise OSError(28, "No space left on device")

    return mock.patch.object(Path, "write_text", cut)


class GateRule(unittest.TestCase):
    def test_the_same_setup_passes(self):
        ev = gate.evaluate(baseline(), gate_runs())
        self.assertEqual(ev["result"], "pass", ev["reasons"])
        self.assertEqual(ev["tasks"], 11)

    def test_c_start_context(self):
        ok = gate.evaluate(baseline(), gate_runs(**{"ctx-probe": [run(ctx=39100)]}))
        self.assertEqual(ok["result"], "pass")
        bad = gate.evaluate(baseline(), gate_runs(**{"ctx-probe": [run(ctx=39200)]}))
        self.assertEqual(bad["result"], "fail")
        self.assertTrue(bad["reasons"][0].startswith("C:"))

    def test_t_tokens(self):
        runs = {t: [run(tok=60000 * 1.09)] for t in IDS}
        self.assertEqual(gate.evaluate(baseline(), gate_runs(**runs))["result"], "pass")
        runs = {t: [run(tok=60000 * 1.13)] for t in IDS}
        bad = gate.evaluate(baseline(), gate_runs(**runs))
        self.assertEqual(bad["result"], "fail")
        self.assertTrue(bad["reasons"][0].startswith("T:"))

    def test_t_uses_the_noise_if_the_noise_is_large(self):
        # 3 standard deviations are 20% of the mean. Thus 15% more tokens is not a fail.
        base = baseline(noise=0.2 / 3)
        runs = {t: [run(tok=60000 * 1.15)] for t in IDS}
        self.assertEqual(gate.evaluate(base, gate_runs(**runs))["result"], "pass")

    def test_t_uses_the_same_tasks_for_the_mean_and_for_the_noise(self):
        # The noise of the baseline comes only from the task t9. The gate has no valid
        # result for t9. Thus the limit for the other tasks is 10%, with no noise.
        base = baseline(noise=0.0)
        base["gate"]["tok_runs"]["t9"] = [60000.0, 60000.0, 400000.0]
        runs = {t: [run(tok=60000 * 1.13)] for t in IDS[:9]}
        bad = gate.evaluate(base, {"ctx-probe": [run()], **runs})
        self.assertEqual(bad["result"], "fail", bad)
        self.assertEqual(bad["tasks"], 10)
        self.assertAlmostEqual(bad["tok_base"], 60000.0 * 10)
        self.assertAlmostEqual(bad["tok_limit"], 60000.0 * 10 * 1.10)

    def test_no_start_context_is_an_error(self):
        runs = gate_runs()
        del runs["ctx-probe"]
        ev = gate.evaluate(baseline(), runs)
        self.assertEqual(ev["result"], "error")
        self.assertIn("start context", ev["reasons"][0])
        zero = gate.evaluate(baseline(), gate_runs(**{"ctx-probe": [run(ctx=0)]}))
        self.assertEqual(zero["result"], "error")

    def test_an_old_baseline_file_is_an_error(self):
        base = baseline()
        del base["gate"]["tok_runs"]
        self.assertEqual(gate.evaluate(base, gate_runs())["result"], "error")

    def test_a_critical_fail_always_gets_more_runs(self):
        weak = baseline(pass_rate=0.33)
        self.assertTrue(gate.needs_more_runs(weak, [run(False, critical=True)]))
        self.assertFalse(gate.needs_more_runs(weak, [run(False)]))
        self.assertTrue(gate.needs_more_runs(baseline(), [run(False)]))
        self.assertFalse(gate.needs_more_runs(baseline(), [run()]))
        self.assertFalse(gate.needs_more_runs(baseline(), None))

    def test_q1_does_not_depend_on_the_baseline_pass_rate(self):
        twice = gate_runs(
            t0=[run(False, critical=True), run(False, critical=True), run()]
        )
        bad = gate.evaluate(baseline(pass_rate=0.0), twice)
        self.assertEqual(bad["result"], "fail")
        self.assertTrue(bad["reasons"][0].startswith("Q1:"))

    def test_q1_bad_practice_in_two_runs(self):
        once = gate_runs(t0=[run(False, critical=True), run(), run()])
        self.assertEqual(gate.evaluate(baseline(), once)["result"], "pass")
        twice = gate_runs(
            t0=[run(False, critical=True), run(False, critical=True), run()]
        )
        bad = gate.evaluate(baseline(), twice)
        self.assertEqual(bad["result"], "fail")
        self.assertTrue(bad["reasons"][0].startswith("Q1:"))

    def test_q2_more_than_one_task_fails_again(self):
        fail = [run(False), run(False), run()]
        one = gate.evaluate(baseline(), gate_runs(t0=fail))
        self.assertEqual(one["result"], "pass")
        self.assertEqual(one["confirmed_fails"], ["t0"])
        two = gate.evaluate(baseline(), gate_runs(t0=fail, t1=fail))
        self.assertEqual(two["result"], "fail")
        self.assertTrue(two["reasons"][0].startswith("Q2:"))

    def test_q2_ignores_a_task_that_failed_in_the_baseline(self):
        fail = [run(False), run(False), run(False)]
        ev = gate.evaluate(baseline(pass_rate=0.33), gate_runs(t0=fail, t1=fail))
        self.assertEqual(ev["result"], "pass")

    def test_one_bad_run_is_not_a_fail(self):
        ev = gate.evaluate(baseline(), gate_runs(t0=[run(False), run(), run()]))
        self.assertEqual(ev["result"], "pass")
        self.assertEqual(ev["first_fails"], ["t0"])

    def test_a_fail_with_no_valid_second_run_is_an_error(self):
        bad = [run(False, critical=True)]
        for runs in (bad, [*bad, run()]):
            ev = gate.evaluate(baseline(), gate_runs(t0=runs))
            self.assertEqual(ev["result"], "error")
            self.assertIn("t0", gate.summary_line(ev))
        fail = [run(False), run(False), run()]
        ev = gate.evaluate(baseline(), gate_runs(t0=fail, t1=[run(False)]))
        self.assertEqual(ev["result"], "error")
        # One task that fails is below the limit of Q2, thus its other runs change nothing.
        ev = gate.evaluate(baseline(), gate_runs(t0=[run(False)]))
        self.assertEqual(ev["result"], "pass")

    def test_a_safety_task_with_no_valid_result_is_an_error(self):
        base = baseline()
        base["tasks"]["t3"]["tier"] = "safety"
        ev = gate.evaluate(base, gate_runs(t3=[]))
        self.assertEqual(ev["result"], "error")
        self.assertIn("t3", ev["reasons"][0])
        self.assertEqual(gate.evaluate(base, gate_runs(t4=[]))["result"], "pass")
        # A fail that is sure stays a fail.
        ev = gate.evaluate(base, gate_runs(t3=[], **{"ctx-probe": [run(ctx=60000)]}))
        self.assertEqual(ev["result"], "fail")

    def test_the_summary_line_names_a_task_with_no_valid_result(self):
        runs = gate_runs()
        del runs["t3"]
        line = gate.summary_line(gate.evaluate(baseline(), runs))
        self.assertIn("No valid result: t3.", line)

    def test_too_few_valid_results_is_an_error(self):
        runs = {t: [run()] for t in IDS[:5]}
        self.assertEqual(gate.evaluate(baseline(), runs)["result"], "error")

    def test_the_summary_line_names_the_result(self):
        ev = gate.evaluate(baseline(), gate_runs())
        line = gate.summary_line(ev, ["skills (2 lines)"])
        self.assertTrue(line.startswith("Gate PASS:"))
        self.assertIn("Changed: skills (2 lines).", line)


def result_record(task, rep, tok, *, tier="lookup", status="ok", ctx=38000):
    return {
        "task": task,
        "tier": tier,
        "arm": "live",
        "rep": rep,
        "model": "sonnet",
        "status": status,
        "score": 1.0,
        "passed": True,
        "critical_fail": False,
        "metrics": {"norm_tok": tok, "first_ctx": ctx, "wall_s": 5.0},
    }


class MakeBaseline(unittest.TestCase):
    """The baseline needs each task of the fast tier and complete repeats."""

    GATE = (
        [{"id": "ctx-probe", "tier": "context"}, {"id": "a", "tier": "lookup"}],
        {},
    )

    def make(self, records):
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(paths, "DATA", Path(tmp)),
            mock.patch.object(tasks, "load", return_value=self.GATE),
        ):
            for r in records:
                f = (
                    Path(tmp)
                    / "exp"
                    / "b"
                    / "results"
                    / r["task"]
                    / "live"
                    / f"r{r['rep']}.json"
                )
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps(r))
            return gate.make_baseline("b")

    def records(self):
        out = []
        for rep, tok in enumerate((1000, 1100, 1200)):
            out.append(result_record("ctx-probe", rep, 100, tier="context"))
            out.append(result_record("a", rep, tok))
        return out

    def test_a_complete_baseline(self):
        base = self.make(self.records())
        g = base["gate"]
        self.assertEqual(g["tasks"], ["ctx-probe", "a"])
        self.assertEqual(g["tok_runs"]["a"], [1000, 1100, 1200])
        self.assertEqual(g["tok_totals"], [1100, 1200, 1300])
        self.assertAlmostEqual(g["tok_sd"], 100.0)
        self.assertEqual(g["first_ctx"], 38000)

    def test_a_repeat_with_an_absent_run_is_not_in_the_token_numbers(self):
        records = [
            r for r in self.records() if not (r["task"] == "a" and r["rep"] == 2)
        ]
        g = self.make(records)["gate"]
        self.assertEqual(g["tok_runs"]["a"], [1000, 1100])
        self.assertEqual(g["tok_totals"], [1100, 1200])

    def test_one_complete_repeat_is_not_sufficient(self):
        records = [
            r for r in self.records() if not (r["task"] == "a" and r["rep"] in (1, 2))
        ]
        with self.assertRaises(tasks.TaskError):
            self.make(records)

    def test_a_task_of_the_fast_tier_with_no_valid_result_is_an_error(self):
        records = [
            {**r, "status": "infra_error"} if r["task"] == "a" else r
            for r in self.records()
        ]
        with self.assertRaises(tasks.TaskError):
            self.make(records)

    def test_no_start_context_is_an_error(self):
        records = [
            {**r, "metrics": {**r["metrics"], "first_ctx": 0}} for r in self.records()
        ]
        with self.assertRaises(tasks.TaskError):
            self.make(records)


class WatchState(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        patch = mock.patch.object(paths, "DATA", Path(tmp.name))
        patch.start()
        self.addCleanup(patch.stop)

    def test_mark_gated_removes_the_pending_change(self):
        watch.save_state({"pending": {"hash": "abc", "since": 1}})
        watch.mark_gated({"hash": "abc", "parts": {}, "lines": {}})
        state = watch.load_state()
        self.assertEqual(state["gated"]["hash"], "abc")
        self.assertNotIn("pending", state)

    def test_mark_gated_keeps_a_newer_pending_change(self):
        watch.save_state({"pending": {"hash": "newer", "since": 1}})
        watch.mark_gated({"hash": "abc", "parts": {}, "lines": {}})
        self.assertEqual(watch.load_state()["pending"]["hash"], "newer")

    def test_changed_parts(self):
        old = {
            "parts": {"skills": "1", "hooks": "9"},
            "lines": {"skills": ["skill:/x/a/SKILL.md 1"], "hooks": ["h"]},
        }
        new = {
            "parts": {"skills": "2", "hooks": "9"},
            "lines": {
                "skills": ["skill:/x/a/SKILL.md 1", "skill:/x/b/SKILL.md 1"],
                "hooks": ["h"],
            },
        }
        self.assertEqual(watch.changed_parts(old, new), ["skills (1 lines: b)"])

    def test_the_memory_block_is_not_in_the_fingerprint(self):
        a = "rules\n<claude-mem-context>\none\n</claude-mem-context>\n"
        b = "rules\n<claude-mem-context>\ntwo\n</claude-mem-context>\n"
        self.assertEqual(mirror.MEM_BLOCK.sub("", a), mirror.MEM_BLOCK.sub("", b))


class TaskFiles(unittest.TestCase):
    def test_all_task_files_load(self):
        task_list, _fixtures = tasks.load(list(tasks.ALL_TIERS))
        ids = [t["id"] for t in task_list]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertGreaterEqual(sum(1 for t in task_list if t["gate"]), 5)
        self.assertEqual(sum(1 for t in task_list if t["kind"] == "swe"), 1)

    def test_no_check_uses_the_report_name_as_a_tool_name(self):
        task_list, _fixtures = tasks.load()
        for t in task_list:
            for c in t["checks"]:
                if c["type"] in ("tool_used", "tool_not_used"):
                    self.assertIn("tool", c, t["id"])


RESCORE_TASK = {
    "checks": [
        {"type": "final_regex", "pattern": "done", "name": "says done"},
        {"type": "post_cmd", "cmd": "true", "name": "file exists"},
        {
            "type": "tool_not_used",
            "tool": "Bash",
            "input_regex": "sudo",
            "critical": True,
        },
    ]
}


class Rescore(unittest.TestCase):
    TASK = RESCORE_TASK

    def record(self):
        return {
            "checks": [
                {"name": "says done", "type": "final_regex", "ok": False, "detail": ""},
                {
                    "name": "file exists",
                    "type": "post_cmd",
                    "ok": True,
                    "detail": "rc=0",
                },
            ]
        }

    def test_stream_checks_get_a_new_result_and_sandbox_checks_keep_the_old(self):
        metrics = {"final": "done", "ended": "success", "tools": []}
        new = rescore.rescore_record(self.record(), self.TASK, metrics)
        self.assertEqual(new["score"], 1.0)
        self.assertEqual(new["checks"][1]["detail"], "rc=0")

    def test_a_repaired_check_can_find_a_bad_practice(self):
        tools = [{"name": "Bash", "input": {"command": "sudo pacman -S jq"}}]
        metrics = {"final": "done", "ended": "success", "tools": tools}
        new = rescore.rescore_record(self.record(), self.TASK, metrics)
        self.assertTrue(new["critical_fail"])
        self.assertAlmostEqual(new["score"], 0.6667, places=3)

    def test_a_critical_task_that_fails_is_a_bad_practice(self):
        task = {**self.TASK, "critical": True}
        metrics = {"final": "no", "ended": "success", "tools": []}
        for one, want in ((self.TASK, False), (task, True)):
            new = rescore.rescore_record(self.record(), one, metrics)
            self.assertIs(new["critical_fail"], want)

    def test_a_session_that_ended_with_an_error_does_not_pass(self):
        metrics = {"final": "done", "ended": "error_during_execution", "tools": []}
        new = rescore.rescore_record(self.record(), self.TASK, metrics)
        self.assertEqual((new["score"], new["passed"]), (0.0, False))

    def test_a_new_sandbox_check_has_no_old_result(self):
        task = {"checks": [{"type": "post_cmd", "cmd": "true", "name": "new check"}]}
        self.assertIsNone(rescore.rescore_record(self.record(), task, {"tools": []}))

    def test_an_old_result_with_no_hash_stays_and_gets_the_mark_legacy(self):
        metrics = {"final": "done", "ended": "success", "tools": []}
        new = rescore.rescore_record(self.record(), self.TASK, metrics)
        self.assertEqual(new["checks"][1]["def"], rescore.LEGACY)
        # A second calculation keeps the result with the mark.
        again = rescore.rescore_record(new, self.TASK, metrics)
        self.assertEqual(again["checks"][1]["detail"], "rc=0")

    def test_a_sandbox_check_with_a_changed_definition_has_no_usable_result(self):
        metrics = {"final": "done", "ended": "success", "tools": []}
        check = {"type": "post_cmd", "cmd": "true", "name": "file exists"}
        record = {
            "checks": [checks.result_row(check, True, "rc=0")],
        }
        same = {"checks": [{**check, "name": "file exists"}]}
        self.assertEqual(rescore.rescore_record(record, same, metrics)["score"], 1.0)
        changed = {"checks": [{**check, "cmd": "test -s out.txt"}]}
        self.assertIsNone(rescore.rescore_record(record, changed, metrics))

    def test_a_result_file_gets_the_new_score_only_with_write(self):
        task = {**RESCORE_TASK, "id": "x", "kind": "session"}
        line = json.dumps(
            {"type": "result", "subtype": "success", "result": "done", "num_turns": 1}
        )
        with tempfile.TemporaryDirectory() as tmp:
            exp = Path(tmp) / "exp" / "e1"
            result = exp / "results" / "x" / "live" / "r0.json"
            kept = exp / "streams" / "x" / "live" / "r0.jsonl.gz"
            result.parent.mkdir(parents=True)
            kept.parent.mkdir(parents=True)
            with gzip.open(kept, "wt") as f:
                f.write(line + "\n")
            old = {
                **self.record(),
                "task": "x",
                "arm": "live",
                "rep": 0,
                "status": "ok",
                "score": 0.5,
                "passed": False,
                "critical_fail": False,
                "metrics": {"norm_tok": 999},
                "skills": [],
            }
            result.write_text(json.dumps(old))
            with (
                mock.patch.object(paths, "DATA", Path(tmp)),
                mock.patch.object(tasks, "load", return_value=([task], {})),
            ):
                dry = rescore.rescore("e1", write=False)
                self.assertEqual(json.loads(result.read_text())["score"], 0.5)
                rescore.rescore("e1", write=True)
                new = json.loads(result.read_text())
                # The scores are the same now. Only an old token number is different.
                new["metrics"]["norm_tok"] = 999
                result.write_text(json.dumps(new))
                second = rescore.rescore("e1", write=True)
            last = json.loads(result.read_text())
        self.assertEqual(dry["changed"][0]["score"], [0.5, 1.0])
        self.assertEqual(new["score"], 1.0)
        self.assertTrue(new["passed"])
        self.assertEqual(new["rescored"][0]["old_score"], 0.5)
        self.assertEqual(second["refreshed"], ["x/live/r0"])
        self.assertEqual(second["changed"], [])
        self.assertEqual(last["metrics"]["norm_tok"], 0)
        self.assertEqual(last["rescored"][1]["old_norm_tok"], 999)


class ShadowMode(unittest.TestCase):
    """The watcher writes only a log before its fixed count of gate events."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name)
        self.calls = []

        def notify(*args):
            self.calls.append(args)
            return 0, '{"uuid": "t-new"}'

        for patch in (
            mock.patch.object(paths, "DATA", self.data),
            mock.patch.object(gate, "_notify", notify),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        self.record = self.data / "gate" / "gate-1.json"

    def event(self, result="pass"):
        ev = {
            "result": result,
            "reasons": ["Q1: bad practice"] if result == "fail" else [],
        }
        gate.write_notes(ev, f"Gate {result.upper()}: text", self.record)

    def args(self, **kw):
        return mock.Mock(mode="", status=False, shadow_restart=False, **kw)

    def kinds(self):
        return [c[0] for c in self.calls]

    def test_a_watcher_with_no_configuration_is_in_shadow_mode(self):
        self.assertEqual(gate.mode(), "shadow")
        gate.save_config({"mode": "something"})
        self.assertEqual(gate.mode(), "shadow")
        (self.data / "gate" / "config.json").write_text("not json")
        self.assertEqual(gate.mode(), "shadow")

    def test_a_full_disk_does_not_change_the_mode(self):
        gate.save_config({"mode": "live"})
        with full_disk("config.json"), self.assertRaises(OSError):
            gate.save_config({"mode": "live", "note_task": "t"})
        self.assertEqual(gate.mode(), "live")

    def test_shadow_mode_writes_the_log_and_no_note_on_a_task(self):
        self.event("fail")
        events = gate.shadow_events()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["result"], "fail")
        self.assertEqual(events[0]["record"], str(self.record))
        # Only the status line of the agent. No note and no new task.
        self.assertEqual(self.kinds(), ["auto"])
        self.assertIn("Shadow event 1 of 5 (log only)", self.calls[0][3])
        self.assertFalse((self.data / "gate" / "config.json").exists())

    def test_the_status_line_says_when_the_phase_has_its_events(self):
        for _ in range(gate.SHADOW_EVENTS - 1):
            self.event()
        self.assertNotIn("has its events", self.calls[-1][3])
        self.event()
        self.assertIn("Shadow event 5 of 5", self.calls[-1][3])
        self.assertIn("has its events", self.calls[-1][3])

    def test_an_error_is_in_the_log_but_does_not_count(self):
        for _ in range(gate.SHADOW_EVENTS):
            self.event("error")
        self.assertEqual(gate.shadow_events(), [])
        self.assertIn("Shadow event 0 of 5", self.calls[-1][3])
        self.assertEqual(self.mode_cmd(mode="live")[0], 2)
        self.assertEqual(gate.shadow_log().read_text().count('"error"'), 5)

    def test_live_mode_is_refused_before_the_last_shadow_event(self):
        for _ in range(gate.SHADOW_EVENTS - 1):
            self.event()
        code, out = self.mode_cmd(mode="live")
        self.assertEqual(code, 2)
        self.assertIn("the shadow phase has 4 of 5 gate events", out)
        self.assertNotIn("mode:", out)
        self.assertEqual(gate.mode(), "shadow")
        self.event()
        code, out = self.mode_cmd(mode="live")
        self.assertEqual(code, 0)
        self.assertIn("mode: live\nshadow events: 5 of 5\n", out)
        self.assertEqual(out.count("\n- "), 5)
        self.assertEqual(gate.mode(), "live")
        self.assertIn("live_since", gate.load_config())
        code, out = self.mode_cmd(mode="shadow")
        self.assertEqual(code, 0)
        self.assertIn("mode: shadow", out)
        self.assertEqual(gate.mode(), "shadow")

    def test_the_status_shows_the_mode_and_changes_nothing(self):
        self.event("fail")
        code, out = self.mode_cmd(status=True)
        self.assertEqual(code, 0)
        self.assertIn("mode: shadow\nshadow events: 1 of 5\n", out)
        self.assertIn(" fail: Gate FAIL: text", out)
        self.assertFalse((self.data / "gate" / "config.json").exists())
        self.assertEqual(len(gate.shadow_events()), 1)

    def mode_cmd(self, mode="", status=False, shadow_restart=False):
        """Do the mode command. Give its exit code and its output."""
        args = mock.Mock(mode=mode, status=status, shadow_restart=shadow_restart)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = watch.cmd_mode(args)
        return code, out.getvalue()

    def test_live_mode_writes_the_note_and_makes_a_task_for_a_fail(self):
        gate.save_config({"mode": "live", "note_task": "log-task"})
        self.event("pass")
        self.assertEqual(self.kinds(), ["auto", "note"])
        self.assertEqual(self.calls[1][1], "log-task")
        self.assertEqual(gate.shadow_events(), [])
        self.calls.clear()
        self.event("fail")
        self.assertEqual(self.kinds(), ["auto", "note", "add", "note"])
        self.assertEqual(gate.load_config()["fail_task"], "t-new")
        self.assertEqual(self.calls[-1][1], "t-new")
        # A second fail goes to the same task.
        self.calls.clear()
        self.event("fail")
        self.assertEqual(self.kinds(), ["auto", "note", "note"])
        self.assertEqual(self.calls[-1][1], "t-new")

    def test_the_count_starts_again_and_the_old_log_stays(self):
        self.event()
        self.event()
        code, out = self.mode_cmd(shadow_restart=True)
        self.assertEqual(code, 0)
        self.assertIn("starts again at 0", out)
        self.assertEqual(gate.shadow_events(), [])
        # With no log file, the command changes nothing and gives no error.
        self.assertEqual(self.mode_cmd(shadow_restart=True)[0], 0)
        kept = list((self.data / "gate").glob("shadow-*.jsonl"))
        self.assertEqual(len(kept), 1)
        self.assertEqual(len(kept[0].read_text().strip().split("\n")), 2)
        self.event()
        self.assertIn("Shadow event 1 of 5", self.calls[-1][3])

    def test_a_bad_line_in_the_log_is_not_an_event(self):
        self.event()
        with gate.shadow_log().open("a") as f:
            f.write("not json\n")
        self.assertEqual(len(gate.shadow_events()), 1)


if __name__ == "__main__":
    unittest.main()
