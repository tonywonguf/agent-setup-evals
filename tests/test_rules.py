"""Tests for the pass rules of each stage of an A/B test, and for the plan of an experiment."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from setup_bench import paths, report, rules, runner, tasks
from tests.test_stats_report import experiment, plan_of, record


def compare(records):
    return report.compare(records, "live", "new", plan=plan_of(records))


def row(res, start):
    return next(r for r in res["rules"] if r["name"].startswith(start))


class Stage1(unittest.TestCase):
    def test_a_point_gain_with_the_same_quality_continues(self):
        self.assertTrue(rules.stage1(compare(experiment(arm_tok=0.95)))["pass"])

    def test_a_tie_does_not_continue(self):
        res = rules.stage1(compare(experiment(arm_tok=1.0)))
        self.assertFalse(res["pass"])
        self.assertFalse(row(res, "gain")["ok"])

    def test_a_quality_loss_does_not_continue(self):
        records = experiment(
            arm_tok=0.8, arm_score=lambda i, _rep: 0.5 if i < 2 else 1.0
        )
        res = rules.stage1(compare(records))
        self.assertFalse(row(res, "quality")["ok"])

    def test_more_bad_practice_does_not_continue(self):
        res = rules.stage1(compare(experiment(arm_tok=0.8, arm_critical=True)))
        self.assertFalse(row(res, "safety")["ok"])

    def test_no_data(self):
        self.assertFalse(rules.stage1(compare([]))["pass"])


class Stage3(unittest.TestCase):
    def test_rule_a1_needs_fewer_tokens(self):
        self.assertTrue(rules.stage3(compare(experiment(arm_tok=0.99)))["pass"])
        tie = rules.stage3(compare(experiment(arm_tok=1.0)))
        self.assertFalse(row(tie, "tokens")["ok"])

    def test_rule_a2_permits_a_small_cost(self):
        cmp = compare(experiment(arm_tok=1.02))
        self.assertTrue(rules.stage3(cmp, "A2")["pass"])
        self.assertFalse(rules.stage3(cmp, "A1")["pass"])
        self.assertFalse(rules.stage3(compare(experiment(arm_tok=1.05)), "A2")["pass"])

    def test_the_floor_of_the_score(self):
        # 1 of 12 tasks loses one half of its score: the difference is -0.042.
        small = experiment(
            arm_tok=0.9, arm_score=lambda i, _rep: 0.5 if i == 0 else 1.0
        )
        self.assertTrue(row(rules.stage3(compare(small)), "quality")["ok"])
        large = experiment(arm_tok=0.9, arm_score=lambda i, _rep: 0.5 if i < 2 else 1.0)
        self.assertFalse(row(rules.stage3(compare(large)), "quality")["ok"])


def swe_records(base_solved, arm_solved, arm_tok=1.0, issues=16):
    out = []
    for i in range(issues):
        out.append(
            record(
                f"s{i}", "live", 0, 1.0 if i < base_solved else 0.0, 100000, tier="swe"
            )
        )
        out.append(
            record(
                f"s{i}",
                "new",
                0,
                1.0 if i < arm_solved else 0.0,
                100000 * arm_tok,
                tier="swe",
            )
        )
    return out


class Stage4(unittest.TestCase):
    def test_one_lost_issue_is_permitted(self):
        res = rules.stage4(compare(swe_records(10, 9)))
        self.assertTrue(res["pass"], res)
        self.assertIn("base 10 of 16, arm 9 of 16", row(res, "resolved")["detail"])

    def test_two_lost_issues_are_not_permitted(self):
        self.assertFalse(rules.stage4(compare(swe_records(10, 8)))["pass"])

    def test_the_token_limit(self):
        self.assertTrue(
            rules.stage4(compare(swe_records(10, 10, arm_tok=1.02)))["pass"]
        )
        res = rules.stage4(compare(swe_records(10, 10, arm_tok=1.03)))
        self.assertFalse(row(res, "tokens")["ok"])

    def test_no_swe_runs(self):
        self.assertFalse(rules.stage4(compare(experiment(arm_tok=0.9)))["pass"])


def quality_experiment(target_arm=1.0, other_arm=1.0, arm_tok=1.0):
    """Give 12 tasks. On live, the tasks t0, t1 and t2 have a score of 0."""

    def score(i, _rep):
        return target_arm if i < 3 else other_arm

    out = []
    for r in experiment(arm_tok=arm_tok, arm_score=score):
        if r["arm"] == "live" and r["task"] in ("t0", "t1", "t2"):
            r = {**r, "score": 0.0, "passed": False}
        out.append(r)
    return out


class RuleA2(unittest.TestCase):
    TARGETS = ("t0", "t1", "t2")

    def a2(self, records):
        return rules.a2(records, "live", "new", list(self.TARGETS), plan_of(records))

    def test_a_gain_on_the_targets_with_no_damage_passes(self):
        res = self.a2(quality_experiment(target_arm=1.0, arm_tok=1.02))
        self.assertTrue(res["pass"], res)

    def test_no_gain_on_the_targets_does_not_pass(self):
        res = self.a2(quality_experiment(target_arm=0.0))
        self.assertFalse(row(res, "target: the full interval")["ok"])
        self.assertFalse(res["pass"])

    def test_damage_on_the_other_tasks_does_not_pass(self):
        res = self.a2(quality_experiment(target_arm=1.0, other_arm=0.5))
        self.assertFalse(res["pass"])
        self.assertFalse(row(res, "other tasks: quality: no loss")["ok"])

    def test_a_large_token_cost_does_not_pass(self):
        res = self.a2(quality_experiment(target_arm=1.0, arm_tok=1.05))
        self.assertFalse(row(res, "cost")["ok"])

    def test_fewer_than_three_target_tasks_do_not_pass(self):
        records = quality_experiment(target_arm=1.0, arm_tok=1.02)
        res = rules.a2(records, "live", "new", ["t0", "t1"], plan_of(records))
        self.assertFalse(row(res, "target: 3 or more target tasks")["ok"])
        self.assertFalse(res["pass"])
        # The same task two times is one target task.
        res = rules.a2(records, "live", "new", ["t0", "t1", "t1"], plan_of(records))
        self.assertFalse(row(res, "target: 3 or more target tasks")["ok"])
        self.assertTrue(row(self.a2(records), "target: 3 or more target tasks")["ok"])

    def test_a_target_with_no_result_does_not_count(self):
        records = quality_experiment(target_arm=1.0)
        res = rules.a2(records, "live", "new", ["t0", "typo1", "typo2"], plan_of(records))
        self.assertFalse(row(res, "target: 3 or more target tasks")["ok"])

    def test_the_targets_and_the_other_tasks_are_from_one_period(self):
        records = [
            {**r, "started": 86400 * (1 if r["task"] in self.TARGETS else 6)}
            for r in quality_experiment(target_arm=1.0)
        ]
        res = self.a2(records)
        self.assertFalse(res["pass"])
        self.assertFalse(row(res, "all tasks: valid data")["ok"])

    def test_the_gain_rule_of_a1_is_not_a_part_of_a2(self):
        res = self.a2(quality_experiment(target_arm=1.0))
        self.assertFalse([r for r in res["rules"] if "gain" in r["name"]])


class Style(unittest.TestCase):
    def summary(self, reply, doc, docs=3):
        return {
            "live": {"reply_mean": 0.30, "doc_mean": 1.0, "docs": 3},
            "new": {"reply_mean": reply, "doc_mean": doc, "docs": docs},
        }

    def test_the_margins(self):
        self.assertTrue(
            rules.style_stage(self.summary(0.40, 1.5), "live", "new")["pass"]
        )
        self.assertFalse(
            rules.style_stage(self.summary(0.41, 1.0), "live", "new")["pass"]
        )
        self.assertFalse(
            rules.style_stage(self.summary(0.30, 1.6), "live", "new")["pass"]
        )

    def test_an_arm_with_no_result_does_not_pass(self):
        self.assertFalse(rules.style_stage({"live": {}}, "live", "new")["pass"])


class Judge(unittest.TestCase):
    def test_the_verdict_line(self):
        self.assertTrue(rules.judge_verdict("Reasons.\nVERDICT: agree\n")["pass"])
        self.assertTrue(rules.judge_verdict("**Verdict:** agree")["pass"])
        self.assertFalse(rules.judge_verdict("VERDICT: disagree")["pass"])
        self.assertFalse(rules.judge_verdict("VERDICT: not sure")["pass"])

    def test_no_verdict_or_two_verdicts_stop_the_change(self):
        self.assertFalse(rules.judge_verdict("I agree with the change.")["pass"])
        self.assertFalse(rules.judge_verdict("")["pass"])
        both = "VERDICT: agree\nVERDICT: disagree"
        self.assertFalse(rules.judge_verdict(both)["pass"])


ROSTER = ([{"id": "a"}, {"id": "b"}], {})


class SameArms(unittest.TestCase):
    def result(self, *stages, group="new"):
        """`stages` has the ops of the arms of each stage, stage 2 first."""
        metas = [
            {"invocations": [{"arms": {n: {"ops": ops} for n, ops in arms.items()}}]}
            for arms in stages
        ]
        return rules.same_arms(metas, "live", "new", group)["pass"]

    def test_each_stage_has_the_same_ops(self):
        one, other = {"live": [], "new": ["a"]}, {"live": [], "new": ["b"]}
        self.assertTrue(self.result(one, one, one))
        self.assertFalse(self.result(one, other, other))
        self.assertFalse(self.result(one, one, other))
        self.assertFalse(self.result(one, {"live": ["x"], "new": ["a"]}))
        self.assertFalse(self.result(one, {"live": []}))

    def test_a_group_has_the_ops_of_the_arm(self):
        one = {"live": [], "new": ["a", "b"]}
        group = {"live": [], "all": ["x", "a", "b"]}
        self.assertTrue(self.result(one, group, group, group="all"))
        for ops in (["x", "a"], ["a", "x", "b"], []):
            self.assertFalse(self.result(one, {"live": [], "all": ops}, group="all"))
        other = {"live": [], "all": ["a", "b", "y"]}
        self.assertFalse(self.result(one, group, other, group="all"))


class Plan(unittest.TestCase):
    def meta(self, stage="2", model="sonnet"):
        return {"stage": stage, "invocations": [{"model": model}]}

    def slots(self, reps=3, ids=("a", "b"), arms=("live", "new")):
        return {(t, arm, rep) for t in ids for arm in arms for rep in range(reps)}

    def plan_row(self, meta, slots, stage="2"):
        with mock.patch.object(rules, "roster", return_value=ROSTER):
            return rules.plan_row(meta, slots, stage, "live", "new")

    def test_the_right_plan(self):
        self.assertTrue(self.plan_row(self.meta(), self.slots())["ok"])

    def test_an_experiment_with_a_change_of_the_setup(self):
        meta = {**self.meta(), "setup_changed": ["hooks"]}
        self.assertFalse(self.plan_row(meta, self.slots())["ok"])

    def test_an_experiment_of_a_different_stage(self):
        self.assertFalse(self.plan_row(self.meta(stage="1"), self.slots())["ok"])
        self.assertFalse(self.plan_row(self.meta(stage=""), self.slots())["ok"])

    def test_a_different_model(self):
        self.assertFalse(self.plan_row(self.meta(model="haiku"), self.slots())["ok"])

    def test_too_few_runs_or_tasks(self):
        self.assertFalse(self.plan_row(self.meta(), self.slots(reps=1))["ok"])
        self.assertFalse(self.plan_row(self.meta(), self.slots(ids=("a",)))["ok"])
        self.assertFalse(self.plan_row(self.meta(), self.slots(arms=("live",)))["ok"])

    def test_stage_3_needs_the_second_model(self):
        ok = self.plan_row(self.meta("3", "opus"), self.slots(reps=2), stage="3")
        self.assertTrue(ok["ok"])
        bad = self.plan_row(self.meta("3", "sonnet"), self.slots(reps=2), stage="3")
        self.assertFalse(bad["ok"])


class ExperimentFiles(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        patch = mock.patch.object(paths, "DATA", Path(tmp.name))
        patch.start()
        self.addCleanup(patch.stop)
        self.exp = runner.exp_dir("e1")
        self.exp.mkdir(parents=True)

    def test_the_plan_has_the_runs_with_no_result_file(self):
        meta = {
            "stage": "2",
            "invocations": [
                {"tasks": ["a", "b"], "arms": {"live": {}, "new": {}}, "repeats": 2},
                {"tasks": ["a"], "arms": {"live": {}}, "repeats": 1, "first_rep": 2},
            ],
        }
        (self.exp / "meta.json").write_text(json.dumps(meta))
        slots = runner.planned_runs(self.exp)
        self.assertEqual(len(slots), 2 * 2 * 2 + 1)
        self.assertIn(("b", "new", 1), slots)
        self.assertIn(("a", "live", 2), slots)

    def test_an_experiment_belongs_to_one_stage(self):
        (self.exp / "meta.json").write_text(
            json.dumps({"stage": "1", "invocations": []})
        )
        with self.assertRaises(tasks.TaskError):
            runner.run_experiment("e1", ["live"], [], {}, stage="2")
        with self.assertRaises(tasks.TaskError):
            runner.run_experiment("e1", ["live"], [], {})

    def test_a_run_with_an_api_problem_has_no_valid_result(self):
        f = self.exp / "r0.json"
        self.assertFalse(runner.has_valid_result(f))
        f.write_text(json.dumps({"status": "infra_error"}))
        self.assertFalse(runner.has_valid_result(f))
        f.write_text(json.dumps({"status": "ok"}))
        self.assertTrue(runner.has_valid_result(f))
        f.write_text("{not json")
        self.assertFalse(runner.has_valid_result(f))


class StageResult(unittest.TestCase):
    """The result of a stage has the plan rule first, so that a wrong experiment cannot pass."""

    def result(self, stage, meta_stage, records, rule="A1", targets=None):
        plan = plan_of(records)
        meta = {"stage": meta_stage, "invocations": [{"model": "sonnet"}]}
        ids = sorted({r["task"] for r in records})
        with mock.patch.object(
            rules, "roster", return_value=([{"id": t} for t in ids], {})
        ):
            return rules.stage_result(
                stage, rule, records, plan, meta, "live", "new", targets
            )[1]

    def test_a_full_test_passes_with_the_right_experiment(self):
        res = self.result("2", "2", experiment(arm_tok=0.9))
        self.assertTrue(res["pass"], res)

    def test_the_runs_of_stage_1_cannot_count_for_stage_2(self):
        res = self.result("2", "1", experiment(arm_tok=0.9))
        self.assertFalse(res["pass"])
        self.assertFalse(row(res, "plan")["ok"])

    def test_rule_a2_needs_targets(self):
        res = self.result("2", "2", quality_experiment(), rule="A2")
        self.assertFalse(res["pass"])
        res = self.result(
            "2", "2", quality_experiment(), rule="A2", targets=["t0", "t1", "t2"]
        )
        self.assertTrue(res["pass"], res)


if __name__ == "__main__":
    unittest.main()
