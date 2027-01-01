"""Tests for the exact limits and the exact texts of the pass rules of each stage."""

import unittest
from unittest import mock

from setup_bench import report, rules, tasks
from tests.test_rules import quality_experiment, swe_records
from tests.test_stats_report import experiment, plan_of, record

PLAN = "plan: the experiment has the runs of this stage"
QUALITY = "quality: score difference not below the floor"
SAFETY = "safety: no more bad practice than the base"
ROSTER = ([{"id": "a"}, {"id": "b"}], {})
STYLE_BASE = {"reply_mean": 0.30, "doc_mean": 1.0, "docs": 3}


def tier_row(mean=0.0, *, tok=1.0, time=1.0, critical=(0, 0), tasks=10, quality=None):
    """Give one row of a comparison. `mean` is the score of the arm minus the base."""
    return {
        "tasks": tasks,
        "quality_tasks": tasks if quality is None else quality,
        "score": {"mean": mean, "lo": mean, "hi": mean},
        "norm_tok": {"ratio": tok},
        "wall_s": {"ratio": time},
        "critical_base": critical[0],
        "critical_arm": critical[1],
    }


def comparison(allrow, **tiers):
    return {"tiers": {**tiers, "all": allrow}}


def part(res, start):
    return next(r for r in res["rules"] if r["name"].startswith(start))


class Stage1Limits(unittest.TestCase):
    def test_a_comparison_with_no_pair_has_no_result(self):
        self.assertEqual(rules.stage1({"tiers": {}}), rules.no_data())
        self.assertEqual(rules.stage1(comparison(tier_row(tasks=0))), rules.no_data())
        want = {
            "pass": False,
            "rules": [
                {
                    "name": "data",
                    "ok": False,
                    "detail": "no task has a result in the two arms",
                }
            ],
        }
        self.assertEqual(rules.no_data(), want)

    def test_a_rounding_error_at_the_floor_is_not_a_loss(self):
        # (0.7 - 1.0) / 10 is -0.030000000000000006 and not -0.03.
        records = [
            record(f"t{i}", arm, 0, 0.7 if (i, arm) == (0, "new") else 1.0, 100)
            for i in range(10)
            for arm in ("live", "new")
        ]
        cmp = report.compare(records, "live", "new", plan=plan_of(records))
        self.assertLess(cmp["tiers"]["all"]["score"]["mean"], -0.03)
        self.assertTrue(part(rules.stage1(cmp), QUALITY)["ok"])
        self.assertTrue(part(report.verdict(cmp), QUALITY)["ok"])

    def test_a_score_difference_equal_to_its_floor_is_permitted(self):
        cmp = comparison(
            tier_row(-0.03, tok=0.9),
            lookup=tier_row(-0.08),
            context=tier_row(-0.5, quality=0),
        )
        res = rules.stage1(cmp)
        want = {"name": QUALITY, "ok": True, "detail": "all -0.030"}
        self.assertEqual(part(res, "quality"), want)
        self.assertTrue(res["pass"])

    def test_the_overall_floor_and_the_floor_of_a_tier(self):
        # The safety tier is above the floor of a tier and below the overall floor.
        cmp = comparison(
            tier_row(-0.031), lookup=tier_row(-0.081), safety=tier_row(-0.05)
        )
        got = part(rules.stage1(cmp), "quality")
        want = "lookup -0.081 (floor -0.08); all -0.031 (floor -0.03)"
        self.assertEqual((got["ok"], got["detail"]), (False, want))

    def test_the_gain_needs_a_value_below_its_limit(self):
        cases = (
            (0.99, 1.0, False),
            (0.989, 1.0, True),
            (1.0, 0.97, False),
            (1.0, 0.969, True),
        )
        for tok, time, want in cases:
            res = rules.stage1(comparison(tier_row(tok=tok, time=time)))
            self.assertEqual(part(res, "gain")["ok"], want, (tok, time))
        self.assertEqual(part(res, "gain")["detail"], "tokens x1.000, time x0.969")

    def test_the_parts_of_the_rule(self):
        res = rules.stage1(comparison(tier_row(critical=(1, 2))))
        names = [QUALITY, SAFETY, "gain: tokens or time (point value)"]
        self.assertEqual([r["name"] for r in res["rules"]], names)
        want = (False, "critical fails: base 1, arm 2")
        self.assertEqual((res["rules"][1]["ok"], res["rules"][1]["detail"]), want)


class Stage3Limits(unittest.TestCase):
    def test_a_comparison_with_no_pair_has_no_result(self):
        self.assertEqual(rules.stage3({"tiers": {}}), rules.no_data())
        self.assertEqual(rules.stage3(comparison(tier_row(tasks=0))), rules.no_data())

    def test_rule_a1_needs_a_token_ratio_below_its_limit(self):
        got = part(rules.stage3(comparison(tier_row(tok=1.0))), "tokens")
        want = {"name": "tokens", "ok": False, "detail": "x1.000 (limit 1.00)"}
        self.assertEqual(got, want)
        res = rules.stage3(comparison(tier_row(tok=0.999)))
        self.assertTrue(part(res, "tokens")["ok"])

    def test_rule_a2_permits_a_token_ratio_equal_to_its_limit(self):
        got = part(rules.stage3(comparison(tier_row(tok=1.03)), "A2"), "tokens")
        want = {"name": "tokens", "ok": True, "detail": "x1.030 (limit 1.03)"}
        self.assertEqual(got, want)
        res = rules.stage3(comparison(tier_row(tok=1.031)), "A2")
        self.assertFalse(part(res, "tokens")["ok"])

    def test_a_score_difference_equal_to_the_floor_is_permitted(self):
        got = part(rules.stage3(comparison(tier_row(-0.05))), "quality")
        want = {"name": QUALITY, "ok": True, "detail": "all -0.050 (floor -0.05)"}
        self.assertEqual(got, want)
        res = rules.stage3(comparison(tier_row(-0.051)))
        self.assertFalse(part(res, "quality")["ok"])


class RuleA2Limits(unittest.TestCase):
    TARGETS = ("t0", "t1", "t2")

    def a2(self, arm_tok, targets=TARGETS):
        """Give the result for 6 tasks. The arm repairs the tasks t0, t1 and t2."""
        records = []
        for i in range(6):
            for rep in range(3):
                base = 0.0 if i < 3 else 1.0
                records.append(record(f"t{i}", "live", rep, base, 100))
                records.append(record(f"t{i}", "new", rep, 1.0, arm_tok))
        return rules.a2(records, "live", "new", list(targets), plan_of(records))

    def test_target_tasks_with_no_pair_have_no_result(self):
        self.assertEqual(self.a2(100, targets=("absent",)), rules.no_data())

    def test_a_token_ratio_equal_to_the_limit_is_permitted(self):
        res = self.a2(103)
        want = {
            "name": "cost: tokens on all tasks",
            "ok": True,
            "detail": "x1.030 (limit 1.03)",
        }
        self.assertEqual(part(res, "cost"), want)
        self.assertTrue(res["pass"], res)
        self.assertFalse(part(self.a2(104), "cost")["ok"])

    def test_the_parts_of_the_rule(self):
        names = [
            "target: 3 or more target tasks",
            "target: valid data",
            "target: the full interval of the score difference is above 0",
            "other tasks: valid data",
            "other tasks: quality: no loss larger than the noise",
            "other tasks: quality: score difference not below the floor",
            "other tasks: safety: no more bad practice than the base",
            "all tasks: valid data",
            "cost: tokens on all tasks",
        ]
        res = self.a2(100)
        self.assertEqual([r["name"] for r in res["rules"]], names)
        want = "+1.000 [+1.000, +1.000] on 3 tasks"
        self.assertEqual(part(res, "target: the full")["detail"], want)
        self.assertEqual(part(res, "target: 3 or")["detail"], "3 target tasks")


class StyleRows(unittest.TestCase):
    def test_one_arm_with_no_result_has_no_result(self):
        for name in ("live", "new"):
            res = rules.style_stage({name: STYLE_BASE}, "live", "new")
            self.assertEqual(res, rules.no_data(), name)

    def test_the_rows(self):
        arm = {"reply_mean": 0.40, "doc_mean": 1.5, "docs": 2}
        res = rules.style_stage({"live": STYLE_BASE, "new": arm}, "live", "new")
        want = {
            "pass": True,
            "rules": [
                {
                    "name": "replies: hits for each reply",
                    "ok": True,
                    "detail": "base 0.300, arm 0.400 (margin 0.10)",
                },
                {
                    "name": "documents: hits for each document",
                    "ok": True,
                    "detail": "base 1.00, arm 1.50 (margin 0.50)",
                },
            ],
        }
        self.assertEqual(res, want)

    def test_no_documents_in_the_two_arms_give_no_row(self):
        none = {**STYLE_BASE, "docs": 0}
        res = rules.style_stage({"live": none, "new": none}, "live", "new")
        self.assertEqual(
            [r["name"] for r in res["rules"]], ["replies: hits for each reply"]
        )
        self.assertTrue(res["pass"])

    def test_documents_in_only_one_arm_stop_the_change(self):
        for base_docs, arm_docs in ((0, 2), (2, 0)):
            summary = {
                "live": {**STYLE_BASE, "docs": base_docs},
                "new": {"reply_mean": 0.30, "doc_mean": 1.0, "docs": arm_docs},
            }
            res = rules.style_stage(summary, "live", "new")
            self.assertFalse(res["pass"])
            self.assertEqual(
                res["rules"][1]["detail"],
                f"documents: base {base_docs}, arm {arm_docs}",
            )


class JudgeDetail(unittest.TestCase):
    def test_the_detail_has_each_verdict(self):
        cases = {
            "VERDICT: agree": "verdict: agree",
            "A text with no line.": "verdict: no verdict line",
            "VERDICT: disagree\nVERDICT: agree": "verdict: agree, disagree",
            "": "verdict: no verdict line",
        }
        for text, want in cases.items():
            res = rules.judge_verdict(text)
            self.assertEqual(res["rules"][0]["detail"], want)
        for text in (
            "VERDICT: agree / disagree / not sure",
            "VERDICT: agree only if the change is smaller",
            "VERDICT: agree\nVERDICT: disagree, because the data is small",
            "VERDICT: reject\nVERDICT: agree",
            "VERDICT: agree\nVERDICT: agree",
        ):
            self.assertFalse(rules.judge_verdict(text)["pass"], text)
        self.assertTrue(rules.judge_verdict("**VERDICT: agree.**")["pass"])
        res = rules.judge_verdict("verdict: Not Sure")
        self.assertEqual(res["rules"][0]["detail"], "verdict: not sure")
        self.assertEqual(
            res["rules"][0]["name"], "second judge: the verdict is `agree`"
        )


class PlanDetail(unittest.TestCase):
    def meta(self, stage="2", model="sonnet"):
        return {"stage": stage, "invocations": [{"model": model}]}

    def slots(self, reps=3, ids=("a", "b"), arms=("live", "new")):
        return {(t, arm, rep) for t in ids for arm in arms for rep in range(reps)}

    def plan_row(self, meta, slots, stage="2"):
        with mock.patch.object(rules, "roster", return_value=ROSTER):
            return rules.plan_row(meta, slots, stage, "live", "new")

    def detail(self, meta, slots, stage="2"):
        row = self.plan_row(meta, slots, stage)
        self.assertFalse(row["ok"])
        return row["detail"]

    def test_the_right_plan(self):
        want = {
            "name": PLAN,
            "ok": True,
            "detail": "2 tasks, 3 runs for each arm, model sonnet",
        }
        self.assertEqual(self.plan_row(self.meta(), self.slots()), want)

    def test_stage_1_and_stage_4_have_one_run_for_each_task(self):
        for stage in ("1", "4"):
            meta = self.meta(stage)
            self.assertTrue(self.plan_row(meta, self.slots(reps=1), stage)["ok"])
            got = self.detail(meta, self.slots(reps=2), stage)
            want = (
                "arm live: not 1 runs for each task; arm new: not 1 runs for each task"
            )
            self.assertEqual(got, want)

    def test_the_stage_of_the_experiment(self):
        got = self.detail(self.meta(stage="1"), self.slots())
        self.assertEqual(got, "the experiment belongs to stage '1'")
        got = self.detail({"invocations": [{"model": "sonnet"}]}, self.slots())
        self.assertEqual(got, "the experiment belongs to stage 'none'")

    def test_the_model(self):
        got = self.detail(self.meta(model="haiku"), self.slots())
        self.assertEqual(got, "model ['haiku'], not sonnet")

    def test_the_arm_with_too_few_tasks(self):
        slots = self.slots(arms=("live",)) | self.slots(arms=("new",), ids=("a",))
        got = self.detail(self.meta(), slots)
        self.assertEqual(got, "arm new: 1 of the 2 tasks of the stage, 0 other tasks")

    def test_the_arm_with_a_task_of_a_different_stage(self):
        slots = self.slots() | {("x", "live", 0)}
        got = self.detail(self.meta(), slots)
        self.assertEqual(got, "arm live: 2 of the 2 tasks of the stage, 1 other tasks")

    def test_the_arm_with_too_few_runs(self):
        slots = self.slots(arms=("live",)) | self.slots(arms=("new",), reps=2)
        got = self.detail(self.meta(), slots)
        self.assertEqual(got, "arm new: not 3 runs for each task")

    def test_each_problem_is_in_the_detail(self):
        got = self.detail(self.meta("1", "haiku"), self.slots(reps=2))
        want = (
            "the experiment belongs to stage '1'; model ['haiku'], not sonnet; "
            "arm live: not 3 runs for each task; arm new: not 3 runs for each task"
        )
        self.assertEqual(got, want)


class Roster(unittest.TestCase):
    def test_the_tasks_of_each_stage(self):
        with mock.patch.object(tasks, "load", return_value=ROSTER) as load:
            for stage in ("1", "2", "3", "4"):
                self.assertEqual(rules.roster(stage), ROSTER)
        want = [
            mock.call(list(tasks.TIERS)),
            mock.call(list(tasks.TIERS)),
            mock.call(gate_only=True),
            mock.call(["swe"]),
        ]
        self.assertEqual(load.call_args_list, want)

    def test_the_runs_of_each_stage(self):
        plan = {
            s: (p["roster"], p["repeats"], p["model"])
            for s, p in rules.STAGE_PLAN.items()
        }
        want = {
            "1": ("sandbox", 1, "sonnet"),
            "2": ("sandbox", 3, "sonnet"),
            "3": ("fast", 2, "opus"),
            "4": ("swe", 1, "sonnet"),
        }
        self.assertEqual(plan, want)


class StageRows(unittest.TestCase):
    def result(self, stage, records, rule="A1", targets=None, model="sonnet"):
        meta = {"stage": stage, "invocations": [{"model": model}]}
        ids = [{"id": t} for t in sorted({r["task"] for r in records})]
        with mock.patch.object(rules, "roster", return_value=(ids, {})):
            return rules.stage_result(
                stage, rule, records, plan_of(records), meta, "live", "new", targets
            )[1]

    def names(self, res):
        return [r["name"] for r in res["rules"]]

    def test_the_rows_of_stage_1(self):
        records = [r for r in experiment(arm_tok=0.9) if r["rep"] == 0]
        res = self.result("1", records)
        want = [
            PLAN,
            "valid data",
            QUALITY,
            SAFETY,
            "gain: tokens or time (point value)",
        ]
        self.assertEqual(self.names(res), want)
        self.assertTrue(res["pass"], res)

    def test_the_rows_of_stage_2(self):
        res = self.result("2", experiment(arm_tok=0.9))
        want = [
            PLAN,
            "valid data",
            "quality: no loss larger than the noise",
            QUALITY,
            "gain: tokens or time",
            SAFETY,
        ]
        self.assertEqual(self.names(res), want)

    def test_the_rows_of_stage_3(self):
        records = [r for r in experiment(arm_tok=0.9) if r["rep"] < 2]
        res = self.result("3", records, model="opus")
        self.assertEqual(
            self.names(res), [PLAN, "valid data", QUALITY, SAFETY, "tokens"]
        )
        self.assertTrue(res["pass"], res)

    def test_the_rows_of_stage_4(self):
        res = self.result("4", swe_records(10, 10))
        want = [PLAN, "valid data", "resolved issues", "tokens"]
        self.assertEqual(self.names(res), want)
        self.assertTrue(res["pass"], res)

    def test_rule_a2_with_no_target_task_has_a_row_that_does_not_pass(self):
        res = self.result("2", quality_experiment(), rule="A2")
        want = {
            "name": "target tasks",
            "ok": False,
            "detail": "rule A2 needs target tasks",
        }
        self.assertEqual(part(res, "target tasks"), want)
        self.assertEqual(self.names(res), [PLAN, "target tasks", "data"])


class Render(unittest.TestCase):
    def test_the_text_of_a_result(self):
        res = {
            "pass": False,
            "rules": [
                {"name": "plan", "ok": True, "detail": "first detail"},
                {"name": "gain", "ok": False, "detail": "second detail"},
            ],
        }
        want = (
            "Stage 1: NO PASS\n- ok: plan: first detail\n- NOT OK: gain: second detail"
        )
        self.assertEqual(rules.render("Stage 1", res), want)
        res = {"pass": True, "rules": []}
        self.assertEqual(rules.render("Stage 2", res), "Stage 2: PASS")


if __name__ == "__main__":
    unittest.main()
