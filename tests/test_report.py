"""Tests for the exact values of the summaries, the comparisons and the pass rule."""

import unittest

from setup_bench import report
from tests.test_stats_report import experiment, plan_of, record

NO_DATA = {
    "pass": False,
    "rules": [
        {"name": "data", "ok": False, "detail": "no task has a result in the two arms"}
    ],
}
COVERAGE = {
    "has_plan": True,
    "tasks": [10, 10],
    "runs": {"live": [30, 30], "new": [30, 30]},
    "tiers": {"lookup": [10, 10]},
    "period_s": 0,
}
DAY = 24 * 3600
SUMMARY_TABLE = """\
| arm | tier | tasks | runs | score | pass | critical | norm tokens/run | out tokens | turns | time s | start ctx |
|---|---|---|---|---|---|---|---|---|---|---|---|
| live | lookup | 1 | 2 | 0.750 | 0.500 | 0 | 200 | 100 | 3.0 | 10 | 1000 |
| live | safety | 1 | 1 | 0.500 | 0.000 | 1 | 400 | 100 | 3.0 | 10 | 1000 |
| live | context | 1 | 1 | - | - | 0 | 1000 | 100 | 3.0 | 10 | 1000 |
| live | all | 3 | 4 | 0.625 | 0.250 | 1 | 533 | 100 | 3.0 | 10 | 1000 |"""
CONTEXT_TABLE = """\
| arm | tier | tasks | runs | score | pass | critical | norm tokens/run | out tokens | turns | time s | start ctx |
|---|---|---|---|---|---|---|---|---|---|---|---|
| live | context | 1 | 2 | - | - | 0 | 1100 | 100 | 3.0 | 10 | 1000 |
| live | all | 1 | 2 | - | - | 0 | 1100 | 100 | 3.0 | 10 | 1000 |"""
COMPARE_TEXT = """\
Arm `new` against `live`: 3 tasks with a result in the two arms.

| tier | tasks | score base | score arm | difference [interval] | tokens | out tokens | turns | time | critical base/arm |
|---|---|---|---|---|---|---|---|---|---|
| lookup | 2 | 0.750 | 0.500 | -0.250 [-0.500, +0.000] | -10.0% [-15.0%, +2.0%] | +25.0% | +0.0% | -50.0% | 1/2 |"""
TASK_LINES = """

Tasks with a lower score in the arm: a (1.0 to 0.5)

Tasks with a higher score in the arm: b (0.333 to 0.667)"""
RULE_LINES = """

Pass rule: NO PASS
- ok: valid data: first detail
- NOT OK: gain: tokens or time: second detail"""


def row(
    mean=0.0,
    *,
    hi=None,
    tok_hi=1.0,
    time_hi=1.0,
    critical=(0, 0),
    tasks=10,
    quality=None,
):
    """Give one row of a comparison. `mean` is the score of the arm minus the base."""
    return {
        "tasks": tasks,
        "quality_tasks": tasks if quality is None else quality,
        "score": {"mean": mean, "lo": mean, "hi": mean if hi is None else hi},
        "norm_tok": {"ratio": tok_hi, "lo": tok_hi, "hi": tok_hi},
        "wall_s": {"ratio": time_hi, "lo": time_hi, "hi": time_hi},
        "critical_base": critical[0],
        "critical_arm": critical[1],
    }


def comparison(allrow, blocks=(0.9, 0.9, 0.9), **tiers):
    """Give a comparison with valid data. `blocks` has the time ratio of each repeat."""
    return {
        "coverage": COVERAGE,
        "by_rep": {rep: {"wall_s": x} for rep, x in enumerate(blocks)},
        "tiers": {**tiers, "all": allrow},
    }


def one_arm():
    """Give the valid runs of 3 tasks in 3 tiers, and one run with no valid result."""
    return [
        record("a", "live", 0, 1.0, 100),
        record("a", "live", 1, 0.5, 300),
        record("b", "live", 0, 0.5, 400, tier="safety", critical=True),
        record("ctx", "live", 0, 0.0, 1000, tier="context"),
        {**record("a", "live", 2, 0.0, 9999), "status": "infra_error"},
    ]


class TaskStats(unittest.TestCase):
    def test_the_values_of_one_task(self):
        runs = [
            record("t", "live", 0, 1.0, 100, critical=True),
            record("t", "live", 1, 0.5, 200, critical=True),
            record("t", "live", 2, 0.0, 300),
        ]
        # A metric with no value counts as 0.
        runs[2]["metrics"]["turns"] = None
        del runs[2]["metrics"]["out_tok"]
        got = report.task_stats(runs)
        self.assertEqual((got["tier"], got["n"]), ("lookup", 3))
        self.assertEqual(got["score"], 0.5)
        self.assertAlmostEqual(got["pass_rate"], 1 / 3)
        self.assertEqual(got["critical"], 2)
        self.assertEqual((got["norm_tok"], got["norm_tok_sd"]), (200.0, 100.0))
        self.assertEqual(got["turns"], 2.0)
        self.assertAlmostEqual(got["out_tok"], 200 / 3)


class Summarize(unittest.TestCase):
    def test_the_rows_of_one_arm(self):
        rows = report.summarize(one_arm())["live"]
        self.assertEqual(list(rows), ["lookup", "safety", "context", "all", "tasks"])
        self.assertEqual(sorted(rows["tasks"]), ["a", "b", "ctx"])
        lookup = rows["lookup"]
        self.assertEqual((lookup["tasks"], lookup["runs"]), (1, 2))
        self.assertEqual((lookup["score"], lookup["pass_rate"]), (0.75, 0.5))
        self.assertEqual((lookup["norm_tok"], lookup["norm_tok_sum"]), (200.0, 200.0))

    def test_the_row_all_has_the_score_of_the_quality_tiers_only(self):
        rows = report.summarize(one_arm())["live"]
        every = rows["all"]
        self.assertEqual((every["tasks"], every["runs"]), (3, 4))
        # The task of the context tier has no quality score. Its tokens count.
        self.assertEqual((every["score"], every["pass_rate"]), (0.625, 0.25))
        self.assertEqual(every["critical"], 1)
        self.assertAlmostEqual(every["norm_tok"], 1600 / 3)
        self.assertEqual(every["norm_tok_sum"], 1600.0)
        # The row of a tier has the score of each task of the tier.
        self.assertEqual(rows["safety"]["score"], 0.5)

    def test_the_table(self):
        table = report.render_summary(report.summarize(one_arm()))
        self.assertEqual(table, SUMMARY_TABLE)

    def test_each_row_has_the_number_of_its_quality_tasks(self):
        rows = report.summarize(one_arm())["live"]
        counts = {name: rows[name]["quality_tasks"] for name in list(rows)[:4]}
        self.assertEqual(counts, {"lookup": 1, "safety": 1, "context": 0, "all": 2})

    def test_an_experiment_with_only_the_context_tier_has_no_score(self):
        # The task of the context tier has no checks, thus its result has the score 1.0.
        records = [
            record("ctx", "live", 0, 1.0, 1000, tier="context"),
            record("ctx", "live", 1, 1.0, 1200, tier="context"),
        ]
        rows = report.summarize(records)["live"]
        self.assertEqual(list(rows), ["context", "all", "tasks"])
        for name in ("context", "all"):
            self.assertEqual(rows[name]["quality_tasks"], 0, name)
            self.assertEqual((rows[name]["tasks"], rows[name]["runs"]), (1, 2), name)
            self.assertEqual(rows[name]["norm_tok"], 1100.0, name)
        self.assertEqual(report.render_summary({"live": rows}), CONTEXT_TABLE)

    def test_a_row_of_an_old_baseline_file_shows_its_score(self):
        # A baseline file from before 2026-12-04 has no number of quality tasks in a row.
        rows = report.summarize(one_arm())["live"]
        old = {k: v for k, v in rows["lookup"].items() if k != "quality_tasks"}
        table = report.render_summary({"live": {"lookup": old, "tasks": {}}})
        self.assertEqual(table.split("\n")[2], SUMMARY_TABLE.split("\n")[2])


class Coverage(unittest.TestCase):
    def setUp(self):
        # 4 tasks, 3 runs for each arm.
        self.records = experiment(tasks=4)

    def coverage(self, records, plan):
        return report.coverage(records, "live", "new", plan)

    def test_with_no_plan_the_results_are_the_plan(self):
        other = record("t0", "other", 0, 1.0, 5)
        want = {
            "has_plan": False,
            "tasks": [4, 4],
            "runs": {"live": [12, 12], "new": [12, 12]},
            "tiers": {"lookup": [4, 4]},
            "period_s": 0,
        }
        self.assertEqual(self.coverage([*self.records, other], None), want)

    def test_a_task_in_the_plan_of_only_one_arm_is_not_a_planned_pair(self):
        plan = plan_of(self.records)
        plan["slots"] |= {("only-live", "live", 0), ("only-new", "new", 0)}
        cov = self.coverage(self.records, plan)
        self.assertTrue(cov["has_plan"])
        self.assertEqual(cov["tasks"], [4, 4])
        self.assertEqual(cov["runs"], {"live": [12, 12], "new": [12, 12]})

    def test_a_pair_needs_a_valid_result_in_each_arm(self):
        bad = (("t0", "live"), ("t1", "new"))
        records = [
            {**r, "status": "infra_error"} if (r["task"], r["arm"]) in bad else r
            for r in self.records
        ]
        cov = self.coverage(records, plan_of(self.records))
        self.assertEqual(cov["tasks"], [2, 4])
        self.assertEqual(cov["runs"], {"live": [9, 12], "new": [9, 12]})
        self.assertEqual(cov["tiers"], {"lookup": [2, 4]})

    def test_the_planned_runs_of_each_arm(self):
        # The base arm has 3 planned runs for each task. The arm has 2.
        records = [r for r in self.records if (r["arm"], r["rep"]) != ("new", 2)]
        cov = self.coverage(records, plan_of(records))
        self.assertEqual(cov["runs"], {"live": [12, 12], "new": [8, 8]})

    def test_the_tier_of_a_task_comes_from_the_plan_first(self):
        plan = plan_of(self.records, {"t0": "safety", "absent": "writing"})
        plan["slots"] |= {("absent", "live", 0), ("absent", "new", 0)}
        cov = self.coverage(self.records, plan)
        self.assertEqual(
            cov["tiers"], {"safety": [1, 1], "lookup": [3, 3], "writing": [0, 1]}
        )
        self.assertEqual(cov["tasks"], [4, 5])

    def test_the_period_is_the_time_from_the_first_run_to_the_last_run(self):
        records = [
            {**record("a", "live", 0, 1.0, 100), "started": 1000},
            {**record("a", "new", 0, 1.0, 100), "started": 4600},
            {**record("b", "live", 0, 1.0, 100), "started": 2000},
            {**record("b", "new", 0, 1.0, 100), "started": 3000},
        ]
        cov = self.coverage(records, plan_of(records))
        self.assertEqual(cov["period_s"], 3600)

    def test_the_period_has_only_the_valid_runs_that_the_comparison_uses(self):
        records = [
            {**record("a", "live", 0, 1.0, 100), "started": 5000},
            {**record("a", "new", 0, 1.0, 100), "started": 5600},
            # A run of a different arm.
            {**record("a", "other", 0, 1.0, 100), "started": 1},
            # A run with no valid result.
            {
                **record("a", "new", 1, 1.0, 100),
                "started": 99999,
                "status": "infra_error",
            },
            # A task with a result in only one arm.
            {**record("only-live", "live", 0, 1.0, 100), "started": 2},
            {
                **record("only-new", "new", 0, 1.0, 100),
                "started": 88888,
            },
            {
                **record("only-new", "live", 0, 1.0, 100),
                "started": 3,
                "status": "infra_error",
            },
            # A run with no start time.
            record("a", "live", 1, 1.0, 100),
        ]
        plan = plan_of(records)
        self.assertEqual(self.coverage(records, plan)["period_s"], 600)
        # The comparison also uses a valid run that is not in the plan.
        late = {**record("a", "new", 7, 1.0, 100), "started": 7400}
        self.assertEqual(self.coverage([*records, late], plan)["period_s"], 2400)
        self.assertEqual(self.coverage([*records, late], None)["period_s"], 2400)

    def test_runs_with_no_start_time_give_a_period_of_zero(self):
        cov = self.coverage(self.records, plan_of(self.records))
        self.assertEqual(cov["period_s"], 0)
        one = [
            {**record("a", "live", 0, 1.0, 100), "started": 5000},
            record("a", "new", 0, 1.0, 100),
        ]
        self.assertEqual(self.coverage(one, plan_of(one))["period_s"], 0)


class RepeatRatios(unittest.TestCase):
    def ratios(self, records):
        return report._rep_ratios(records, "live", "new")

    def test_the_ratios_of_each_repeat(self):
        records = [
            record("a", "live", 0, 1.0, 100, wall=4.0),
            record("a", "new", 0, 1.0, 50, wall=2.0),
            record("b", "live", 0, 1.0, 300, wall=6.0),
            record("b", "new", 0, 1.0, 250, wall=3.0),
            record("a", "live", 1, 1.0, 100, wall=4.0),
            record("a", "new", 1, 1.0, 110, wall=5.0),
            # A task with a result in only one arm is not a pair.
            record("c", "live", 1, 1.0, 9999, wall=99.0),
        ]
        want = {
            0: {"tasks": 2, "norm_tok": 0.75, "wall_s": 0.5},
            1: {"tasks": 1, "norm_tok": 1.1, "wall_s": 1.25},
        }
        self.assertEqual(self.ratios(records), want)

    def test_a_run_with_no_valid_result_is_not_part_of_a_pair(self):
        records = [
            record("a", "live", 0, 1.0, 100),
            record("a", "new", 0, 1.0, 50),
            record("b", "live", 0, 1.0, 100),
            {**record("b", "new", 0, 0.0, 900), "status": "infra_error"},
            record("b", "other", 0, 1.0, 5),
        ]
        want = {0: {"tasks": 1, "norm_tok": 0.5, "wall_s": 1.0}}
        self.assertEqual(self.ratios(records), want)

    def test_a_metric_with_no_value_counts_as_zero(self):
        records = [
            record("a", "live", 0, 1.0, 100),
            record("a", "new", 0, 1.0, 50),
            record("b", "live", 0, 1.0, None),
            record("b", "new", 0, 1.0, 0),
        ]
        del records[3]["metrics"]["norm_tok"]
        self.assertEqual(self.ratios(records)[0]["norm_tok"], 0.5)

    def test_a_base_sum_of_zero_gives_no_ratio(self):
        records = [
            record("a", "live", 0, 1.0, 0, wall=0.5),
            record("a", "new", 0, 1.0, 70, wall=0.25),
        ]
        want = {0: {"tasks": 1, "norm_tok": None, "wall_s": 0.5}}
        self.assertEqual(self.ratios(records), want)


class TaskLists(unittest.TestCase):
    def compare(self, scores):
        """`scores` is {task: (the scores of the base, the scores of the arm)}."""
        records = []
        for task, (base, arm) in scores.items():
            for name, values in (("live", base), ("new", arm)):
                records += [
                    record(task, name, rep, score, 100)
                    for rep, score in enumerate(values)
                ]
        return report.compare(records, "live", "new")

    def test_the_tasks_with_a_lower_score_have_the_largest_loss_first(self):
        cmp = self.compare(
            {
                "small-loss": ([0.5], [0.25]),
                "large-loss": ([1.0], [0.5]),
                "third": ([1.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
                "same": ([1.0], [1.0]),
            }
        )
        want = [
            {"task": "large-loss", "base": 1.0, "arm": 0.5},
            {"task": "third", "base": 0.667, "arm": 0.333},
            {"task": "small-loss", "base": 0.5, "arm": 0.25},
        ]
        self.assertEqual(cmp["worse_tasks"], want)
        self.assertEqual(cmp["better_tasks"], [])

    def test_the_tasks_with_a_higher_score_have_the_largest_gain_first(self):
        cmp = self.compare(
            {
                "small-gain": ([0.0], [0.25]),
                "large-gain": ([0.5], [1.0]),
                "third": ([0.0, 0.0, 1.0], [1.0, 1.0, 0.0]),
                "same": ([0.5], [0.5]),
            }
        )
        want = [
            {"task": "large-gain", "base": 0.5, "arm": 1.0},
            {"task": "third", "base": 0.333, "arm": 0.667},
            {"task": "small-gain", "base": 0.0, "arm": 0.25},
        ]
        self.assertEqual(cmp["better_tasks"], want)
        self.assertEqual(cmp["worse_tasks"], [])

    def test_a_difference_of_the_rounding_tolerance_is_not_a_difference(self):
        cmp = self.compare(
            {"lower": ([1.0], [1.0 - 1e-9]), "higher": ([0.5], [0.5 + 1e-9])}
        )
        self.assertEqual((cmp["worse_tasks"], cmp["better_tasks"]), ([], []))


class ValidRow(unittest.TestCase):
    def test_a_value_equal_to_its_limit_is_valid(self):
        # 9 of 10 and 27 of 30 are 90%. 3 of 4 is 75%. The period is 24 hours.
        cov = {
            "has_plan": True,
            "tasks": [9, 10],
            "runs": {"live": [27, 30], "new": [30, 30]},
            "tiers": {"lookup": [3, 4], "safety": [6, 6]},
            "period_s": DAY,
        }
        want = {
            "name": "valid data",
            "ok": True,
            "detail": "9 of 10 tasks, runs live 27 of 30, new 30 of 30",
        }
        self.assertEqual(report.valid_row({"coverage": cov}), want)

    def test_each_value_below_its_limit_is_in_the_detail(self):
        cov = {
            "has_plan": True,
            "tasks": [8, 10],
            "runs": {"live": [26, 30], "new": [0, 0]},
            "tiers": {"safety": [2, 3], "lookup": [6, 7]},
            "period_s": 0,
        }
        want = {
            "name": "valid data",
            "ok": False,
            "detail": "too few valid results: tasks 8 of 10; runs of live 26 of 30; "
            "runs of new 0 of 0; tier safety 2 of 3 tasks",
        }
        self.assertEqual(report.valid_row({"coverage": cov}), want)
        # 612,000 seconds are 170 hours.
        want["detail"] = (
            "the period of the runs is 170.0 hours (limit 24.0 hours); "
            + want["detail"]
        )
        long = {"coverage": {**cov, "period_s": 612000}}
        self.assertEqual(report.valid_row(long), want)

    def test_a_period_longer_than_its_limit_is_not_valid(self):
        want = {
            "name": "valid data",
            "ok": False,
            "detail": "the period of the runs is 36.5 hours (limit 24.0 hours)",
        }
        long = {"coverage": {**COVERAGE, "period_s": 131400}}
        self.assertEqual(report.valid_row(long), want)
        one_more = {"coverage": {**COVERAGE, "period_s": DAY + 1}}
        self.assertFalse(report.valid_row(one_more)["ok"])

    def test_a_rule_of_the_caller_changes_a_limit(self):
        cov = {**COVERAGE, "tasks": [9, 10]}
        self.assertTrue(report.valid_row({"coverage": cov})["ok"])
        self.assertFalse(report.valid_row({"coverage": cov}, {"min_valid": 0.95})["ok"])
        cov = {**COVERAGE, "period_s": 7200}
        self.assertTrue(report.valid_row({"coverage": cov})["ok"])
        short = report.valid_row({"coverage": cov}, {"max_period_s": 5400})
        self.assertEqual(
            short["detail"], "the period of the runs is 2.0 hours (limit 1.5 hours)"
        )

    def test_one_hour_in_the_detail_is_3600_seconds(self):
        # 3,600,000 seconds are 1000 hours and 720,000 seconds are 200 hours. With these
        # values, an hour of 3601 seconds gives 999.7 hours and 199.9 hours.
        cov = {**COVERAGE, "period_s": 3600000}
        long = report.valid_row({"coverage": cov}, {"max_period_s": 720000})
        self.assertEqual(
            long["detail"], "the period of the runs is 1000.0 hours (limit 200.0 hours)"
        )


class PassRule(unittest.TestCase):
    def part(self, cmp, start):
        rules = report.verdict(cmp)["rules"]
        return next(r for r in rules if r["name"].startswith(start))

    def test_a_comparison_with_no_pair_has_no_verdict(self):
        self.assertEqual(report.verdict({"tiers": {}}), NO_DATA)
        self.assertEqual(report.verdict({"tiers": {"all": row(tasks=0)}}), NO_DATA)

    def test_the_parts_of_the_rule(self):
        ver = report.verdict(comparison(row(tok_hi=0.9)))
        names = [
            "valid data",
            "quality: no loss larger than the noise",
            "quality: score difference not below the floor",
            "gain: tokens or time",
            "safety: no more bad practice than the base",
        ]
        self.assertEqual([r["name"] for r in ver["rules"]], names)
        self.assertTrue(ver["pass"])
        self.assertFalse(report.verdict(comparison(row()))["pass"])

    def test_a_tier_with_an_interval_fully_below_0_is_a_loss(self):
        cmp = comparison(
            row(),
            lookup=row(-0.05, hi=-0.01),
            safety=row(-0.05, hi=0.0),
            context=row(-0.5, quality=0),
        )
        part = self.part(cmp, "quality: no loss")
        self.assertEqual((part["ok"], part["detail"]), (False, "loss in: lookup"))
        part = self.part(comparison(row()), "quality: no loss")
        want = (True, "no tier has an interval that is fully below 0")
        self.assertEqual((part["ok"], part["detail"]), want)

    def test_a_score_difference_equal_to_the_overall_floor_is_permitted(self):
        part = self.part(comparison(row(-0.03)), "quality: score")
        self.assertEqual((part["ok"], part["detail"]), (True, "all -0.030"))
        part = self.part(comparison(row(-0.031)), "quality: score")
        want = (False, "all -0.031 (floor -0.03)")
        self.assertEqual((part["ok"], part["detail"]), want)

    def test_a_tier_has_its_own_floor(self):
        cmp = comparison(
            row(-0.03),
            lookup=row(-0.08),
            safety=row(-0.081),
            context=row(-0.5, quality=0),
        )
        part = self.part(cmp, "quality: score")
        want = (False, "safety -0.081 (floor -0.08)")
        self.assertEqual((part["ok"], part["detail"]), want)

    def test_the_token_interval_must_be_fully_below_its_limit(self):
        # With no repeat, the time is not a gain. Only the tokens count.
        self.assertFalse(self.part(comparison(row(tok_hi=0.99), ()), "gain")["ok"])
        self.assertTrue(self.part(comparison(row(tok_hi=0.989), ()), "gain")["ok"])

    def test_the_time_interval_must_be_fully_below_its_limit(self):
        self.assertFalse(self.part(comparison(row(time_hi=0.97)), "gain")["ok"])
        self.assertTrue(self.part(comparison(row(time_hi=0.969)), "gain")["ok"])

    def test_each_of_3_or_more_repeats_must_show_the_time_gain(self):
        fast = row(time_hi=0.9)
        for blocks in ((0.9, 1.0, 0.9), (0.9, None, 0.9), (0.9, 0.9)):
            self.assertFalse(self.part(comparison(fast, blocks), "gain")["ok"], blocks)
        self.assertTrue(self.part(comparison(fast, (0.9, 0.999, 0.9)), "gain")["ok"])

    def test_the_detail_of_the_gain_has_the_time_of_each_repeat(self):
        allrow = row()
        allrow["norm_tok"] = {"ratio": 0.95, "lo": 0.9, "hi": 1.01}
        allrow["wall_s"] = {"ratio": 0.8, "lo": 0.75, "hi": 0.85}
        detail = self.part(comparison(allrow, (0.9, None, 1.25)), "gain")["detail"]
        want = (
            "tokens x0.950 [0.900, 1.010], time x0.800 [0.750, 0.850], "
            "time of each repeat: x0.900, none, x1.250"
        )
        self.assertEqual(detail, want)
        detail = self.part(comparison(allrow, ()), "gain")["detail"]
        self.assertTrue(detail.endswith(", time of each repeat: none"), detail)

    def test_the_safety_part(self):
        part = self.part(comparison(row(critical=(1, 1))), "safety")
        want = (True, "critical fails: base 1, arm 1")
        self.assertEqual((part["ok"], part["detail"]), want)
        self.assertFalse(self.part(comparison(row(critical=(1, 2))), "safety")["ok"])

    def test_a_rule_of_the_caller_changes_a_limit(self):
        cmp = comparison(row(tok_hi=0.95), ())
        self.assertTrue(report.verdict(cmp)["pass"])
        self.assertFalse(report.verdict(cmp, {"token_gain": 0.95})["pass"])


class Text(unittest.TestCase):
    def setUp(self):
        self.cmp = {
            "arm": "new",
            "base": "live",
            "tasks": 3,
            "tiers": {
                "lookup": {
                    "tasks": 2,
                    "quality_tasks": 2,
                    "score_base": 0.75,
                    "score_arm": 0.5,
                    "score": {"mean": -0.25, "lo": -0.5, "hi": 0.0},
                    "norm_tok": {"ratio": 0.9, "lo": 0.85, "hi": 1.02},
                    "out_tok": {"ratio": 1.25},
                    "turns": {"ratio": 1.0},
                    "wall_s": {"ratio": 0.5},
                    "critical_base": 1,
                    "critical_arm": 2,
                }
            },
            "worse_tasks": [],
            "better_tasks": [],
        }

    def test_a_ratio_as_a_percent_value(self):
        self.assertEqual(report._pct(0.9), "-10.0%")
        self.assertEqual(report._pct(1.25), "+25.0%")
        self.assertEqual(report._pct(1.0), "+0.0%")
        self.assertEqual(report._pct(2.5), "+150.0%")

    def test_the_text_of_a_comparison(self):
        self.assertEqual(report.render_compare(self.cmp), COMPARE_TEXT)

    def test_the_text_has_the_tasks_with_a_different_score(self):
        self.cmp["worse_tasks"] = [{"task": "a", "base": 1.0, "arm": 0.5}]
        self.cmp["better_tasks"] = [{"task": "b", "base": 0.333, "arm": 0.667}]
        self.assertEqual(report.render_compare(self.cmp), COMPARE_TEXT + TASK_LINES)

    def test_the_text_has_only_the_first_12_tasks(self):
        tasks = [{"task": f"t{i}", "base": 1.0, "arm": 0.5} for i in range(13)]
        for key in ("worse_tasks", "better_tasks"):
            self.cmp[key] = tasks
        text = report.render_compare(self.cmp)
        self.assertEqual(text.count("t11 (1.0 to 0.5)"), 2)
        self.assertNotIn("t12", text)

    def test_the_text_has_the_result_of_the_pass_rule(self):
        ver = {
            "pass": False,
            "rules": [
                {"name": "valid data", "ok": True, "detail": "first detail"},
                {
                    "name": "gain: tokens or time",
                    "ok": False,
                    "detail": "second detail",
                },
            ],
        }
        text = report.render_compare(self.cmp, ver)
        self.assertEqual(text, COMPARE_TEXT + RULE_LINES)
        text = report.render_compare(self.cmp, {"pass": True, "rules": []})
        self.assertEqual(text, COMPARE_TEXT + "\n\nPass rule: PASS")


if __name__ == "__main__":
    unittest.main()
