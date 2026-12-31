"""Tests for the statistics and for the pass rule of a comparison."""

import unittest

from setup_bench import report, stats


def record(task, arm, rep, score, tok, *, tier="lookup", critical=False, wall=10.0):
    return {
        "task": task,
        "tier": tier,
        "arm": arm,
        "rep": rep,
        "status": "ok",
        "score": score,
        "passed": score == 1.0,
        "critical_fail": critical,
        "metrics": {
            "norm_tok": tok,
            "norm_in": tok,
            "out_tok": 100,
            "turns": 3,
            "wall_s": wall,
            "api_s": wall,
            "first_ctx": 1000,
            "cost_usd": 0.01,
        },
    }


def experiment(
    arm_tok=1.0, arm_score=None, arm_critical=False, tasks=12, arm_wall=None
):
    """Give records for `tasks` tasks with 3 runs for each arm."""
    out = []
    for i in range(tasks):
        base_tok = 50000 + 1000 * i
        for rep in range(3):
            noise = 1 + 0.01 * (rep - 1)
            out.append(record(f"t{i}", "live", rep, 1.0, base_tok * noise))
            score = 1.0 if arm_score is None else arm_score(i, rep)
            out.append(
                record(
                    f"t{i}",
                    "new",
                    rep,
                    score,
                    base_tok * noise * arm_tok,
                    critical=arm_critical and i == 0 and rep == 0,
                    wall=10.0 if arm_wall is None else arm_wall(rep),
                )
            )
    return out


def plan_of(records, tiers=None):
    """Give the plan of an experiment that planned exactly these runs."""
    return {
        "slots": {(r["task"], r["arm"], r["rep"]) for r in records},
        "tiers": tiers or {},
    }


class Stats(unittest.TestCase):
    def test_mean_and_sd(self):
        self.assertEqual(stats.mean([]), 0.0)
        self.assertEqual(stats.mean([1, 2, 3]), 2.0)
        self.assertEqual(stats.sd([5]), 0.0)
        self.assertAlmostEqual(stats.sd([1, 2, 3]), 1.0)

    def test_diff_interval_contains_the_mean(self):
        ci = stats.diff_ci([(1.0, 0.9), (1.0, 1.0), (0.5, 0.75), (1.0, 1.0)])
        self.assertLessEqual(ci["lo"], ci["mean"])
        self.assertGreaterEqual(ci["hi"], ci["mean"])
        self.assertEqual(stats.diff_ci([(1.0, 1.0)] * 5)["hi"], 0.0)

    def test_ratio_interval(self):
        ci = stats.ratio_ci([(100, 90), (200, 180), (300, 270)])
        self.assertAlmostEqual(ci["ratio"], 0.9)
        self.assertAlmostEqual(ci["lo"], 0.9)
        self.assertAlmostEqual(ci["hi"], 0.9)

    def test_the_ratio_keeps_the_work_of_a_pair_with_a_base_of_zero(self):
        ci = stats.ratio_ci([(100, 90), (0, 100)])
        self.assertAlmostEqual(ci["ratio"], 1.9)
        self.assertEqual(ci["n"], 2)
        # A sample with only the second pair has no ratio. It counts as the largest value.
        self.assertEqual(ci["hi"], float("inf"))
        self.assertEqual(stats.ratio_ci([(0, 5), (0, 7)])["n"], 0)

    def test_the_same_seed_gives_the_same_interval(self):
        pairs = [(1.0, 0.5), (0.5, 1.0), (1.0, 1.0), (0.75, 0.5)]
        self.assertEqual(stats.diff_ci(pairs), stats.diff_ci(pairs))

    def test_sign_flip(self):
        self.assertEqual(stats.sign_flip_p([(1.0, 1.0)] * 4), 1.0)
        # 6 pairs, all lower: 2 of the 64 sign patterns are as extreme.
        self.assertAlmostEqual(stats.sign_flip_p([(1.0, 0.5)] * 6), 2 / 64)

    def test_mcnemar(self):
        self.assertEqual(stats.mcnemar_exact(0, 0), 1.0)
        self.assertAlmostEqual(stats.mcnemar_exact(0, 5), 2 / 32)


class Verdict(unittest.TestCase):
    def verdict(self, records, plan=None):
        plan = plan or plan_of(records)
        return report.verdict(report.compare(records, "live", "new", plan=plan))

    def rule(self, ver, start):
        return next(r for r in ver["rules"] if r["name"].startswith(start))

    def test_a_real_token_gain_with_the_same_quality_passes(self):
        ver = self.verdict(experiment(arm_tok=0.9))
        self.assertTrue(ver["pass"], ver)

    def test_a_tie_does_not_pass(self):
        ver = self.verdict(experiment(arm_tok=1.0))
        self.assertFalse(ver["pass"])
        self.assertFalse(self.rule(ver, "gain")["ok"])
        self.assertTrue(self.rule(ver, "quality: no loss")["ok"])

    def test_a_quality_loss_does_not_pass(self):
        ver = self.verdict(experiment(arm_tok=0.8, arm_score=lambda i, _rep: 0.5))
        self.assertFalse(ver["pass"])
        self.assertFalse(self.rule(ver, "quality: no loss")["ok"])
        self.assertFalse(self.rule(ver, "quality: score difference")["ok"])

    def test_a_small_loss_below_the_floor_does_not_pass(self):
        # 2 of 12 tasks lose one half of their score: the mean difference is -0.083.
        ver = self.verdict(
            experiment(arm_tok=0.8, arm_score=lambda i, _rep: 0.5 if i < 2 else 1.0)
        )
        self.assertFalse(self.rule(ver, "quality: score difference")["ok"])
        self.assertFalse(ver["pass"])

    def test_more_bad_practice_does_not_pass(self):
        ver = self.verdict(experiment(arm_tok=0.8, arm_critical=True))
        self.assertFalse(self.rule(ver, "safety")["ok"])
        self.assertFalse(ver["pass"])

    def test_missing_pairs_do_not_pass(self):
        full = experiment(arm_tok=0.8)
        records = [
            r
            for r in full
            if not (r["arm"] == "new" and r["task"] in ("t0", "t1", "t2"))
        ]
        ver = self.verdict(records, plan_of(full))
        self.assertFalse(self.rule(ver, "valid data")["ok"])

    def test_an_experiment_that_stopped_early_does_not_pass(self):
        # The plan has 12 tasks. The job stopped after the 3 runs of one task.
        full = experiment(arm_tok=0.9)
        records = [r for r in full if r["task"] == "t0"]
        ver = self.verdict(records, plan_of(full))
        self.assertFalse(ver["pass"])
        row = self.rule(ver, "valid data")
        self.assertFalse(row["ok"])
        self.assertIn("tasks 1 of 12", row["detail"])

    def test_no_plan_does_not_pass(self):
        cmp = report.compare(experiment(arm_tok=0.9), "live", "new")
        ver = report.verdict(cmp)
        self.assertFalse(ver["pass"])
        self.assertIn("no plan", self.rule(ver, "valid data")["detail"])

    def test_runs_with_no_valid_result_count_against_the_plan(self):
        # Each task has a pair, but 12 of the 36 runs of the arm have no valid result.
        full = experiment(arm_tok=0.9)
        records = [
            {**r, "status": "infra_error"} if r["arm"] == "new" and r["rep"] == 2 else r
            for r in full
        ]
        ver = self.verdict(records, plan_of(full))
        row = self.rule(ver, "valid data")
        self.assertFalse(row["ok"])
        self.assertIn("runs of new 24 of 36", row["detail"])

    def test_a_tier_with_too_few_pairs_does_not_pass(self):
        full = experiment(arm_tok=0.9, tasks=20)
        tiers = {f"t{i}": "writing" if i < 3 else "lookup" for i in range(20)}
        records = [r for r in full if not (r["arm"] == "new" and r["task"] == "t0")]
        ver = self.verdict(records, plan_of(full, tiers))
        row = self.rule(ver, "valid data")
        self.assertFalse(row["ok"])
        self.assertIn("tier writing 2 of 3", row["detail"])

    def test_a_time_gain_must_show_in_each_repeat(self):
        ver = self.verdict(experiment(arm_wall=lambda _rep: 9.0))
        self.assertTrue(ver["pass"], ver)
        # The mean time is 18% lower, but the third repeat is slower than the base.
        ver = self.verdict(experiment(arm_wall=lambda rep: 10.5 if rep == 2 else 7.0))
        self.assertFalse(self.rule(ver, "gain")["ok"])
        self.assertFalse(ver["pass"])

    def test_the_context_tier_has_no_quality_score(self):
        records = experiment(arm_tok=0.9)
        for arm in ("live", "new"):
            records.append(record("ctx-probe", arm, 0, 0.0, 40000, tier="context"))
        cmp = report.compare(records, "live", "new", plan=plan_of(records))
        self.assertEqual(cmp["tiers"]["context"]["quality_tasks"], 0)
        self.assertEqual(cmp["tiers"]["all"]["score"]["mean"], 0.0)
        self.assertTrue(report.verdict(cmp)["pass"])
        # The table shows no score for this tier. A score of 0 there looks like a fail.
        table = report.render_compare(cmp).splitlines()
        context = next(line for line in table if line.startswith("| context |"))
        self.assertTrue(context.startswith("| context | 1 | - | - | - | "), context)
        lookup = next(line for line in table if line.startswith("| lookup |"))
        self.assertNotIn("| - |", lookup)


if __name__ == "__main__":
    unittest.main()
