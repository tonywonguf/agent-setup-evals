"""Tests for the guards and the small functions of the runner. No session starts."""

import contextlib
import io
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from setup_bench import runner

MB = 1024
PRESSURE_LOW = "some avg10=0.00 avg60=1.00 avg300=2.00 total=1\nfull avg10=0.00 avg60=0.00 avg300=0.00 total=1\n"


def meminfo(available_mb=8000, swap_total_mb=16000, swap_free_mb=8000) -> str:
    return (
        "MemTotal:       16000000 kB\n"
        f"MemAvailable:   {available_mb * MB} kB\n"
        f"SwapTotal:      {swap_total_mb * MB} kB\n"
        f"SwapFree:       {swap_free_mb * MB} kB\n"
    )


class Computer:
    """A stand-in for the memory files and the disk of the computer."""

    def __init__(
        self, test, mem=None, pressure=PRESSURE_LOW, blocks=1_000_000, block_size=4096
    ):
        self.files = {
            "/proc/meminfo": mem or meminfo(),
            "/proc/pressure/memory": pressure,
        }
        self.disk = types.SimpleNamespace(f_bavail=blocks, f_frsize=block_size)
        self.tmp = tempfile.TemporaryDirectory()
        test.addCleanup(self.tmp.cleanup)
        self.cache = Path(self.tmp.name) / "cache" / "setup-bench"
        files = self.files

        def read_text(path, *_a, **_kw):
            text = files[str(path)]
            if text is None:
                raise OSError("no file")
            return text

        for target, name, value in (
            (runner.Path, "read_text", read_text),
            (runner.os, "statvfs", lambda _p: self.disk),
            (runner.paths, "CACHE", self.cache),
            (runner, "MIN_MEM_MB", 3500),
            (runner, "MIN_SWAP_MB", 2048),
            (runner, "MAX_PSI", 10.0),
            (runner, "MIN_DISK_GB", 1.5),
        ):
            patch = mock.patch.object(target, name, value)
            patch.start()
            test.addCleanup(patch.stop)


class Guard(unittest.TestCase):
    def test_a_computer_with_free_resources_gives_no_reason(self):
        pc = Computer(self)
        self.assertEqual(runner.guard_reason(), "")
        # The cache folder is new after the first call. The second call finds it.
        self.assertTrue(pc.cache.is_dir())
        self.assertEqual(runner.guard_reason(), "")

    def test_low_memory(self):
        Computer(self, mem=meminfo(available_mb=1000))
        self.assertEqual(
            runner.guard_reason(), "available memory 1000 MB (limit 3500 MB)"
        )

    def test_memory_at_the_limit_is_sufficient(self):
        Computer(self, mem=meminfo(available_mb=3500))
        self.assertEqual(runner.guard_reason(), "")
        Computer(self, mem=meminfo(available_mb=3499))
        self.assertIn("available memory 3499 MB", runner.guard_reason())

    def test_low_swap(self):
        Computer(self, mem=meminfo(swap_free_mb=500))
        self.assertEqual(runner.guard_reason(), "free swap 500 MB (limit 2048 MB)")

    def test_swap_at_the_limit_is_sufficient(self):
        Computer(self, mem=meminfo(swap_free_mb=2048))
        self.assertEqual(runner.guard_reason(), "")

    def test_a_small_swap_file_that_is_free_is_sufficient(self):
        # A swap file of 2 GiB gives 2047 MB here.
        Computer(self, mem=meminfo(swap_total_mb=2047, swap_free_mb=2047))
        self.assertEqual(runner.guard_reason(), "")
        Computer(self, mem=meminfo(swap_total_mb=2047, swap_free_mb=1000))
        self.assertEqual(runner.guard_reason(), "free swap 1000 MB (limit 1023 MB)")

    def test_a_computer_with_no_swap_has_no_swap_limit(self):
        Computer(self, mem=meminfo(swap_total_mb=0, swap_free_mb=0))
        self.assertEqual(runner.guard_reason(), "")

    def test_memory_pressure_comes_from_the_first_line(self):
        high = "some avg10=50.50 avg60=1.00 avg300=2.00 total=1\nfull avg10=0.00 avg60=0.00 avg300=0.00 total=1\n"
        Computer(self, pressure=high)
        self.assertEqual(
            runner.guard_reason(), "memory pressure 50.5 percent (limit 10.0)"
        )

    def test_pressure_at_the_limit_is_permitted(self):
        Computer(
            self,
            pressure=PRESSURE_LOW.replace(
                "avg10=0.00 avg60=1.00", "avg10=10.00 avg60=1.00"
            ),
        )
        self.assertEqual(runner.guard_reason(), "")

    def test_a_computer_with_no_pressure_file_has_no_pressure_limit(self):
        Computer(self, pressure=None)
        self.assertEqual(runner.guard_reason(), "")

    def test_low_disk_space(self):
        Computer(self, blocks=100, block_size=4096)
        self.assertEqual(runner.guard_reason(), "free disk space 0.0 GB (limit 1.5 GB)")

    def test_disk_space_at_the_limit_is_sufficient(self):
        Computer(self, blocks=1_500_000, block_size=1000)
        self.assertEqual(runner.guard_reason(), "")
        Computer(self, blocks=1_499_000, block_size=1000)
        self.assertEqual(runner.guard_reason(), "free disk space 1.5 GB (limit 1.5 GB)")


class Experiment(unittest.TestCase):
    """A folder for the log of an experiment, a clock and a record of each sleep."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.exp = Path(tmp.name)
        self.clock = 1000.0
        self.sleeps = []
        self.step = 0.0
        for name, value in (("time", lambda: self.clock), ("sleep", self.sleep)):
            patch = mock.patch.object(runner.time, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        old = dict(runner._plan)
        self.addCleanup(runner._plan.update, old)
        runner._plan.update({"five_hour": None, "seven_day": None, "reset_5h": None})

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.clock += self.step

    def quiet(self, function, *args):
        with contextlib.redirect_stdout(io.StringIO()):
            return function(*args)

    def log_texts(self) -> list:
        f = self.exp / "log.txt"
        return [line[20:] for line in f.read_text().splitlines()] if f.is_file() else []


class WaitForComputer(Experiment):
    def wait(self, busy_loops: int, step: float) -> list:
        """Wait while the computer is busy for some loops. Give the log lines."""
        reasons = iter(["busy"] * busy_loops + [""])
        self.step = step
        with mock.patch.object(runner, "guard_reason", lambda: next(reasons)):
            self.quiet(runner.wait_for_computer, self.exp)
        return self.log_texts()

    def test_the_job_waits_until_the_computer_is_free(self):
        # The clock moves 300 seconds in each loop. The fourth loop is 900 seconds
        # after the first log line, thus it writes the second line.
        self.assertEqual(self.wait(4, 300.0), ["wait: busy", "wait: busy"])
        self.assertEqual(self.sleeps, [30, 30, 30, 30])

    def test_600_seconds_after_a_log_line_are_too_early_for_the_next_line(self):
        self.assertEqual(self.wait(3, 300.0), ["wait: busy"])

    def test_the_next_log_line_comes_after_more_than_600_seconds(self):
        self.assertEqual(self.wait(2, 600.5), ["wait: busy", "wait: busy"])

    def test_a_free_computer_gives_no_wait(self):
        with mock.patch.object(runner, "guard_reason", lambda: ""):
            self.quiet(runner.wait_for_computer, self.exp)
        self.assertEqual((self.sleeps, self.log_texts()), ([], []))


class PlanGuard(Experiment):
    def setUp(self):
        super().setUp()
        for name, value in (("STOP_7D", 0.80), ("PAUSE_5H", 0.75)):
            patch = mock.patch.object(runner, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def test_no_numbers_and_low_numbers_give_no_wait(self):
        self.quiet(runner.plan_guard, self.exp)
        runner._plan.update({"five_hour": 0.5, "seven_day": 0.5})
        self.quiet(runner.plan_guard, self.exp)
        self.assertEqual((self.sleeps, self.log_texts()), ([], []))

    def test_the_job_stops_at_the_weekly_limit(self):
        runner._plan.update({"seven_day": 0.80})
        with self.assertRaises(runner.StopJob) as stop:
            self.quiet(runner.plan_guard, self.exp)
        self.assertEqual(
            str(stop.exception),
            "the weekly plan usage is 80% (limit 80%). The job stops. Start it again later: it continues.",
        )
        runner._plan.update({"seven_day": 0.79})
        self.quiet(runner.plan_guard, self.exp)

    def test_the_job_waits_30_minutes_if_the_reset_time_is_not_known(self):
        runner._plan.update({"five_hour": 0.75})
        self.quiet(runner.plan_guard, self.exp)
        self.assertEqual(self.sleeps, [1860.0])
        self.assertEqual(
            self.log_texts(),
            ["pause: the 5 hour plan usage is 75% (limit 75%). Wait 31 minutes."],
        )
        # The number is old after the wait. The next session gives a new number.
        self.assertIsNone(runner._plan["five_hour"])

    def test_a_number_below_the_5_hour_limit_gives_no_wait(self):
        runner._plan.update({"five_hour": 0.74})
        self.quiet(runner.plan_guard, self.exp)
        self.assertEqual(self.sleeps, [])

    def test_the_job_waits_until_one_minute_after_the_reset(self):
        runner._plan.update({"five_hour": 0.9, "reset_5h": self.clock + 600})
        self.quiet(runner.plan_guard, self.exp)
        self.assertEqual(self.sleeps, [660.0])

    def test_a_reset_time_that_is_not_in_the_future_counts_as_not_known(self):
        for reset in (self.clock, self.clock - 100):
            self.sleeps.clear()
            runner._plan.update({"five_hour": 0.9, "reset_5h": reset})
            self.quiet(runner.plan_guard, self.exp)
            self.assertEqual(self.sleeps, [1860.0])

    def test_the_wait_is_5_hours_at_most(self):
        runner._plan.update({"five_hour": 0.9, "reset_5h": self.clock + 36000})
        self.quiet(runner.plan_guard, self.exp)
        self.assertEqual(self.sleeps, [18000])


class NotePlan(Experiment):
    def test_a_session_with_numbers_sets_them(self):
        runner._note_plan({"five_hour": 0.3, "reset_5h": 123, "seven_day": 0.6})
        self.assertEqual(
            runner._plan, {"five_hour": 0.3, "seven_day": 0.6, "reset_5h": 123}
        )

    def test_a_session_with_no_numbers_changes_nothing(self):
        runner._plan.update({"five_hour": 0.3, "seven_day": 0.6, "reset_5h": 123})
        runner._note_plan({})
        runner._note_plan({"five_hour": None, "seven_day": None})
        self.assertEqual(
            runner._plan, {"five_hour": 0.3, "seven_day": 0.6, "reset_5h": 123}
        )


def metrics(ended="success", calls=3, ok=True, final="Done.") -> dict:
    return {
        "ended": ended,
        "calls": calls,
        "ok": ok,
        "final": final,
        "service_text": final or "",
    }


class InfraError(unittest.TestCase):
    res = types.MappingProxyType({"timed_out": False, "rc": 3})

    def test_a_session_with_no_result(self):
        m = metrics(ended="no_result")
        self.assertEqual(
            runner.is_infra_error(m, {"timed_out": True, "rc": -9}),
            "timeout with no result",
        )
        self.assertEqual(runner.is_infra_error(m, self.res), "no result (exit code 3)")

    def test_a_session_with_no_model_call(self):
        self.assertEqual(
            runner.is_infra_error(metrics(calls=0, final="Not logged in"), self.res),
            "no model call: Not logged in",
        )
        self.assertEqual(
            runner.is_infra_error(metrics(calls=0, final=None), self.res),
            "no model call: ",
        )
        self.assertEqual(runner.is_infra_error(metrics(calls=1), self.res), "")

    def test_an_error_text_of_the_service(self):
        m = metrics(
            ended="error_during_execution", ok=False, final="API Error: Overloaded"
        )
        self.assertEqual(
            runner.is_infra_error(m, self.res), "API problem: api error: overloaded"
        )

    def test_a_failed_task_is_not_a_problem_of_the_service(self):
        m = metrics(ended="error_during_execution", ok=False, final="The tests fail.")
        self.assertEqual(runner.is_infra_error(m, self.res), "")
        m = metrics(ended="error_during_execution", ok=False, final=None)
        self.assertEqual(runner.is_infra_error(m, self.res), "")

    def test_a_good_session_that_writes_about_a_limit(self):
        m = metrics(final="The rate limit of this API is 5 calls.")
        self.assertEqual(runner.is_infra_error(m, self.res), "")

    def test_the_turn_limit_is_a_result_of_the_task(self):
        m = metrics(
            ended="error_max_turns", ok=False, final="I hit the usage limit text."
        )
        self.assertEqual(runner.is_infra_error(m, self.res), "")


class Compact(unittest.TestCase):
    def test_the_short_form_of_the_metrics(self):
        tools = [
            {"name": "Bash", "input": {"command": "ls " + "x" * 500}},
            {"name": "Bash", "input": {"command": "pwd"}},
            {"name": "Read", "input": {"file_path": "/tmp/a"}},
        ]
        m = {"final": "y" * 7000, "tools": tools, "texts": ["a"], "turns": 4}
        out = runner.compact(m)
        self.assertEqual(out["tool_names"], {"Bash": 2, "Read": 1})
        self.assertEqual(len(out["final"]), 6000)
        self.assertEqual(out["turns"], 4)
        self.assertNotIn("tools", out)
        self.assertNotIn("texts", out)
        self.assertEqual([len(c) for c in out["commands"]], [400, 3])

    def test_a_short_last_message_stays(self):
        out = runner.compact({"final": "done", "tools": [], "texts": []})
        self.assertEqual(
            (out["final"], out["tool_names"], out["commands"]), ("done", {}, [])
        )
        self.assertEqual(runner.compact({"final": None, "tools": []})["final"], "")

    def test_80_commands_at_most(self):
        tools = [{"name": "Bash", "input": {"command": f"echo {i}"}} for i in range(90)]
        out = runner.compact({"final": "", "tools": tools})
        self.assertEqual(len(out["commands"]), 80)
        self.assertEqual(out["commands"][79], "echo 79")


class Arguments(unittest.TestCase):
    def test_the_arguments_of_a_session(self):
        task = {"prompt": "Say hello.", "max_turns": 7}
        with mock.patch.object(runner.paths, "CLAUDE_BIN", "/x/claude"):
            argv = runner.session_argv(task, "sonnet")
            own = runner.session_argv({**task, "model": "opus"}, "sonnet")
        self.assertEqual(
            argv,
            [
                "/x/claude",
                "-p",
                "Say hello.",
                "--model",
                "sonnet",
                "--output-format",
                "stream-json",
                "--verbose",
                "--include-hook-events",
                "--max-turns",
                "7",
                "--permission-mode",
                "bypassPermissions",
            ],
        )
        self.assertEqual(own[4], "opus")


class Files(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.exp = Path(tmp.name)

    def write(self, name: str, data) -> Path:
        f = self.exp / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(data if isinstance(data, str) else json.dumps(data))
        return f

    def test_the_folder_of_an_experiment(self):
        with mock.patch.object(runner.paths, "DATA", Path("/data")):
            self.assertEqual(runner.exp_dir("base1"), Path("/data/exp/base1"))

    def test_a_valid_result(self):
        self.assertTrue(runner.has_valid_result(self.write("a.json", {"status": "ok"})))
        self.assertFalse(
            runner.has_valid_result(self.write("b.json", {"status": "infra"}))
        )
        self.assertFalse(runner.has_valid_result(self.write("c.json", "{not json")))
        self.assertFalse(runner.has_valid_result(self.exp / "absent.json"))

    def test_the_record_of_an_experiment(self):
        self.assertEqual(runner.load_meta(self.exp), {})
        self.write("meta.json", "{not json")
        self.assertEqual(runner.load_meta(self.exp), {})
        self.write("meta.json", {"stage": "2"})
        self.assertEqual(runner.load_meta(self.exp), {"stage": "2"})

    def test_the_planned_runs(self):
        self.assertEqual(runner.planned_runs(self.exp), set())
        starts = [
            {"tasks": ["t1", "t2"], "arms": {"live": {}, "new": {}}, "repeats": 2},
            {"tasks": ["t1"], "arms": {"live": {}}, "first_rep": 5},
            {"tasks": None, "arms": None, "repeats": 3},
        ]
        self.write("meta.json", {"invocations": starts})
        want = {
            (t, a, r) for t in ("t1", "t2") for a in ("live", "new") for r in (0, 1)
        }
        self.assertEqual(runner.planned_runs(self.exp), want | {("t1", "live", 5)})

    def test_the_results_come_in_the_order_of_their_files(self):
        self.write("results/t2/live/r0.json", {"task": "t2", "rep": 0})
        self.write("results/t1/new/r1.json", {"task": "t1", "rep": 1})
        self.write("results/t1/live/r0.json", {"task": "t1", "rep": 0})
        self.write("results/t1/live/r9.json", "{not json")
        self.write("results/t1/live/notes.json", {"task": "other"})
        got = [(r["task"], r["rep"]) for r in runner.load_results(self.exp)]
        self.assertEqual(got, [("t1", 0), ("t1", 1), ("t2", 0)])


if __name__ == "__main__":
    unittest.main()
