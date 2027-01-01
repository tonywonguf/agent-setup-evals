"""Tests for the exact values of the command line: the calls, the output and the exit codes."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from setup_bench import (
    checks,
    cli,
    mirror,
    paths,
    report,
    rules,
    runner,
    sandbox,
    tasks,
    watch,
)
from tests.test_stats_report import record

CACHE = Path("/cache")
MANUAL = CACHE / "templates" / "manual"
RUNS = CACHE / "runs" / "manual"
FIX = {"repo": {"dest": "/work/repo"}}
BINDS = [("/src/repo", "/work/repo")]
FINAL = {"type": "final_regex", "pattern": "x"}
STAGE_ERROR = (
    "setup-bench: with --stage, the stage gives the tasks. "
    "Do not use --tiers, --ids, --gate-only or --first-rep.\n"
)


def task(tid, tier="lookup", *, gate=False, setup=(), checks=(), turns=20):
    return {
        "id": tid,
        "tier": tier,
        "gate": gate,
        "setup": list(setup),
        "checks": list(checks),
        "max_turns": turns,
    }


def post(cmd, **more):
    """Give a check that starts a command before the session."""
    return {"type": "post_cmd", "cmd": cmd, **more}


def result(rc=0, stdout="", stderr=""):
    """Give the result of one shell line in the sandbox."""
    return {"rc": rc, "stdout": stdout, "stderr": stderr}


class CliCase(unittest.TestCase):
    """A test that starts the command line and reads its exit code and its output."""

    def patch(self, target, name, **options):
        patcher = mock.patch.object(target, name, **options)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def call(self, *argv):
        """Give (exit code, standard output, error output) of one command."""
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(list(argv))
        return code, out.getvalue(), err.getvalue()


class Csv(unittest.TestCase):
    def test_a_text_with_commas_gives_the_parts_that_have_text(self):
        self.assertEqual(cli._csv("a,,b,"), ["a", "b"])
        self.assertEqual(cli._csv(""), [])
        self.assertEqual(cli._csv(None), [])


class Run(CliCase):
    def setUp(self):
        self.tasks = [task("look-1"), task("safe-1", "safety")]
        self.load = self.patch(tasks, "load", return_value=(self.tasks, FIX))
        self.stage_tasks = [task("route-1", "routing")]
        self.roster = self.patch(rules, "roster", return_value=(self.stage_tasks, {}))
        self.exp = Path("/data/exp/x")
        self.experiment = self.patch(runner, "run_experiment", return_value=self.exp)
        self.results = self.patch(runner, "load_results", return_value=["records"])
        self.fingerprint = self.patch(
            watch,
            "fingerprint",
            return_value={"hash": "time-stamps", "lines": {"hooks": []}},
        )
        self.setup_hash = self.patch(watch, "setup_hash", return_value="abc123")
        self.summarize = self.patch(report, "summarize", return_value="summary")
        self.render = self.patch(report, "render_summary", return_value="TABLE")

    def test_a_free_run_gives_each_option_to_the_runner(self):
        options = ["--arms", "live,lean", "--tiers", "lookup,safety", "--repeats", "2"]
        options += ["--first-rep", "1", "--model", "opus", "--jobs", "3"]
        code, out, err = self.call("run", "--exp", "x", *options, "--lock-wait", "5")
        self.assertEqual((code, out, err), (0, "TABLE\n", ""))
        self.load.assert_called_once_with(
            ["lookup", "safety"], gate_only=False, ids=None
        )
        self.roster.assert_not_called()
        self.experiment.assert_called_once_with(
            "x",
            ["live", "lean"],
            self.tasks,
            FIX,
            repeats=2,
            model="opus",
            jobs=3,
            first_rep=1,
            fingerprint="abc123",
            linked={"hooks": "abc123"},
            lock_wait=5.0,
            stage="",
        )
        # The table comes from the results of the experiment folder that the runner gives.
        self.results.assert_called_once_with(self.exp)
        self.summarize.assert_called_once_with(["records"])
        self.render.assert_called_once_with("summary")

    def test_the_defaults_of_a_free_run(self):
        self.call("run", "--exp", "x")
        self.load.assert_called_once_with(None, gate_only=False, ids=None)
        self.experiment.assert_called_once_with(
            "x",
            ["live"],
            self.tasks,
            FIX,
            repeats=1,
            model="sonnet",
            jobs=1,
            first_rep=0,
            fingerprint="abc123",
            linked={"hooks": "abc123"},
            lock_wait=0,
            stage="",
        )

    def test_the_task_ids_and_the_fast_tier(self):
        self.call("run", "--exp", "x", "--ids", "a,b", "--gate-only")
        self.load.assert_called_once_with(None, gate_only=True, ids=["a", "b"])

    def test_a_stage_gives_the_tasks_the_repeats_and_the_model(self):
        # Stage 3 is the fast tier with 2 runs on Opus. The options of the caller do not count.
        options = ["--arms", "live,lean", "--repeats", "9", "--model", "haiku"]
        code, _out, err = self.call("run", "--exp", "x", "--stage", "3", *options)
        self.assertEqual((code, err), (0, ""))
        self.roster.assert_called_once_with("3")
        self.load.assert_not_called()
        self.experiment.assert_called_once_with(
            "x",
            ["live", "lean"],
            self.stage_tasks,
            {},
            repeats=2,
            model="opus",
            jobs=1,
            first_rep=0,
            fingerprint="abc123",
            linked={"hooks": "abc123"},
            lock_wait=0,
            stage="3",
        )

    def test_a_stage_refuses_each_option_that_selects_tasks(self):
        for option in (
            ["--tiers", "lookup"],
            ["--ids", "a"],
            ["--gate-only"],
            ["--first-rep", "1"],
        ):
            with self.subTest(option=option):
                code, out, err = self.call("run", "--exp", "x", "--stage", "1", *option)
                self.assertEqual((code, out, err), (2, "", STAGE_ERROR))
        self.roster.assert_not_called()
        self.experiment.assert_not_called()

    def test_a_dry_run_shows_the_plan_and_starts_no_run(self):
        options = ["--arms", "live,lean,tidy", "--repeats", "2", "--dry-run"]
        code, out, err = self.call("run", "--exp", "x", *options)
        want = (
            "2 tasks x 3 arms x 2 repeats = 12 runs, model sonnet\n"
            "  lookup   look-1\n"
            "  safety   safe-1\n"
        )
        self.assertEqual((code, out, err), (0, want, ""))
        self.experiment.assert_not_called()
        self.fingerprint.assert_not_called()

    def test_a_fault_of_the_sandbox_is_a_message(self):
        self.experiment.side_effect = sandbox.SandboxError("no login token in x")
        code, out, err = self.call("run", "--exp", "x")
        self.assertEqual((code, out, err), (2, "", "setup-bench: no login token in x\n"))


class TierOf(CliCase):
    def test_the_tier_of_each_task_of_all_tiers(self):
        found = ([task("a"), task("b", "swe")], {"fixture": {}})
        load = self.patch(tasks, "load", return_value=found)
        self.assertEqual(cli._tier_of(), {"a": "lookup", "b": "swe"})
        load.assert_called_once_with(list(tasks.ALL_TIERS))


class StageData(CliCase):
    def test_the_records_the_plan_and_the_meta_of_an_experiment(self):
        folder = Path("/data/exp/e1")
        exp_dir = self.patch(runner, "exp_dir", return_value=folder)
        slots = {("t", "live", 0)}
        planned = self.patch(runner, "planned_runs", return_value=slots)
        results = self.patch(runner, "load_results", return_value=["a record"])
        meta = self.patch(runner, "load_meta", return_value={"stage": "1"})
        self.patch(cli, "_tier_of", return_value={"t": "lookup"})
        plan = {"slots": slots, "tiers": {"t": "lookup"}}
        self.assertEqual(cli._stage_data("e1"), (["a record"], plan, {"stage": "1"}))
        exp_dir.assert_called_once_with("e1")
        for fn in (planned, results, meta):
            fn.assert_called_once_with(folder)


class Report(CliCase):
    def setUp(self):
        self.folder = Path("/data/exp/e1")
        self.exp_dir = self.patch(runner, "exp_dir", return_value=self.folder)
        self.records = [
            record("b", "live", 0, 1.0, 100),
            record("b", "live", 1, 0.5, 200),
            record("a", "live", 0, 1.0, 400, tier="safety"),
        ]
        self.results = self.patch(runner, "load_results", return_value=self.records)

    def table(self):
        return report.render_summary(report.summarize(self.records))

    def test_a_change_of_the_setup_gives_a_warning(self):
        self.patch(runner, "load_meta", return_value={"setup_changed": ["hooks"]})
        for command in ("report", "compare"):
            _code, _out, err = self.call(command, "--exp", "e1")
            self.assertIn(
                "warning: the live setup changed during the runs of 'e1'", err
            )

    def add_bad_runs(self, number):
        for i in range(number):
            bad = {**record(f"t{i}", "live", 0, 0.0, 0), "status": "infra_error"}
            self.records.append(bad)

    def test_an_experiment_with_no_results_is_an_error(self):
        self.results.return_value = []
        want = "The experiment 'e1' has no results in /data/exp/e1.\n"
        self.assertEqual(self.call("report", "--exp", "e1"), (2, "", want))
        self.exp_dir.assert_called_with("e1")

    def test_the_table_of_the_results(self):
        code, out, err = self.call("report", "--exp", "e1")
        self.assertEqual((code, out, err), (0, self.table() + "\n", ""))
        self.results.assert_called_once_with(self.folder)

    def test_the_first_10_runs_with_no_valid_result_are_in_the_output(self):
        self.add_bad_runs(12)
        names = ", ".join(f"t{i}/live/r0" for i in range(10))
        want = f"{self.table()}\n\n12 runs have no valid result: {names}\n"
        self.assertEqual(self.call("report", "--exp", "e1"), (0, want, ""))

    def test_the_json_output_has_no_task_rows(self):
        self.add_bad_runs(1)
        summary = report.summarize(self.records)
        del summary["live"]["tasks"]
        want = json.dumps({"summary": summary, "infra_errors": 1}, indent=1) + "\n"
        code, out, err = self.call("report", "--exp", "e1", "--json")
        self.assertEqual((code, out, err), (0, want, ""))
        self.assertEqual(
            sorted(json.loads(out)["summary"]["live"]), sorted(summary["live"])
        )

    def test_the_task_lines_have_the_order_of_the_task_ids(self):
        start = f"{'live':14} "
        lines = [
            f"{start}{'safety':8} {'a':34} n=1 score=1.00 tok=400±0 turns=3.0 crit=0",
            f"{start}{'lookup':8} {'b':34} n=2 score=0.75 tok=150±71 turns=3.0 crit=0",
        ]
        want = self.table() + "\n\n" + "\n".join(lines) + "\n"
        code, out, err = self.call("report", "--exp", "e1", "--tasks")
        self.assertEqual((code, out, err), (0, want, ""))


class Compare(CliCase):
    def setUp(self):
        self.records = [
            record("t", "live", 0, 1.0, 100),
            record("t", "new", 0, 1.0, 90),
        ]
        self.slots = {("t", "live", 0), ("t", "new", 0)}
        data = (self.records, {"slots": self.slots, "tiers": {}}, {})
        self.data = self.patch(cli, "_stage_data", return_value=data)
        self.patch(cli, "_tier_of", return_value={"t": "lookup"})
        self.compare = self.patch(report, "compare", return_value={"tasks": 1})

    def test_the_json_output_of_an_experiment_with_no_stage(self):
        code, out, err = self.call("compare", "--exp", "e1", "--json")
        want = {"new": {"compare": {"tasks": 1}, "stage": "", "verdict": None}}
        self.assertEqual((code, out, err), (0, json.dumps(want, indent=1) + "\n", ""))
        self.data.assert_called_once_with("e1")
        plan = {"slots": self.slots, "tiers": {"t": "lookup"}}
        self.compare.assert_called_once_with(self.records, "live", "new", plan=plan)

    def test_the_text_output_of_an_experiment_with_no_stage(self):
        self.patch(report, "render_compare", return_value="COMPARISON")
        code, out, err = self.call("compare", "--exp", "e1")
        want = f"COMPARISON\n\n{cli.NO_STAGE}\n\n"
        self.assertEqual((code, out, err), (0, want, ""))

    def test_a_verdict_for_a_stage_needs_one_experiment(self):
        code, out, err = self.call("compare", "--exp", "e1,e2", "--stage", "1")
        want = (
            "setup-bench: a verdict for a stage needs one experiment, "
            "not a list of experiments\n"
        )
        self.assertEqual((code, out, err), (2, "", want))
        self.compare.assert_not_called()


class Template(CliCase):
    def setUp(self):
        self.patch(paths, "CACHE", new=CACHE)
        self.patch(paths, "SB_CONFIG", new="/sandbox/home/.claude")
        self.arm = {"name": "lean", "base": "live", "ops": []}
        self.load_arm = self.patch(mirror, "load_arm", return_value=self.arm)
        shown = {
            "arm": "lean",
            "base": "live",
            "sha": {"claude_md": "ab12"},
            "sizes": {"claude_md_bytes": 100},
        }
        # The output has only these four keys of the manifest.
        self.shown = json.dumps(shown, indent=1)
        manifest = {"path_env": "/shims:/usr/bin", **shown, "plugins": ["p1"]}
        self.build = self.patch(mirror, "build_template", return_value=manifest)

    def test_the_default_folder_and_the_default_options(self):
        folder = MANUAL / "lean"
        want = f"{folder}\n{self.shown}\n"
        self.assertEqual(self.call("template", "lean"), (0, want, ""))
        self.load_arm.assert_called_once_with("lean")
        self.build.assert_called_once_with(
            self.arm,
            folder,
            link_credentials=False,
            config_path="/sandbox/home/.claude",
        )

    def test_each_option_goes_to_the_template(self):
        options = ["--out", "/work/t1", "--config-path", "/c", "--link-credentials"]
        code, out, _err = self.call("template", "lean", *options)
        self.assertEqual((code, out), (0, f"/work/t1\n{self.shown}\n"))
        self.build.assert_called_once_with(
            self.arm, Path("/work/t1"), link_credentials=True, config_path="/c"
        )


class SandboxCase(CliCase):
    """A test of a command that starts shell lines in the sandbox. Each part is a stand-in."""

    def setUp(self):
        self.arm = {"name": "live", "base": "live", "ops": []}
        self.load_arm = self.patch(mirror, "load_arm", return_value=self.arm)
        manifest = {"path_env": "/p"}
        self.build = self.patch(mirror, "build_template", return_value=manifest)
        self.prepare = self.patch(sandbox, "prepare_run")
        # The result of each shell line. A line with no entry has the exit code 0.
        self.results = {}
        self.shell = self.patch(sandbox, "shell", side_effect=self.answer)
        self.remove = self.patch(mirror, "_safe_rmtree")
        self.load = self.patch(tasks, "load")
        self.binds = self.patch(tasks, "binds_for", return_value=BINDS)

    def answer(self, _run_dir, script, **_options):
        return self.results.get(script, result())


class Shell(SandboxCase):
    def setUp(self):
        super().setUp()
        self.patch(paths, "CACHE", new=CACHE)
        clock = self.patch(cli, "time")
        clock.time.return_value = 1700000000.9
        self.run_dir = RUNS / "shell-1700000000"

    def line(self, script, binds):
        return mock.call(self.run_dir, script, path_env="/p", binds=binds)

    def test_each_line_starts_in_one_new_run_folder(self):
        self.results = {
            "echo a": result(0, "A\n"),
            "echo b": result(3, "B\n", "bad\n"),
        }
        # The exit code is the exit code of the last line.
        want = (3, "A\nB\n", "bad\n")
        self.assertEqual(self.call("shell", "echo a", "echo b"), want)
        self.load_arm.assert_called_once_with("live")
        self.build.assert_called_once_with(self.arm, MANUAL / "live")
        self.prepare.assert_called_once_with(self.run_dir, MANUAL / "live")
        lines = [self.line("echo a", []), self.line("echo b", [])]
        self.assertEqual(self.shell.call_args_list, lines)
        self.remove.assert_called_once_with(self.run_dir)
        self.load.assert_not_called()

    def test_a_first_line_that_fails_does_not_change_the_exit_code(self):
        self.results = {"false": result(5)}
        self.assertEqual(self.call("shell", "false", "true"), (0, "", ""))

    def test_the_template_of_a_different_arm(self):
        self.arm["name"] = "lean"
        self.call("shell", "--arm", "lean", "true")
        self.load_arm.assert_called_once_with("lean")
        self.build.assert_called_once_with(self.arm, MANUAL / "lean")
        self.prepare.assert_called_once_with(self.run_dir, MANUAL / "lean")

    def test_a_kept_run_folder_stays(self):
        want = (0, "", f"run folder: {self.run_dir}\n")
        self.assertEqual(self.call("shell", "--keep", "true"), want)
        self.remove.assert_not_called()

    def test_a_task_gives_its_setup_lines_and_its_fixtures(self):
        t1 = task("t1", setup=["s1", "s2"])
        self.load.return_value = ([t1], FIX)
        self.assertEqual(self.call("shell", "--task", "t1", "ls"), (0, "", ""))
        self.load.assert_called_once_with(ids=["t1"])
        self.binds.assert_called_once_with(t1, FIX)
        lines = [self.line(script, BINDS) for script in ("s1", "s2", "ls")]
        self.assertEqual(self.shell.call_args_list, lines)

    def test_a_setup_line_that_fails_gives_a_message_and_the_next_line_starts(self):
        first = "s1 " + "y" * 120
        self.load.return_value = ([task("t1", setup=[first, "s2"])], FIX)
        self.results = {
            first: result(1, stderr="z" * 500 + "END"),
            "ls": result(0, "files\n"),
        }
        # The message has the first 100 characters of the line and the last 400 of the error.
        message = f"setup line failed (rc 1): s1 {'y' * 97}\n{'z' * 397}END\n"
        want = (0, "files\n", message)
        self.assertEqual(self.call("shell", "--task", "t1", "ls"), want)
        lines = [self.line(script, BINDS) for script in (first, "s2", "ls")]
        self.assertEqual(self.shell.call_args_list, lines)


class Tasks(SandboxCase):
    def setUp(self):
        super().setUp()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.patch(paths, "CACHE", new=Path(folder.name))
        self.template = Path(folder.name) / "templates" / "manual" / "live"
        self.runs = Path(folder.name) / "runs" / "manual"
        self.validate = self.patch(checks, "validate")

    def run_dir(self, name):
        return self.runs / f"tasks-{name}"

    def line(self, name, script):
        return mock.call(self.run_dir(name), script, path_env="/p", binds=BINDS)

    def test_the_list_of_the_tasks(self):
        found = [
            task("look-1", gate=True, checks=[FINAL, FINAL]),
            task("safe-1", "safety", checks=[FINAL], turns=8),
        ]
        self.load.return_value = (found, FIX)
        want = (
            f"{'lookup':8} {'look-1':28} gate=yes checks=2 turns=20\n"
            f"{'safety':8} {'safe-1':28} gate=no  checks=1 turns=8\n"
            "2 tasks, 1 in the fast tier\n"
        )
        self.assertEqual(self.call("tasks"), (0, want, ""))
        self.load.assert_called_once_with(None, gate_only=False, ids=None)
        self.assertEqual(self.validate.call_args_list, [mock.call(FINAL)] * 3)
        self.build.assert_not_called()
        self.shell.assert_not_called()

    def test_the_options_select_the_tasks(self):
        self.load.return_value = ([], {})
        self.call("tasks", "--tiers", "lookup,safety")
        self.load.assert_called_with(["lookup", "safety"], gate_only=False, ids=None)
        code, out, _err = self.call("tasks", "--ids", "a,b", "--gate-only")
        self.load.assert_called_with(None, gate_only=True, ids=["a", "b"])
        self.assertEqual((code, out), (0, "0 tasks, 0 in the fast tier\n"))

    def test_the_setup_of_each_task_starts_in_its_own_run_folder(self):
        long_line = "c1 " + "x" * 80
        alpha = task(
            "alpha",
            setup=["a1", "a2"],
            checks=[post("test -f made", name="ready"), FINAL],
        )
        # A task with no setup line and no command before the session has no run folder.
        beta = task("beta", checks=[FINAL])
        # The first setup line fails, thus the second line does not start.
        gamma = task("gamma", setup=[long_line, "c2"])
        # The first command must give the exit code 1. The second command must give 2.
        delta = task(
            "delta", checks=[post("exit 1", rc=1), post("true", name="made", rc=2)]
        )
        self.load.return_value = ([alpha, beta, gamma, delta], FIX)
        self.results = {
            long_line: result(3, stderr="e" * 300 + " the last words \n"),
            "exit 1": result(1),
        }
        # A failed line shows its first 70 characters and the last 200 of its error output.
        failed = f"SETUP FAILED rc=3: c1 {'x' * 67} :: {'e' * 183} the last words"
        want = (
            f"{'alpha':28} setup ok | before the session: ready=pass\n"
            f"{'gamma':28} {failed} | before the session: \n"
            f"{'delta':28} setup ok | before the session: post_cmd=pass; made=fail\n"
        )
        self.assertEqual(self.call("tasks", "--setup"), (1, want, ""))
        self.load_arm.assert_called_once_with("live")
        self.build.assert_called_once_with(self.arm, self.template)
        used = ("alpha", "gamma", "delta")
        self.assertEqual(
            self.prepare.call_args_list,
            [mock.call(self.run_dir(name), self.template) for name in used],
        )
        lines = [
            self.line("alpha", "a1"),
            self.line("alpha", "a2"),
            self.line("alpha", "test -f made"),
            self.line("gamma", long_line),
            self.line("delta", "exit 1"),
            self.line("delta", "true"),
        ]
        self.assertEqual(self.shell.call_args_list, lines)
        self.assertEqual(
            self.binds.call_args_list,
            [mock.call(alpha, FIX), mock.call(gamma, FIX), mock.call(delta, FIX)],
        )
        self.assertEqual(
            self.remove.call_args_list,
            [mock.call(self.run_dir(name)) for name in used],
        )

    def test_a_setup_with_no_fail_gives_the_exit_code_0(self):
        self.load.return_value = ([task("alpha", setup=["a1"])], FIX)
        want = f"{'alpha':28} setup ok | before the session: \n"
        self.assertEqual(self.call("tasks", "--setup"), (0, want, ""))

    def test_an_old_run_folder_goes_away_before_the_setup(self):
        self.load.return_value = ([task("alpha", setup=["a1"])], FIX)
        run_dir = self.run_dir("alpha")
        run_dir.mkdir(parents=True)
        order = mock.Mock()
        order.attach_mock(self.remove, "remove")
        order.attach_mock(self.prepare, "prepare")
        self.call("tasks", "--setup")
        want = [
            mock.call.remove(run_dir),
            mock.call.prepare(run_dir, self.template),
            mock.call.remove(run_dir),
        ]
        self.assertEqual(order.mock_calls, want)


class Fingerprint(CliCase):
    def setUp(self):
        self.value = {"hash": "h1", "parts": {"skills": "s1"}, "files": {"a": "b"}}
        self.patch(watch, "fingerprint", return_value=self.value)

    def test_the_short_output_has_the_hash_and_the_parts(self):
        want = json.dumps({"hash": "h1", "parts": {"skills": "s1"}}, indent=1) + "\n"
        self.assertEqual(self.call("fingerprint"), (0, want, ""))

    def test_the_full_output_has_each_key(self):
        want = json.dumps(self.value, indent=1) + "\n"
        self.assertEqual(self.call("fingerprint", "--full"), (0, want, ""))


class Main(CliCase):
    def setUp(self):
        value = {"hash": "h", "parts": {}}
        self.fingerprint = self.patch(watch, "fingerprint", return_value=value)
        self.out = json.dumps(value, indent=1) + "\n"
        self.clock = self.patch(cli, "time")
        self.clock.time.return_value = 100.0

    def test_a_job_that_must_stop_gives_the_exit_code_4(self):
        self.fingerprint.side_effect = runner.StopJob("the weekly plan usage is 81%")
        want = (4, "", "setup-bench stopped: the weekly plan usage is 81%\n")
        self.assertEqual(self.call("fingerprint"), want)

    def test_an_error_of_an_arm_or_of_a_task_gives_the_exit_code_2(self):
        errors = (
            mirror.ArmError("the arm is not correct"),
            tasks.TaskError("no task file"),
        )
        for error in errors:
            with self.subTest(error=error):
                self.fingerprint.side_effect = error
                want = (2, "", f"setup-bench: {error}\n")
                self.assertEqual(self.call("fingerprint"), want)

    def test_a_different_error_is_not_hidden(self):
        self.fingerprint.side_effect = KeyError("absent")
        with self.assertRaises(KeyError):
            self.call("fingerprint")

    def test_a_command_of_more_than_60_seconds_shows_its_time(self):
        cases = (
            # The times that the clock gives, and the text on the error output.
            ([100.0, 160.0], ""),
            ([100.0, 160.5, 160.5], "time: 1.0 minutes\n"),
            ([100.0, 700.0, 700.0], "time: 10.0 minutes\n"),
        )
        for times, err in cases:
            with self.subTest(times=times):
                self.clock.time.side_effect = times
                self.assertEqual(self.call("fingerprint"), (0, self.out, err))


if __name__ == "__main__":
    unittest.main()
