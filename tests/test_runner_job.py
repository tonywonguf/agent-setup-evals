"""Component tests of a job (runner.run_experiment): the lock, the list of the runs, the
workers and the record of each start.

No session starts. A stand-in takes the place of the function that does one run.
"""

import contextlib
import fcntl
import io
import json
import os
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from setup_bench import runner, tasks, watch
from tests.test_gate import full_disk
from tests.test_runner import Experiment

BUSY = "a different setup-bench job operates at this time. Start this job again later."


def task(task_id: str, **fields) -> dict:
    return {**tasks.DEFAULTS, "id": task_id, "tier": "lookup", **fields}


class Harness:
    """A stand-in for the swe module."""

    def __init__(self):
        self.locks = 0

    def take_lock(self):
        self.locks += 1


class JobCase(Experiment):
    def setUp(self):
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.data = root / "data"
        self.cache = root / "cache"
        self.exp = self.data / "exp" / "e1"
        self.calls: list = []
        self.args: list = []
        # The templates that a job made, and the identity of an arm that a test changed.
        self.built: list = []
        self.identity: dict = {}
        # The base of an arm, if it is not the live setup.
        self.base: dict = {}
        self.version = "2.1.0 (Claude Code)"
        # The error that a run gives: for one run (task, arm, repeat) or for all runs ("all").
        self.errors: dict = {}
        # The time that a run takes, in seconds.
        self.slow = 0.0
        self.barrier = None
        self.held = None
        self.free_on_sleep = False
        self.harness = Harness()
        self.fixtures = {"repo": "/fixtures/repo"}
        for target, name, value in (
            (runner.paths, "DATA", self.data),
            (runner.paths, "CACHE", self.cache),
            (runner.mirror, "load_arm", lambda name: {"name": name}),
            (runner.mirror, "build_template", self.build_template),
            (runner, "run_one", self.run_one),
            (runner, "swe", self.harness),
            (runner, "claude_version", lambda: self.version),
            (runner, "bench_commit", lambda: "abc1234"),
            (runner.shutil, "which", lambda name: f"/usr/bin/{name}"),
        ):
            self.enterContext(mock.patch.object(target, name, value))

    def build_template(self, arm, tdir):
        self.built.append(arm["name"])
        manifest = {
            "base": self.base.get(arm["name"], "live"),
            "sha": f"sha-{arm['name']}",
            "sizes": {"claude_md": 10},
            "ops": ["op"],
            "identity": self.identity.get(arm["name"], "id-" + arm["name"]),
        }
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / "manifest.json").write_text(json.dumps(manifest))
        return manifest

    def run_one(self, exp, task, arm, tdir, manifest, rep, fixtures, model):
        key = (task["id"], arm, rep)
        self.calls.append(key)
        self.args.append((exp, tdir, manifest, fixtures, model))
        if self.barrier:
            self.barrier.wait()
        if self.slow:
            threading.Event().wait(self.slow)
        error = self.errors.get(key) or self.errors.get("all")
        if error:
            raise error
        f = exp / "results" / task["id"] / arm / f"r{rep}.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"status": "ok"}))

    def sleep(self, seconds):
        super().sleep(seconds)
        if self.free_on_sleep:
            fcntl.flock(self.held, fcntl.LOCK_UN)

    def job(self, arms=("live",), task_list=None, **options):
        """Do a job with no output on the screen. Give the experiment folder."""
        task_list = task_list or [task("t1")]
        with contextlib.redirect_stdout(io.StringIO()):
            return runner.run_experiment(
                "e1", list(arms), task_list, self.fixtures, **options
            )

    def hold_lock(self):
        """Take the lock of the jobs, as a different setup-bench job does."""
        self.data.mkdir(parents=True, exist_ok=True)
        self.held = (self.data / "run.lock").open("w")
        self.addCleanup(self.held.close)
        fcntl.flock(self.held, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def write_result(self, task_id, arm, rep, status):
        f = self.exp / "results" / task_id / arm / f"r{rep}.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"status": status}))


class Start(JobCase):
    def test_a_job_with_no_arm_is_an_error(self):
        with self.assertRaisesRegex(tasks.TaskError, "no arm"):
            self.job(arms=())

    def test_a_job_needs_bwrap_and_claude(self):
        for absent in ("bwrap", runner.paths.CLAUDE_BIN):
            which = mock.patch.object(
                runner.shutil, "which", lambda name, no=absent: None if name == no else name
            )
            with which, self.assertRaisesRegex(tasks.TaskError, f"'{absent}'"):
                self.job()
        self.assertEqual(self.calls, [])


class Runs(JobCase):
    def test_a_job_with_no_options_does_one_repeat_with_one_worker(self):
        exp = self.job()
        self.assertEqual(exp, self.exp)
        self.assertEqual(self.calls, [("t1", "live", 0)])
        self.assertEqual(
            self.log_texts(),
            [
                "start: 1 runs to do (1 tasks, arms live, 1 repeats, model sonnet, jobs 1)",
                "done",
            ],
        )

    def test_a_run_gets_the_template_of_its_arm_and_the_values_of_the_job(self):
        self.job(model="opus")
        template = self.cache / "templates" / "e1" / "live"
        manifest = {
            "base": "live",
            "sha": "sha-live",
            "sizes": {"claude_md": 10},
            "ops": ["op"],
            "identity": "id-live",
        }
        self.assertEqual(
            self.args, [(self.exp, template, manifest, self.fixtures, "opus")]
        )

    def test_the_arm_order_changes_with_each_task_and_each_repeat(self):
        # Thus a slow change of the computer or of the API has the same effect on each arm.
        self.job(("a", "b", "c"), [task("t1"), task("t2")], repeats=2)
        order = [
            ("t1", 0, "abc"),
            ("t2", 0, "bca"),
            ("t1", 1, "bca"),
            ("t2", 1, "cab"),
        ]
        self.assertEqual(
            self.calls, [(t, arm, rep) for t, rep, arms in order for arm in arms]
        )

    def test_a_job_can_start_at_a_later_repeat(self):
        self.job(("a", "b", "c"), repeats=2, first_rep=4)
        self.assertEqual(
            self.calls,
            [("t1", arm, 4) for arm in "bca"] + [("t1", arm, 5) for arm in "cab"],
        )

    def test_a_second_start_does_only_the_runs_with_no_valid_result(self):
        self.write_result("t1", "live", 0, "ok")
        self.write_result("t1", "x", 0, "infra_error")
        self.job(("live", "x"), [task("t1"), task("t2")])
        self.assertEqual(
            self.calls, [("t1", "x", 0), ("t2", "x", 0), ("t2", "live", 0)]
        )
        self.assertIn("start: 3 runs to do (2 tasks, ", self.log_texts()[0])

    def test_a_job_with_a_swe_task_uses_one_worker_and_the_lock_of_the_harness(self):
        self.job(("live", "x"), [task("s1", kind="swe")], jobs=3)
        self.assertEqual(self.harness.locks, 1)
        self.assertIn("model sonnet, jobs 1)", self.log_texts()[0])
        self.assertEqual(len(self.calls), 2)

    def test_a_job_with_no_swe_task_does_not_use_the_harness(self):
        self.job(jobs=3)
        self.assertEqual(self.harness.locks, 0)
        self.assertIn("model sonnet, jobs 3)", self.log_texts()[0])


class Meta(JobCase):
    def start(self, **options) -> dict:
        self.job(("live", "x"), [task("t1"), task("t2")], **options)
        return json.loads((self.exp / "meta.json").read_text())

    def test_the_record_of_each_start_goes_to_the_meta_file(self):
        meta = self.start(repeats=2, fingerprint="fp1", stage="s1")
        arm = {"base": "live", "sizes": {"claude_md": 10}, "ops": ["op"]}
        first = {
            "time": 1000,
            "model": "sonnet",
            "arms": {
                "live": {"sha": "sha-live", "identity": "id-live", **arm},
                "x": {"sha": "sha-x", "identity": "id-x", **arm},
            },
            "tasks": ["t1", "t2"],
            "repeats": 2,
            "first_rep": 0,
            "fingerprint": "fp1",
            "claude_version": "2.1.0 (Claude Code)",
            "bench_commit": "abc1234",
        }
        defs = {t: tasks.definition(task(t), {}) for t in ("t1", "t2")}
        self.assertEqual(
            meta,
            {
                "name": "e1",
                "created": 1000,
                "stage": "s1",
                "task_defs": defs,
                "invocations": [first],
            },
        )
        self.clock = 1500.4
        meta = self.start(repeats=1, first_rep=2, fingerprint="fp1", stage="s1")
        second = {**first, "time": 1500, "repeats": 1, "first_rep": 2}
        self.assertEqual(
            meta,
            {
                "name": "e1",
                "created": 1000,
                "stage": "s1",
                "task_defs": defs,
                "invocations": [first, second],
            },
        )

    def test_a_full_disk_keeps_the_old_meta_file(self):
        meta = self.start()
        with full_disk("meta.json"), self.assertRaises(OSError):
            self.start()
        self.assertEqual(json.loads((self.exp / "meta.json").read_text()), meta)

    def test_an_experiment_belongs_to_one_stage(self):
        self.start(stage="s1")
        self.calls.clear()
        for stage, text in (("s2", "s2"), ("", "none")):
            with (
                self.subTest(stage=stage),
                self.assertRaises(tasks.TaskError) as caught,
            ):
                self.start(stage=stage)
            self.assertEqual(
                str(caught.exception),
                f"the experiment 'e1' belongs to stage 's1', not to stage '{text}'. "
                "Use a new experiment name.",
            )
        self.assertEqual(self.calls, [])

    def test_an_experiment_with_no_stage_does_not_get_a_stage_later(self):
        self.start()
        with self.assertRaises(tasks.TaskError) as caught:
            self.start(stage="s1")
        self.assertIn(
            "belongs to stage 'none', not to stage 's1'", str(caught.exception)
        )


class OneSetup(JobCase):
    """All the results of an experiment come from one setup (docs/RULES.md, valid data)."""

    def refused(self, text, arms=("live", "x"), **options):
        """Start the job again. It must stop with no run and no change of the meta file."""
        meta = (self.exp / "meta.json").read_text()
        self.calls.clear()
        options = {"fingerprint": "fp1", "repeats": 2, **options}
        with self.assertRaises(tasks.TaskError) as caught:
            self.job(arms, **options)
        self.assertEqual(
            str(caught.exception),
            f"the experiment 'e1' cannot continue, because this is different from its first start: {text}. "
            "Its results are for the earlier setup. Use a new experiment name.",
        )
        self.assertEqual(self.calls, [])
        self.assertEqual((self.exp / "meta.json").read_text(), meta)

    def setUp(self):
        super().setUp()
        self.job(("live", "x"), fingerprint="fp1")

    def test_a_job_with_the_same_setup_continues(self):
        self.calls.clear()
        self.job(("live", "x"), fingerprint="fp1", repeats=2)
        self.assertEqual(self.calls, [("t1", "x", 1), ("t1", "live", 1)])

    def test_a_new_model_is_an_error(self):
        self.refused("the model", model="opus")

    def test_a_change_of_the_live_setup_is_an_error(self):
        self.refused("the live setup", fingerprint="fp2")

    def test_a_change_of_an_arm_is_an_error_that_names_the_arm(self):
        self.identity["x"] = "id-changed"
        self.refused("the arm 'x'")

    def test_the_error_names_each_part_that_changed(self):
        self.identity.update(live="1", x="2")
        self.refused(
            "the model, the live setup, the arm 'live', the arm 'x'",
            model="opus",
            fingerprint="fp2",
        )

    def test_a_change_of_a_task_is_an_error_that_names_the_task(self):
        edited = [task("t1", prompt="other"), task("t2")]
        self.refused("the task 't1'", task_list=edited)
        # A new task can join. An old meta file has no hashes of the tasks.
        self.job(("live", "x"), [task("t1"), task("t2")], fingerprint="fp1")
        meta = json.loads((self.exp / "meta.json").read_text())
        self.assertEqual(list(meta.pop("task_defs")), ["t1", "t2"])
        (self.exp / "meta.json").write_text(json.dumps(meta))
        self.job(("live", "x"), edited, fingerprint="fp1")

    def test_a_new_arm_can_join_an_experiment_with_the_same_setup(self):
        self.calls.clear()
        self.job(("live", "y"), fingerprint="fp1")
        self.assertEqual(self.calls, [("t1", "y", 0)])
        # The arm `y` came with the second start. The third start compares it also.
        self.identity["y"] = "id-changed"
        self.refused("the arm 'y'", arms=("y",))

    def test_an_old_experiment_that_has_no_identity_of_its_arms_does_not_continue(self):
        f = self.exp / "meta.json"
        meta = json.loads(f.read_text())
        for arm in meta["invocations"][0]["arms"].values():
            del arm["identity"]
        f.write_text(json.dumps(meta))
        self.refused("the arm 'live'", arms=("live",))

    def test_a_new_version_of_the_program_is_a_part_of_the_live_setup(self):
        # The fingerprint has the program. The gate gives the fingerprint of its start.
        self.version = "2.2.0"
        self.job(("live", "x"), fingerprint="fp1", repeats=2)

    def test_a_job_can_use_the_templates_of_its_first_part(self):
        # The gate does more runs of the setup that it measures, also after a change of
        # the live setup.
        self.identity["live"] = "id-changed"
        self.built.clear()
        self.calls.clear()
        self.job(fingerprint="fp1", first_rep=1, same_templates=True)
        self.assertEqual((self.built, self.calls), ([], [("t1", "live", 1)]))
        self.assertEqual(self.args[-1][2]["identity"], "id-live")
        # An arm with no template gets one.
        self.job(("y",), fingerprint="fp1", same_templates=True)
        self.assertEqual(self.built, ["y"])


class ChangeDuringTheJob(JobCase):
    def change(self, **options):
        """Do a job. At its end, the hooks of the setup have the hash `after`."""
        after = options.pop("after")
        with (
            mock.patch.object(watch, "fingerprint", lambda: {}),
            mock.patch.object(watch, "linked_parts", lambda _fp: {"hooks": after}),
        ):
            self.job(linked={"hooks": "before"}, **options)

    def test_a_change_of_the_setup_during_the_job_is_an_error(self):
        with self.assertRaisesRegex(
            tasks.TaskError, r"the live setup changed during .* \(hooks\)"
        ):
            self.change(after="other")
        self.assertEqual(self.calls, [("t1", "live", 0)])
        # The runs do not come from one setup, thus the experiment has no more use.
        with self.assertRaisesRegex(
            tasks.TaskError, r"the live setup changed during .* \(hooks\)"
        ):
            self.change(after="before")
        self.assertEqual(runner.load_meta(self.exp)["setup_changed"], ["hooks"])

    def test_a_job_that_stops_early_records_the_change(self):
        self.errors["all"] = runner.StopJob("the plan usage limit")
        with self.assertRaisesRegex(runner.StopJob, "the plan usage limit"):
            self.change(after="other")
        self.assertEqual(runner.load_meta(self.exp)["setup_changed"], ["hooks"])

    def test_a_change_while_the_job_waits_starts_no_run(self):
        self.hold_lock()
        self.free_on_sleep = True
        with self.assertRaisesRegex(runner.SetupChanged, "while the job waited"):
            self.change(after="other", lock_wait=100)
        self.assertEqual(self.calls, [])
        self.assertNotIn("setup_changed", runner.load_meta(self.exp))

    def test_the_same_setup_at_the_end_is_no_error(self):
        self.change(after="before")
        self.assertNotIn("setup_changed", runner.load_meta(self.exp))

    def test_a_vanilla_arm_has_no_part_of_the_setup(self):
        self.base["van"] = "vanilla"
        self.change(after="other", arms=("van",))


class Vanilla(JobCase):
    """A vanilla arm uses no part of the live setup."""

    def setUp(self):
        super().setUp()
        self.base["van"] = "vanilla"

    def test_a_change_of_the_live_setup_does_not_stop_an_experiment_of_vanilla(self):
        self.job(("van",), fingerprint="fp1")
        self.calls.clear()
        self.job(("van",), fingerprint="fp2", repeats=2)
        self.assertEqual(self.calls, [("t1", "van", 1)])
        # A live arm that joins gives the first fingerprint that counts.
        self.job(("van", "live"), fingerprint="fp3", repeats=2)
        with self.assertRaisesRegex(tasks.TaskError, "first start: the live setup"):
            self.job(("live",), fingerprint="fp1", repeats=3)
        self.job(("live",), fingerprint="fp3", repeats=3)
        self.job(("van",), fingerprint="fp4", repeats=3)

    def test_a_new_version_of_the_program_stops_an_experiment_of_vanilla(self):
        self.job(("van",), fingerprint="fp1")
        self.version = ""  # The program gave no answer.
        self.job(("van",), fingerprint="fp1", repeats=2)
        self.version = "2.2.0"
        with self.assertRaisesRegex(tasks.TaskError, "the version of Claude Code"):
            self.job(("van",), fingerprint="fp1", repeats=3)

    def test_an_old_start_with_no_version_is_not_a_change(self):
        self.version = ""
        self.job(("van",), fingerprint="fp1")
        self.version = "2.2.0"
        self.job(("van",), fingerprint="fp1", repeats=2)


class Lock(JobCase):
    def test_a_job_writes_its_process_and_its_name_into_the_lock_file(self):
        self.job()
        self.assertEqual((self.data / "run.lock").read_text(), f"{os.getpid()} e1\n")

    def test_a_second_job_stops_immediately_while_a_job_operates(self):
        self.hold_lock()
        with self.assertRaises(runner.StopJob) as caught:
            self.job()
        self.assertEqual(str(caught.exception), BUSY)
        self.assertEqual((self.calls, self.sleeps), ([], []))
        # The second job did not start, thus the experiment has no record of a start.
        self.assertFalse((self.exp / "meta.json").exists())

    def test_a_job_can_wait_for_the_lock_for_a_given_time(self):
        self.hold_lock()
        self.step = 20
        with self.assertRaises(runner.StopJob) as caught:
            self.job(lock_wait=40)
        self.assertEqual(str(caught.exception), BUSY)
        # The job looks at the lock at 0, 20 and 40 seconds.
        self.assertEqual(self.sleeps, [20, 20])
        self.assertEqual(self.calls, [])

    def test_a_job_starts_when_the_lock_becomes_free(self):
        self.hold_lock()
        self.step = 20
        self.free_on_sleep = True
        self.job(lock_wait=100)
        self.assertEqual(self.sleeps, [20])
        self.assertEqual(self.calls, [("t1", "live", 0)])

    def test_the_lock_is_free_after_a_job(self):
        self.job()
        self.hold_lock()

    def test_the_lock_is_free_after_a_job_that_stopped(self):
        self.errors["all"] = runner.StopJob("stop")
        with self.assertRaises(runner.StopJob):
            self.job()
        self.hold_lock()


class Versions(unittest.TestCase):
    """The version of Claude Code and the commit of the benchmark code in the record."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name).resolve()

    def program(self, script: str) -> str:
        f = self.dir / "claude"
        f.write_text(f"#!/bin/sh\n{script}\n")
        f.chmod(0o755)
        return str(f)

    def git(self, *args) -> str:
        env = {"PATH": os.environ["PATH"], "GIT_CONFIG_GLOBAL": "/dev/null"}
        identity = [
            "-c",
            "user.name=Bench User",
            "-c",
            "user.email=bench@example.invalid",
        ]
        done = subprocess.run(
            ["git", "-C", str(self.dir), *identity, *args],
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
        return done.stdout.strip()

    def no_program(self, *_args, **_options):
        raise FileNotFoundError("no such program")

    def too_slow(self, *args, **options):
        raise subprocess.TimeoutExpired(args[0], options["timeout"])

    def test_the_version_is_the_output_of_the_claude_program(self):
        program = self.program("echo '2.1.0 (Claude Code)'")
        with mock.patch.object(runner.paths, "CLAUDE_BIN", program):
            self.assertEqual(runner.claude_version(), "2.1.0 (Claude Code)")

    def test_a_claude_program_that_gives_no_answer_gives_an_empty_version(self):
        with mock.patch.object(runner.paths, "CLAUDE_BIN", str(self.dir / "absent")):
            self.assertEqual(runner.claude_version(), "")
        with mock.patch.object(runner.subprocess, "run", self.too_slow):
            self.assertEqual(runner.claude_version(), "")

    def test_a_claude_program_that_fails_gives_an_empty_version(self):
        # The output of a call that failed is not a version.
        program = self.program("echo 'not a version'; exit 3")
        with mock.patch.object(runner.paths, "CLAUDE_BIN", program):
            self.assertEqual(runner.claude_version(), "")

    def test_a_git_call_that_fails_gives_an_empty_commit(self):
        # The stand-in for git gets: -C REPO rev-parse --short HEAD, or -C REPO status
        # --porcelain. Only one of the two calls fails. The output of a call that failed is
        # not a commit.
        scripts = {
            "commit": 'if [ "$3" = rev-parse ]; then echo abc1234; exit 1; fi',
            "changes": 'echo abc1234; if [ "$3" = status ]; then exit 1; fi',
        }
        for name, script in scripts.items():
            tools = self.dir / name
            tools.mkdir()
            git = tools / "git"
            git.write_text(f"#!/bin/sh\n{script}\n")
            git.chmod(0o755)
            path = f"{tools}:{os.environ['PATH']}"
            with self.subTest(fails=name), mock.patch.dict(os.environ, {"PATH": path}):
                self.assertEqual(runner.bench_commit(), "")

    def test_the_commit_shows_if_the_code_has_changes(self):
        self.git("init", "-q")
        self.git("commit", "-q", "--allow-empty", "-m", "start")
        head = self.git("rev-parse", "--short", "HEAD")
        self.assertRegex(head, r"^[0-9a-f]{7,}$")
        with mock.patch.object(runner.paths, "REPO", self.dir):
            self.assertEqual(runner.bench_commit(), head)
            (self.dir / "new.txt").write_text("a change\n")
            self.assertEqual(runner.bench_commit(), head + "+changes")

    def test_a_folder_that_is_no_repository_gives_an_empty_commit(self):
        with mock.patch.object(runner.paths, "REPO", self.dir):
            self.assertEqual(runner.bench_commit(), "")

    def test_a_computer_with_no_git_program_gives_an_empty_commit(self):
        for fault in (self.no_program, self.too_slow):
            with mock.patch.object(runner.subprocess, "run", fault):
                self.assertEqual(runner.bench_commit(), "")


class Workers(JobCase):
    def test_a_job_with_two_workers_does_two_runs_at_the_same_time(self):
        # Each run waits for the other run. If the runs are not at the same time, the
        # barrier breaks after 5 seconds.
        self.barrier = threading.Barrier(2, timeout=5)
        self.job(("live", "x"), jobs=2)
        self.assertEqual(sorted(self.calls), [("t1", "live", 0), ("t1", "x", 0)])
        self.assertEqual(self.log_texts()[-1], "done")

    def test_a_stop_in_one_run_stops_the_job_after_the_runs_in_progress(self):
        self.barrier = threading.Barrier(2, timeout=5)
        self.errors[("t1", "live", 0)] = runner.StopJob("the plan usage limit")
        with self.assertRaises(runner.StopJob) as caught:
            self.job(("live", "x"), jobs=2)
        self.assertEqual(str(caught.exception), "the plan usage limit")
        # The other run was in progress, thus it has its result.
        self.assertTrue(runner.has_valid_result(self.exp / "results/t1/x/r0.json"))
        self.assertNotIn("done", self.log_texts())

    def test_a_stopped_job_with_two_workers_starts_no_more_runs(self):
        self.errors["all"] = runner.StopJob("stop")
        with self.assertRaises(runner.StopJob):
            self.job(("live", "x"), [task("t1"), task("t2"), task("t3")], jobs=2)
        # Each worker can have one run in progress at the time of the stop.
        self.assertIn(len(self.calls), (1, 2))

    def test_a_stopped_job_with_one_worker_starts_no_more_runs(self):
        # A run takes some time, as a session does. A pool of workers gives an error to the
        # job only after its worker started the next run. Thus a job with one worker must
        # do the runs in its own thread.
        self.slow = 0.3
        for error in (
            runner.StopJob("stop"),
            tasks.TaskError("task 't1': setup failed"),
        ):
            with self.subTest(error=error):
                self.calls.clear()
                self.errors["all"] = error
                with self.assertRaises(type(error)) as caught:
                    self.job(("live", "x"), [task("t1"), task("t2")])
                self.assertIs(caught.exception, error)
                self.assertEqual(self.calls, [("t1", "live", 0)])
                self.assertNotIn("done", self.log_texts())
