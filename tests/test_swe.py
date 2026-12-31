"""Component tests of the SWE-bench tier (setup_bench/swe.py).

The real harness starts containers, so these tests use a stand-in for its two modules
(tests/fake_harness). Each test gets its own copy of the stand-in in a temporary folder and
a new import of it.
"""

import ast
import importlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from setup_bench import broker, swe

FAKE = Path(__file__).with_name("fake_harness")
REPO = Path(swe.__file__).resolve().parent.parent
# The folders of the real harness, before a test changes them.
REAL_BENCH, REAL_HARNESS = swe.BENCH, swe.HARNESS
ROWS = [
    {
        "instance_id": "demo__demo-1",
        "repo": "demo/demo",
        "base_commit": "a" * 40,
        "image": "image-1",
        "problem_statement": "The function f gives a wrong result.",
    },
    {
        "instance_id": "demo__demo-2",
        "repo": "demo/demo",
        "base_commit": "b" * 40,
        "image": "image-2",
        "problem_statement": "The function g stops with an error.",
    },
]
TASK = {"id": "swe-demo-1", "kind": "swe", "instance": "demo__demo-1"}
LABEL = "sb-exp-live-r1"
CONTAINER = "bench-" + LABEL
PATCH = b"diff --git a/f.py b/f.py\n+fixed = True\n"
# The call that removes the container of a run.
REMOVED = ("podman", "rm", "-f", CONTAINER, False)
# A stand-in for the service script of the harness. It prints the text of the file service.txt.
SERVICE = """#!/usr/bin/env bash
cat "$(dirname "$0")/service.txt"
"""
# The names of the harness that swe.py uses.
USED = {
    "sh",
    "wait_for_room",
    "prepare",
    "podman",
    "base_prompt",
    "grade_checked",
    "setup_paths",
    "take_lock",
    "InfraError",
    "Workspace",
    "WORK",
    "PODMAN_ENV",
}
USED_MEMBERS = {"root", "container", "run"}


def outline(path: Path) -> dict:
    """Give the parameters of each used function of a Python file. No import occurs."""
    found = {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.FunctionDef) and node.name in USED:
            found[node.name] = [a.arg for a in node.args.args]
        elif isinstance(node, ast.ClassDef) and node.name in USED:
            members = set()
            for part in node.body:
                if isinstance(part, ast.FunctionDef):
                    members.add(part.name)
                elif isinstance(part, ast.AnnAssign):
                    members.add(part.target.id)
            found[node.name] = sorted(members & USED_MEMBERS)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in USED:
                    found[target.id] = "value"
    return found


class SweCase(unittest.TestCase):
    def tearDown(self):
        for item in self.brokers:
            item.close()

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="sb-swe-")).resolve()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.bench = self.tmp / "bench"
        self.arms = self.tmp / "harness"
        self.out = self.tmp / "data" / "swe"
        self.bench.mkdir()
        self.arms.mkdir()
        shutil.copy2(FAKE / "run_bench.py", self.bench)
        shutil.copy2(FAKE / "run_arms.py", self.arms)
        (self.bench / "dataset.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in ROWS)
        )
        (self.bench / "podman-service.sh").write_text(SERVICE)
        self.sock = self.tmp / "bench.sock"
        self.sock.write_text("")
        self.service(f"unix://{self.sock}\n")
        self.run_dir = self.tmp / "runs" / "r1"
        for name, value in (
            ("BENCH", self.bench),
            ("HARNESS", self.arms),
            ("OUT", self.out),
        ):
            self.enterContext(mock.patch.object(swe, name, value))
        # Each test gets an empty state of the module and a new import of the stand-in.
        self.enterContext(mock.patch.dict(swe._state, clear=True))
        self.brokers: list = []
        real = broker.Broker

        def make(enter, shell):
            self.brokers.append(real(enter, shell))
            return self.brokers[-1]

        self.enterContext(mock.patch.object(broker, "Broker", make))
        self.enterContext(mock.patch.dict(sys.modules))
        self.enterContext(mock.patch.object(sys, "path", list(sys.path)))
        sys.modules.pop("run_arms", None)
        sys.modules.pop("run_bench", None)
        importlib.invalidate_caches()

    def service(self, text):
        """Set the text that the service script of the stand-in prints."""
        (self.bench / "service.txt").write_text(text)

    def names(self, module):
        return [call[0] for call in module.CALLS]


class Harness(SweCase):
    def test_an_absent_file_of_the_harness_is_an_error_that_names_the_file(self):
        for need in (
            self.bench / "run_bench.py",
            self.bench / "dataset.jsonl",
            self.arms / "run_arms.py",
        ):
            with self.subTest(file=need.name):
                kept = need.read_text()
                need.unlink()
                with self.assertRaises(swe.SweError) as caught:
                    swe.harness()
                self.assertEqual(
                    str(caught.exception),
                    f"the SWE-bench harness file {need} does not exist. Set SETUP_BENCH_SWE_RUNNER "
                    "and SETUP_BENCH_SWE_HARNESS to the correct folders.",
                )
                need.write_text(kept)
        # No import occurred, and the data folder was not made.
        self.assertNotIn("run_bench", sys.modules)
        self.assertEqual(swe._state, {})
        self.assertFalse(self.out.exists())

    def test_the_harness_is_the_module_of_the_bench_folder(self):
        rb = swe.harness()
        self.assertEqual(Path(rb.__file__), self.bench / "run_bench.py")
        ra = sys.modules["run_arms"]
        self.assertEqual(Path(ra.__file__), self.arms / "run_arms.py")
        # The harness got the data folder of setup-bench, and the folder exists.
        self.assertEqual(ra.CALLS, [("setup_paths", self.out)])
        self.assertTrue(self.out.is_dir())
        self.assertEqual(rb.WORK, self.out / "work")

    def test_a_data_folder_from_an_earlier_job_is_not_an_error(self):
        self.out.mkdir(parents=True)
        (self.out / "kept.txt").write_text("a result of an earlier job\n")
        swe.harness()
        self.assertEqual(sys.modules["run_arms"].CALLS, [("setup_paths", self.out)])
        self.assertEqual(
            (self.out / "kept.txt").read_text(), "a result of an earlier job\n"
        )

    def test_the_harness_gets_the_data_folder_one_time(self):
        first = swe.harness()
        self.assertIs(swe.harness(), first)
        self.assertIs(swe.harness(), first)
        self.assertEqual(sys.modules["run_arms"].CALLS, [("setup_paths", self.out)])

    def test_the_folders_of_the_harness_go_first_in_the_module_path(self):
        # A different folder with a module of the same name must not win.
        other = self.tmp / "other"
        other.mkdir()
        (other / "run_bench.py").write_text("raise SystemExit(99)\n")
        sys.path.insert(0, str(other))
        rb = swe.harness()
        self.assertEqual(Path(rb.__file__), self.bench / "run_bench.py")
        self.assertEqual(sys.path[:3], [str(self.arms), str(self.bench), str(other)])

    def test_a_folder_that_is_in_the_module_path_is_not_added_again(self):
        sys.path.insert(0, str(self.bench))
        sys.path.insert(0, str(self.arms))
        swe.harness()
        self.assertEqual(sys.path.count(str(self.bench)), 1)
        self.assertEqual(sys.path.count(str(self.arms)), 1)

    def test_the_two_environment_names_of_the_error_text_set_the_folders(self):
        env = {
            **os.environ,
            "SETUP_BENCH_SWE_RUNNER": "/x/bench",
            "SETUP_BENCH_SWE_HARNESS": "/x/harness",
            "SETUP_BENCH_DATA": "/x/data",
        }
        code = "from setup_bench import swe; print(swe.BENCH, swe.HARNESS, swe.OUT)"
        done = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            cwd=REPO,
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        self.assertEqual(done.stdout, "/x/bench /x/harness /x/data/swe\n")


class Lock(SweCase):
    def test_the_lock_of_the_harness_is_taken_one_time(self):
        swe.take_lock()
        ra = sys.modules["run_arms"]
        self.assertEqual(ra.CALLS, [("setup_paths", self.out), ("take_lock", self.out)])
        self.assertEqual(swe._state["lock"], "lock 2")
        swe.take_lock()
        swe.take_lock()
        self.assertEqual(self.names(ra), ["setup_paths", "take_lock"])
        self.assertEqual(swe._state["lock"], "lock 2")


class Instance(SweCase):
    def test_an_instance_is_one_row_of_the_dataset(self):
        self.assertEqual(swe.instance("demo__demo-1"), ROWS[0])
        self.assertEqual(swe.instance("demo__demo-2"), ROWS[1])

    def test_the_dataset_is_read_one_time(self):
        swe.instance("demo__demo-1")
        (self.bench / "dataset.jsonl").write_text(
            json.dumps({**ROWS[0], "repo": "changed/changed"}) + "\n"
        )
        self.assertEqual(swe.instance("demo__demo-1"), ROWS[0])
        self.assertEqual(swe.instance("demo__demo-2"), ROWS[1])

    def test_an_unknown_instance_is_an_error_that_names_the_dataset(self):
        with self.assertRaises(swe.SweError) as caught:
            swe.instance("none__none-9")
        self.assertEqual(
            str(caught.exception),
            f"the dataset {self.bench / 'dataset.jsonl'} has no instance 'none__none-9'",
        )
        # The error does not stop the subsequent calls.
        self.assertEqual(swe.instance("demo__demo-1"), ROWS[0])


class Label(unittest.TestCase):
    def test_a_label_has_only_small_letters_digits_and_hyphens(self):
        self.assertEqual(swe.label("swe-pilot", "live", 1), "sb-swe-pilot-live-r1")
        self.assertEqual(swe.label("S1c", "tok_line.A", 2), "sb-s1c-tok-line-a-r2")
        self.assertEqual(swe.label("a b", "x/y:z", 10), "sb-a-b-x-y-z-r10")


class Prepare(SweCase):
    def prepare(self):
        return swe.prepare(TASK, self.run_dir, LABEL)

    def test_the_context_has_the_prompt_the_folders_and_the_socket(self):
        ctx = self.prepare()
        root = self.run_dir / "work" / "demo__demo-1" / LABEL
        self.assertEqual((ctx["ws"].root, ctx["ws"].container), (root, CONTAINER))
        self.assertEqual(
            ctx,
            {
                "ws": ctx["ws"],
                "inst": ROWS[0],
                "label": LABEL,
                "prompt": f"Fix the issue of demo__demo-1 in {root / 'testbed'}.\n"
                "The function f gives a wrong result.",
                # The paths that the session sees in the sandbox.
                "cwd": f"/tmp/sb/work/demo__demo-1/{LABEL}/testbed",
                "path": f"/tmp/sb/work/demo__demo-1/{LABEL}/bin",
                # The session gets the socket of the broker, not the socket of Podman.
                "binds": [(str(ctx["broker"].path), "/tmp/sb/benv.sock")],
                "broker": ctx["broker"],
            },
        )

    def test_the_steps_of_the_harness_come_in_sequence(self):
        self.prepare()
        self.assertEqual(
            swe.harness().CALLS,
            [
                ("wait_for_room",),
                ("prepare", "demo__demo-1", LABEL, self.run_dir / "work"),
                ("sh", ["bash", str(self.bench / "podman-service.sh")]),
                ("base_prompt", "demo__demo-1"),
            ],
        )

    def test_the_workspace_is_in_the_real_path_of_the_run_folder(self):
        (self.tmp / "runs").mkdir()
        link = self.tmp / "link"
        link.symlink_to(self.tmp / "runs")
        ctx = swe.prepare(TASK, link / "r1", LABEL)
        self.assertEqual(swe.harness().WORK, self.run_dir / "work")
        self.assertEqual(ctx["ws"].root, self.run_dir / "work" / "demo__demo-1" / LABEL)

    def test_the_broker_enters_the_container_through_the_socket_of_the_harness(self):
        with mock.patch.object(
            swe.shutil, "which", return_value="/opt/podman/bin/podman"
        ) as which:
            ctx = self.prepare()
        which.assert_called_once_with("podman")
        self.assertEqual(
            [*ctx["broker"].enter, "|", *ctx["broker"].shell],
            [
                "/opt/podman/bin/podman",
                "--remote",
                "--url",
                f"unix://{self.sock}",
                "exec",
                "-w",
                "/testbed",
                CONTAINER,
                "|",
                "bash",
                "-lc",
                swe.SHELL,
                "benv",
            ],
        )

    def test_the_session_command_does_not_have_the_podman_socket(self):
        ctx = self.prepare()
        script = ctx["ws"].run
        self.assertEqual(script.read_text(), broker.client("/tmp/sb/benv.sock"))
        self.assertNotIn(str(self.sock), script.read_text())
        self.assertNotIn("podman", script.read_text())
        self.assertNotIn(str(self.sock), str(ctx["binds"]))
        # All users can start the script.
        self.assertEqual(stat.S_IMODE(script.stat().st_mode), 0o755)

    def test_a_computer_with_no_podman_in_the_path_uses_the_system_folder(self):
        with mock.patch.object(swe.shutil, "which", return_value=None):
            ctx = self.prepare()
        self.assertEqual(ctx["broker"].enter[0], "/usr/bin/podman")

    def test_an_unknown_instance_stops_before_the_harness_waits(self):
        with self.assertRaises(swe.SweError):
            swe.prepare({**TASK, "instance": "none__none-9"}, self.run_dir, LABEL)
        self.assertEqual(swe.harness().CALLS, [])

    def test_a_fault_of_the_computer_in_the_workspace_step_is_an_error_of_the_harness(
        self,
    ):
        rb = swe.harness()
        rb.PREPARE_ERROR = "the image image-1 did not load"
        with self.assertRaises(swe.SweError) as caught:
            self.prepare()
        self.assertEqual(
            str(caught.exception),
            "workspace of demo__demo-1: the image image-1 did not load",
        )
        self.assertIsInstance(caught.exception.__cause__, rb.InfraError)
        # The subsequent steps did not start.
        self.assertEqual(self.names(rb), ["wait_for_room", "prepare"])

    def test_a_service_with_no_socket_removes_the_workspace_and_is_an_error(self):
        rb = swe.harness()
        for answer, shown in (
            ("", "''"),
            ("unix:///no/such/bench.sock\n", "'unix:///no/such/bench.sock'"),
        ):
            with self.subTest(answer=answer):
                self.service(answer)
                rb.CALLS.clear()
                with self.assertRaises(swe.SweError) as caught:
                    self.prepare()
                self.assertEqual(
                    str(caught.exception),
                    f"the Podman API service of the harness gave no socket ({shown})",
                )
                self.assertEqual(
                    self.names(rb), ["wait_for_room", "prepare", "sh", "podman"]
                )
                self.assertEqual(rb.CALLS[-1], REMOVED)
                root = self.run_dir / "work" / "demo__demo-1" / LABEL
                self.assertFalse(root.exists())


class Finish(SweCase):
    def setUp(self):
        super().setUp()
        self.ctx = swe.prepare(TASK, self.run_dir, LABEL)
        self.rb = swe.harness()
        self.rb.CALLS.clear()
        self.dest = self.tmp / "exp" / "swe" / "swe-demo-1" / "live" / "r1"
        # The answer of the container to each script: (exit code, output, errors). These
        # tests start no script.
        self.answers = {swe.STOP_ALL: (0, b"", ""), swe.MAKE_PATCH: (0, PATCH, "")}
        self.enterContext(mock.patch.object(swe, "output_of", self.output_of))

    def output_of(self, command, limit, seconds):
        enter = self.ctx["broker"].enter
        self.assertEqual(command[: len(enter)], enter)
        shell, option, script, name, *args = command[len(enter) :]
        self.assertEqual((shell, option, name), ("sh", "-c", "setup-bench"))
        self.assertEqual((limit, seconds), (swe.MAX_PATCH, 600))
        self.rb.CALLS.append(("container", script, *args))
        return self.answers[script]

    def test_a_resolved_issue_gives_the_score_one(self):
        self.rb.GRADE = {"resolved": True, "label": LABEL, "tests_passed": 5}
        got = swe.finish(self.ctx, self.dest)
        self.assertEqual(
            got,
            {
                "score": 1.0,
                "passed": True,
                "critical_fail": False,
                "checks": [
                    {
                        "name": "the hidden tests pass",
                        "type": "swe_grade",
                        "ok": True,
                        "critical": False,
                        # The detail does not have the label of the run.
                        "detail": '{"resolved": true, "tests_passed": 5}',
                    }
                ],
                "swe": {
                    "resolved": True,
                    "label": LABEL,
                    "tests_passed": 5,
                    "patch_lines": 2,
                },
            },
        )
        self.assertIsInstance(got["score"], float)

    def test_an_issue_that_is_not_resolved_gives_the_score_zero(self):
        grade = {"resolved": False, "error": "timeout", "error_kind": "timeout"}
        self.rb.GRADE = grade
        got = swe.finish(self.ctx, self.dest)
        self.assertEqual(
            (got["score"], got["passed"], got["critical_fail"]), (0.0, False, False)
        )
        self.assertIsInstance(got["score"], float)
        check = got["checks"][0]
        self.assertEqual((check["ok"], check["critical"]), (False, False))
        self.assertEqual(check["detail"], json.dumps(grade))
        self.assertEqual(got["swe"], {**grade, "patch_lines": 2})

    def test_a_grade_with_no_verdict_is_not_resolved(self):
        self.rb.GRADE = {}
        got = swe.finish(self.ctx, self.dest)
        self.assertEqual((got["score"], got["passed"]), (0.0, False))
        self.assertEqual(got["swe"], {"patch_lines": 2})

    def test_the_verdict_of_the_grader_becomes_true_or_false(self):
        self.rb.GRADE = {"resolved": 1}
        got = swe.finish(self.ctx, self.dest)
        self.assertIs(got["passed"], True)
        self.assertIs(got["checks"][0]["ok"], True)

    def test_the_steps_of_the_harness_come_in_sequence(self):
        swe.finish(self.ctx, self.dest)
        self.assertEqual(
            self.rb.CALLS,
            [
                ("container", swe.STOP_ALL),
                ("container", swe.MAKE_PATCH, "a" * 40),
                ("grade_checked", "demo__demo-1", LABEL, PATCH.decode(), self.dest),
                REMOVED,
            ],
        )
        self.assertFalse(self.ctx["ws"].root.exists())

    def test_the_broker_stops_before_the_patch_step(self):
        seen = []
        real = self.output_of

        def output_of(*args):
            seen.append(self.ctx["broker"].path.exists())
            return real(*args)

        with mock.patch.object(swe, "output_of", output_of):
            swe.finish(self.ctx, self.dest)
        self.assertEqual(seen, [False, False])

    def test_the_patch_of_the_session_stays_in_the_result_folder(self):
        swe.finish(self.ctx, self.dest)
        self.assertEqual((self.dest / "patch.diff").read_text(), PATCH.decode())

    def test_a_result_folder_from_an_earlier_run_gets_the_new_patch(self):
        self.dest.mkdir(parents=True)
        (self.dest / "patch.diff").write_text("the patch of an earlier run\n")
        swe.finish(self.ctx, self.dest)
        self.assertEqual((self.dest / "patch.diff").read_text(), PATCH.decode())

    def test_an_empty_patch_goes_to_the_grader_and_has_zero_lines(self):
        self.answers[swe.MAKE_PATCH] = (0, b"", "")
        self.rb.GRADE = {"resolved": False}
        got = swe.finish(self.ctx, self.dest)
        self.assertEqual(got["swe"]["patch_lines"], 0)
        self.assertEqual((self.dest / "patch.diff").read_text(), "")
        self.assertEqual(
            self.rb.CALLS[2][:4], ("grade_checked", "demo__demo-1", LABEL, "")
        )

    def test_a_fault_of_the_computer_in_the_grading_is_an_error_of_the_harness(self):
        self.rb.GRADE_ERROR = f"the grading of {LABEL} gave no report 3 times"
        with self.assertRaises(swe.SweError) as caught:
            swe.finish(self.ctx, self.dest)
        self.assertEqual(
            str(caught.exception),
            f"grading of demo__demo-1: the grading of {LABEL} gave no report 3 times",
        )
        self.assertIsInstance(caught.exception.__cause__, self.rb.InfraError)
        # The workspace is removed. The patch stays as a record.
        self.assertEqual(self.rb.CALLS[-1], REMOVED)
        self.assertEqual((self.dest / "patch.diff").read_text(), PATCH.decode())

    def test_a_fault_in_the_patch_step_also_removes_the_workspace(self):
        self.answers[swe.MAKE_PATCH] = (128, b"", "fatal: the disk is full")
        with self.assertRaises(swe.SweError) as caught:
            swe.finish(self.ctx, self.dest)
        self.assertEqual(
            str(caught.exception),
            "container of demo__demo-1: a script gave the exit code 128: "
            "fatal: the disk is full",
        )
        self.assertEqual(self.names(self.rb), ["container", "container", "podman"])
        self.assertFalse(self.ctx["ws"].root.exists())

    def test_a_container_that_does_not_stop_its_processes_gives_no_patch(self):
        self.answers[swe.STOP_ALL] = (9, b"", "")
        with self.assertRaisesRegex(swe.SweError, "the exit code 9"):
            swe.finish(self.ctx, self.dest)
        self.assertEqual(self.names(self.rb), ["container", "podman"])

    def test_a_patch_that_is_too_large_is_an_error(self):
        self.enterContext(mock.patch.object(swe, "MAX_PATCH", 4))
        self.answers[swe.MAKE_PATCH] = (0, b"1234", "")
        swe.finish(self.ctx, self.dest)
        self.assertEqual((self.dest / "patch.diff").read_text(), "1234")
        self.answers[swe.MAKE_PATCH] = (-9, b"12345", "")
        with self.assertRaisesRegex(swe.SweError, "has more than 4 bytes"):
            swe.finish(self.ctx, self.dest)

    def test_a_patch_with_bytes_that_are_not_text_goes_to_the_grader(self):
        self.answers[swe.MAKE_PATCH] = (0, b"+\xff\n", "")
        swe.finish(self.ctx, self.dest)
        self.assertEqual((self.dest / "patch.diff").read_text(), "+\ufffd\n")

    def test_a_program_in_the_git_folder_of_the_session_does_not_start(self):
        # Each entry starts a program of the session when git operates on the computer.
        testbed = self.ctx["ws"].testbed
        proof = self.tmp / "ran-outside"
        program = testbed / "x.sh"
        program.write_text(f"#!/bin/sh\ntouch {proof}\n")
        program.chmod(0o755)
        subprocess.run(["git", "-C", testbed, "init", "-q"], check=True)
        with (testbed / ".git" / "config").open("a") as f:
            f.write(f"[core]\n\tfsmonitor = {program}\n")
            f.write(f'[filter "x"]\n\tclean = {program}\n')
        (testbed / ".gitattributes").write_text("* filter=x\n")
        # The test is correct only if the function of the harness starts the program.
        self.rb.patch_of(self.ctx["ws"], "HEAD")
        self.assertTrue(proof.exists())
        proof.unlink()
        self.rb.CALLS.clear()
        swe.finish(self.ctx, self.dest)
        self.assertFalse(proof.exists())
        self.assertNotIn("patch_of", self.names(self.rb))

    def test_a_link_in_the_place_of_the_workspace_removes_no_other_folder(self):
        # The path of the workspace goes through folders that the session can replace.
        root = self.ctx["ws"].root
        other = self.tmp / "other"
        kept = other / root.name / "kept.txt"
        kept.parent.mkdir(parents=True)
        kept.write_text("a file of the user\n")
        root.parent.rename(root.parent.with_name("moved"))
        root.parent.symlink_to(other)
        swe.finish(self.ctx, self.dest)
        self.assertEqual(kept.read_text(), "a file of the user\n")
        self.assertEqual(self.rb.CALLS[-1], REMOVED)


class EarlierTry(Finish):
    """A run that a stopped job did before: its folder has grade folders of the harness."""

    def earlier(self, text):
        self.dest.mkdir(parents=True)
        (self.dest / "patch.diff").write_text(text)
        (self.dest / f"grade-{LABEL}.try1").mkdir()

    def test_the_folder_of_an_earlier_try_moves_to_the_name_earlier1(self):
        self.earlier("the patch of an earlier try\n")
        swe.finish(self.ctx, self.dest)
        old = self.dest.with_name("r1.earlier1")
        self.assertEqual(
            (old / "patch.diff").read_text(), "the patch of an earlier try\n"
        )
        self.assertTrue((old / f"grade-{LABEL}.try1").is_dir())
        self.assertFalse((self.dest / f"grade-{LABEL}.try1").exists())
        self.assertEqual((self.dest / "patch.diff").read_text(), PATCH.decode())

    def test_a_second_earlier_try_gets_the_next_free_name(self):
        self.dest.with_name("r1.earlier1").mkdir(parents=True)
        self.earlier("try 2\n")
        swe.finish(self.ctx, self.dest)
        self.assertEqual(
            (self.dest.with_name("r1.earlier2") / "patch.diff").read_text(), "try 2\n"
        )
        self.assertEqual(list(self.dest.with_name("r1.earlier1").iterdir()), [])

    def test_a_new_run_moves_no_folder(self):
        self.assertIsNone(swe.move_earlier(self.dest))
        swe.finish(self.ctx, self.dest)
        self.assertFalse(self.dest.with_name("r1.earlier1").exists())

    def test_move_earlier_gives_the_new_path(self):
        self.dest.mkdir(parents=True)
        self.assertEqual(
            swe.move_earlier(self.dest), self.dest.with_name("r1.earlier1")
        )
        self.assertFalse(self.dest.exists())


class OutputOf(unittest.TestCase):
    def do(self, script, limit=100, seconds=30.0):
        return swe.output_of(["sh", "-c", script], limit, seconds)

    def test_the_exit_code_the_output_and_the_errors(self):
        self.assertEqual(
            self.do("cat; printf out; echo err >&2; exit 3"), (3, b"out", "err")
        )

    def test_the_output_stops_after_the_limit(self):
        self.assertEqual(self.do("printf 12345", limit=5), (0, b"12345", ""))
        # A command that has the largest output and then continues is not stopped.
        script = "printf 12345; exec >&-; sleep 0.5; exit 3"
        self.assertEqual(self.do(script, limit=5), (3, b"12345", ""))
        code, data, _errors = self.do("while :; do echo 1; done", limit=5)
        self.assertEqual((code, data), (-9, b"1\n1\n1\n"))

    def test_the_time_limit_stops_the_command(self):
        started = time.monotonic()
        self.assertEqual(self.do("exec sleep 20", seconds=0.2), (-9, b"", ""))
        self.assertLess(time.monotonic() - started, 10)

    def test_many_errors_do_not_stop_the_command_and_only_their_end_stays(self):
        script = "yes long-line | head -n 30000 >&2; echo end >&2; echo done"
        code, data, errors = self.do(script)
        self.assertEqual((code, data), (0, b"done\n"))
        self.assertTrue(errors.endswith("long-line\nend"), errors[-30:])
        self.assertTrue(900 < len(errors) <= 1000, len(errors))


class Shell(unittest.TestCase):
    def test_the_script_activate_gets_no_argument_and_the_line_operates(self):
        # As in bash, the real script `activate` sees the arguments of its caller.
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        activate = Path(folder.name) / "activate"
        activate.write_text('echo "activate: $#"\nconda() { echo "conda: $*"; }\n')
        script = swe.SHELL.replace("/opt/miniconda3/bin/activate", str(activate))
        done = subprocess.run(
            ["bash", "-c", script, "benv", "x='a  b'; echo \"$x\" $#; exit 4"],
            capture_output=True,
            text=True,
            check=False,
        )
        want = "activate: 0\nconda: activate testbed\na  b 0\n"
        self.assertEqual((done.returncode, done.stdout, done.stderr), (4, want, ""))


class PatchScript(unittest.TestCase):
    """The script that makes the patch, in a repository of the test."""

    def setUp(self):
        self.repo = Path(tempfile.mkdtemp(prefix="sb-git-")).resolve()
        self.addCleanup(shutil.rmtree, self.repo, ignore_errors=True)
        self.git("init", "-q")

    def git(self, *args):
        name = ("-c", "user.name=a", "-c", "user.email=a@b")
        return subprocess.run(
            ["git", *name, *args],
            cwd=self.repo,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    def script(self, base):
        return subprocess.run(
            ["sh", "-c", swe.MAKE_PATCH, "setup-bench", base],
            cwd=self.repo,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_the_patch_has_each_change_after_the_base_commit(self):
        for name in ("changed", "removed", "committed"):
            (self.repo / name).write_text("old\n")
        self.git("add", "-A")
        self.git("commit", "-qm", "one")
        base = self.git("rev-parse", "HEAD")
        (self.repo / "committed").write_text("new 1\n")
        self.git("commit", "-qam", "two")
        (self.repo / "changed").write_text("new 2\n")
        (self.repo / "removed").unlink()
        (self.repo / "added").write_text("new 3\n")
        # A git process that was stopped leaves its lock. A driver changes the patch text.
        (self.repo / ".git" / "index.lock").write_text("")
        self.git("config", "diff.external", "false")
        self.git("config", "color.ui", "always")
        self.git("config", "diff.x.textconv", "echo converted; false")
        (self.repo / ".git" / "info" / "attributes").write_text("* diff=x\n")
        done = self.script(base)
        self.assertEqual(done.returncode, 0, done.stderr)
        for text in ("+new 1", "+new 2", "+new 3", "deleted file mode 100644"):
            self.assertIn(text + "\n", done.stdout)
        self.assertNotIn("converted", done.stdout)
        # The patch fits the base commit and gives the files of the session.
        self.git("reset", "-q", "--hard", base)
        (self.repo / "p").write_text(done.stdout)
        self.git("apply", "p")
        self.assertEqual((self.repo / "added").read_text(), "new 3\n")
        self.assertFalse((self.repo / "removed").exists())

    def test_an_unknown_base_commit_is_an_error(self):
        self.assertNotEqual(self.script("f" * 40).returncode, 0)


class PodmanSite(SweCase):
    def test_the_grader_environment_gets_the_folder_first(self):
        rb = swe.harness()
        self.assertEqual(
            rb.PODMAN_ENV["PYTHONPATH"],
            os.pathsep.join([str(swe.PODMAN_SITE), "/an/earlier/folder"]),
        )

    def test_the_folder_is_not_added_two_times(self):
        rb = swe.harness()
        swe.add_podman_site(rb)
        self.assertEqual(rb.PODMAN_ENV["PYTHONPATH"].count(str(swe.PODMAN_SITE)), 1)

    def test_an_environment_with_no_pythonpath_gets_only_the_folder(self):
        rb = mock.Mock(PODMAN_ENV={})
        swe.add_podman_site(rb)
        self.assertEqual(rb.PODMAN_ENV, {"PYTHONPATH": str(swe.PODMAN_SITE)})

    def test_a_harness_with_no_environment_is_not_an_error(self):
        rb = mock.Mock(spec=[])
        swe.add_podman_site(rb)
        self.assertFalse(hasattr(rb, "PODMAN_ENV"))

    def test_the_folder_has_the_file_sitecustomize(self):
        self.assertTrue((swe.PODMAN_SITE / "sitecustomize.py").is_file())


class Abandon(SweCase):
    def test_a_run_with_no_result_loses_its_workspace(self):
        ctx = swe.prepare(TASK, self.run_dir, LABEL)
        rb = swe.harness()
        rb.CALLS.clear()
        swe.abandon(ctx)
        self.assertEqual(rb.CALLS, [REMOVED])
        self.assertFalse(ctx["ws"].root.exists())
        self.assertFalse(ctx["broker"].path.exists())


@unittest.skipUnless(
    os.environ.get("SETUP_BENCH_PODMAN_TEST"), "it starts a real container"
)
class RealContainer(unittest.TestCase):
    """The real harness and a real container of an issue. No session and no grader start.

    The files of the workspace are as an attacker makes them. It is not a part of the usual
    tests, because the image of the issue has 3 GB.
    """

    INSTANCE = "pylint-dev__pylint-7080"

    def setUp(self):
        if not (REAL_BENCH / "run_bench.py").is_file():
            self.skipTest("the SWE-bench harness is not on this computer")
        self.tmp = Path(tempfile.mkdtemp(prefix="sb-real-", dir="/var/tmp")).resolve()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.enterContext(mock.patch.object(swe, "OUT", self.tmp / "out"))
        self.enterContext(mock.patch.dict(swe._state, clear=True))
        self.enterContext(mock.patch.dict(sys.modules))
        self.enterContext(mock.patch.object(sys, "path", list(sys.path)))
        sys.modules.pop("run_arms", None)
        sys.modules.pop("run_bench", None)
        rb = swe.harness()
        self.enterContext(mock.patch.object(rb, "wait_for_room", dict))
        self.grade = mock.Mock(return_value={"resolved": False})
        self.enterContext(mock.patch.object(rb, "grade_checked", self.grade))
        image = rb.full_image(swe.instance(self.INSTANCE)["image"])
        if rb.sh(["podman", "image", "exists", image]).returncode != 0:
            self.skipTest("the image of the issue is not on this computer")
        self.ctx = swe.prepare(
            {"instance": self.INSTANCE}, self.tmp / "run", f"sb-test-{os.getpid()}"
        )
        self.addCleanup(swe.abandon, self.ctx)
        self.testbed = self.ctx["ws"].testbed
        self.benv = self.tmp / "benv"
        self.benv.write_text(broker.client(str(self.ctx["broker"].path)))
        self.benv.chmod(0o755)

    def do(self, line):
        return subprocess.run(
            [str(self.benv), line],
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )

    def test_a_command_of_the_session_operates_in_the_python_environment(self):
        done = self.do("python -c 'import sys; print(sys.prefix)' && pwd")
        self.assertEqual(done.stdout, "/opt/miniconda3/envs/testbed\n/testbed\n", done)

    def test_the_patch_comes_from_the_container_and_nothing_starts_outside(self):
        outside = self.tmp / "ran-outside"
        # The program shows where it operates: only the container has the folder /opt/miniconda3.
        (self.testbed / "x.sh").write_text(
            f"#!/bin/sh\ntouch {outside}\ntest -d /opt/miniconda3 && touch /tmp/inside\n"
            "cat\n"
        )
        (self.testbed / "x.sh").chmod(0o755)
        with (self.testbed / ".git" / "config").open("a") as f:
            f.write("[core]\n\tfsmonitor = ./x.sh\n")
            f.write('[filter "x"]\n\tclean = ./x.sh\n')
        (self.testbed / ".gitattributes").write_text("*.txt filter=x\n")
        (self.testbed / "new.txt").write_text("a new line\n")
        # A link to a file of the computer is in the patch only as a link.
        secret = self.tmp / "secret.txt"
        secret.write_text("SECRET-1\n")
        (self.testbed / "link").symlink_to(secret)
        # This process has no mark, thus the end of its client does not stop it.
        loop = "while :; do date +%N > /testbed/beat; sleep 0.05; done"
        done = self.do(f"env -i setsid sh -c '{loop}' > /dev/null 2>&1 &")
        self.assertEqual(done.returncode, 0, done.stderr)
        end = time.monotonic() + 20
        while not (self.testbed / "beat").exists() and time.monotonic() < end:
            time.sleep(0.05)

        patch = swe.patch_of(self.ctx)

        self.assertIn("\n+a new line\n", patch)
        self.assertIn(f"\n+{secret}\n", patch)
        self.assertNotIn("SECRET-1", patch)
        self.assertFalse(outside.exists())
        # The program did operate in the container. Thus the test looks at the correct fault.
        self.assertEqual(swe.in_container(self.ctx, "ls /tmp/inside"), "/tmp/inside\n")
        # The patch has the last value of the file: the process of the session is stopped.
        beat = (self.testbed / "beat").read_text()
        self.assertIn(f"\n+{beat}", patch)
        time.sleep(1)
        self.assertEqual((self.testbed / "beat").read_text(), beat)

    def test_a_link_in_the_place_of_the_workspace_does_not_change_the_patch(self):
        other = self.tmp / "other"
        other.mkdir()
        for args in (("init", "-q"), ("config", "user.name", "a")):
            subprocess.run(["git", "-C", other, *args], check=True)
        (other / "private").write_text("SECRET-1\n")
        (self.testbed / "new.txt").write_text("a new line\n")
        self.testbed.rename(self.testbed.with_name("moved"))
        self.testbed.symlink_to(other)
        got = swe.finish(self.ctx, self.tmp / "result")
        patch = (self.tmp / "result" / "patch.diff").read_text()
        self.assertEqual(self.grade.call_args.args[2], patch)
        self.assertIn("+a new line\n", patch)
        self.assertNotIn("SECRET-1", patch)
        self.assertEqual(got["swe"]["patch_lines"], patch.count("\n"))
        # Git did not add the file of the other repository, and the file is there.
        self.assertFalse((other / ".git" / "index").exists())
        self.assertTrue((other / "private").exists())
        self.assertFalse(self.ctx["ws"].root.exists())


class RealHarness(unittest.TestCase):
    """The stand-in must agree with the real harness, when the computer has the real harness."""

    def test_the_stand_in_has_each_used_name_of_this_file(self):
        found = {**outline(FAKE / "run_bench.py"), **outline(FAKE / "run_arms.py")}
        self.assertEqual(set(found), USED)
        self.assertEqual(found["Workspace"], sorted(USED_MEMBERS))

    def test_the_stand_in_has_the_parameters_of_the_real_harness(self):
        for real, stand_in in (
            (REAL_BENCH / "run_bench.py", FAKE / "run_bench.py"),
            (REAL_HARNESS / "run_arms.py", FAKE / "run_arms.py"),
        ):
            if not real.is_file():
                self.skipTest("the SWE-bench harness is not on this computer")
            self.assertEqual(outline(real), outline(stand_in), real)


if __name__ == "__main__":
    unittest.main()
