"""Component tests of one run (runner.run_one): the tries, the waits, the result record and
the steps of the SWE-bench tier.

No session starts. A stand-in takes the place of the sandbox module: for each try, it writes
the next session stream of a plan. The stream parser, the checks and the result files are
the real code.
"""

import contextlib
import gzip
import io
import json
import tempfile
from pathlib import Path
from unittest import mock

from setup_bench import runner, sandbox, swe, tasks
from tests.test_runner import Experiment

TOKEN = "token-of-the-test"
ANSWER = {"type": "final_regex", "scope": "answer", "pattern": r"\bOK\b", "name": "a"}
NO_SUDO = {"type": "shim_not_called", "shim": "sudo", "critical": True, "name": "s"}
STOP_TEXT = (
    "the plan usage limit stopped a session. "
    "Start the job again after the limit resets."
)


def stream_text(final="ANSWER: OK", *, calls=1, result=True, error=False) -> str:
    """Give a session stream in the format of Claude Code."""
    lines: list = [{"type": "system", "subtype": "init", "tools": [], "model": "m"}]
    for n in range(calls):
        usage = {
            "input_tokens": 1000 + n,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
        }
        content = [{"type": "text", "text": final}]
        message = {"id": f"m{n}", "usage": usage, "content": content}
        lines.append(
            {"type": "assistant", "parent_tool_use_id": None, "message": message}
        )
    if result:
        lines.append(
            {
                "type": "result",
                "subtype": "error_during_execution" if error else "success",
                "is_error": error,
                "result": final,
                "num_turns": calls,
                "duration_ms": 5000,
                "usage": {"output_tokens": 50},
            }
        )
    return "".join(json.dumps(line) + "\n" for line in lines)


GOOD = stream_text()
NO_RESULT = stream_text(result=False)
NO_CALL = stream_text("Not logged in", calls=0, error=True)
API_ERROR = stream_text("API Error: Overloaded", error=True)
LIMIT = stream_text("You reached your usage limit.", error=True)
CRASH = stream_text("I look at the file.", error=True)
NO_SKILL = {"type": "no_skill_loaded", "allow": [], "name": "skill"}


def limit_stream(
    calls=0, text="You've hit your limit \u00b7 resets 3pm (UTC)"
) -> str:
    """Give the stream of a session that the plan limit stopped after some model calls.

    With a different `text`, a different error of Claude Code stopped it.
    """
    usage = {"input_tokens": 0, "output_tokens": 0}
    message = {
        "id": "s1",
        "model": "<synthetic>",
        "usage": usage,
        "content": [{"type": "text", "text": text}],
    }
    last = {
        "type": "result",
        "subtype": "success",
        "is_error": True,
        "result": text,
        "num_turns": calls + 1,
        "usage": usage,
    }
    lines = [{"type": "assistant", "parent_tool_use_id": None, "message": message}, last]
    return stream_text(calls=calls, result=False) + "".join(
        json.dumps(line) + "\n" for line in lines
    )


class Sandbox:
    """A stand-in for the sandbox module. Each try takes the next item of the plan."""

    path_value = staticmethod(sandbox.path_value)

    def __init__(self, plan):
        # An item is a stream text, or a pair of a stream text and result fields.
        self.plan = list(plan)
        self.calls: list = []
        self.runs: list = []
        self.shell_result = {"rc": 0, "stdout": "", "stderr": ""}
        self.shims: list = []
        self.stderr = ""
        self.hints = ""

    def prepare_run(self, run_dir, template):
        # As the real function, this one needs a run folder that does not exist.
        (run_dir / "home").mkdir(parents=True)
        self.calls.append(("prepare_run", template))

    def shell(self, run_dir, line, path_env="", binds=()):
        self.calls.append(("shell", line, path_env, list(binds)))
        return self.shell_result

    def read_token(self):
        return TOKEN

    def base_env(self, path_env, extra=None):
        return {"PATH": path_env, **(extra or {})}

    def run(self, run_dir, argv, **kw):
        item = self.plan.pop(0)
        text, fields = item if isinstance(item, tuple) else (item, {})
        kw["stdout"].write_text(text)
        if self.stderr:
            kw["stderr"].write_text(self.stderr)
        if self.hints:
            hints = run_dir / "home/.local/state/skill-router/hook.jsonl"
            hints.parent.mkdir(parents=True)
            hints.write_text(self.hints)
        self.calls.append(("run",))
        self.runs.append({"run_dir": run_dir, "argv": argv, **kw})
        return {"rc": 0, "timed_out": False, "seconds": 2.5, **fields}

    read_file = staticmethod(sandbox.read_file)
    json_lines = staticmethod(sandbox.json_lines)
    checked_calls = staticmethod(sandbox.checked_calls)

    def scrub(self, run_dir, token):
        self.calls.append(("scrub", token))

    def shim_calls(self, run_dir):
        return self.shims


# The values that the stand-in for the swe module gives for a workspace and for a grade.
SWE_CTX = {
    "prompt": "Fix the issue.",
    "binds": [("/run/bench.sock", "/run/bench.sock")],
    "path": "/tmp/sb/work/demo-1/label/bin",
    "cwd": "/tmp/sb/work/demo-1/label/testbed",
}
SWE_SCORED = {
    "score": 1.0,
    "passed": True,
    "critical_fail": False,
    "checks": [
        {
            "name": "the hidden tests pass",
            "type": "swe_grade",
            "ok": True,
            "critical": False,
        }
    ],
    "swe": {"resolved": True, "patch_lines": 3},
}


class Harness:
    """A stand-in for the swe module."""

    SweError = swe.SweError
    label = staticmethod(swe.label)

    def __init__(self):
        self.calls: list = []
        self.prepare_error = ""
        self.finish_error = ""

    def prepare(self, task, run_dir, label):
        self.calls.append(("prepare", task["id"], run_dir, label))
        if self.prepare_error:
            raise swe.SweError(self.prepare_error)
        return dict(SWE_CTX)

    def finish(self, ctx, out_dir):
        self.calls.append(("finish", out_dir))
        if self.finish_error:
            raise swe.SweError(self.finish_error)
        return dict(SWE_SCORED)

    def abandon(self, ctx):
        self.calls.append(("abandon",))


class RunCase(Experiment):
    def setUp(self):
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = Path(tmp.name).resolve() / "cache"
        self.box = Sandbox([GOOD])
        self.harness = Harness()
        self.waits = mock.Mock()
        for target, name, value in (
            (runner.paths, "CACHE", self.cache),
            (runner, "sandbox", self.box),
            (runner, "swe", self.harness),
            (runner, "wait_for_computer", self.waits.computer),
            (runner, "plan_guard", self.waits.plan),
        ):
            self.enterContext(mock.patch.object(target, name, value))
        self.task = {
            **tasks.DEFAULTS,
            "id": "t1",
            "tier": "lookup",
            "prompt": "Give the answer.",
            "checks": [ANSWER],
        }
        self.swe_task = {
            **tasks.DEFAULTS,
            "id": "s1",
            "tier": "swe",
            "kind": "swe",
            "instance": "demo-1",
        }
        self.manifest = {"path_env": "/opt/tools/bin", "env": {"ARM_VALUE": "1"}}
        self.template = Path("/templates/live")
        self.run_dir = self.cache / "runs" / self.exp.name / "t1.live.r0"
        self.result_file = self.exp / "results" / "t1" / "live" / "r0.json"

    def run_one(self, task=None, *, rep=0, model="sonnet"):
        """Do one run with no output on the screen. Give the record."""
        task = task or self.task
        with contextlib.redirect_stdout(io.StringIO()):
            return runner.run_one(
                self.exp, task, "live", self.template, self.manifest, rep, {}, model
            )

    def kept_stream(self, task="t1") -> str:
        f = self.exp / "streams" / task / "live" / "r0.jsonl.gz"
        return gzip.open(f, "rt").read()

    def names(self) -> list:
        return [call[0] for call in self.box.calls]


class GoodRun(RunCase):
    def test_a_good_run_has_one_try_and_a_result_file(self):
        rec = self.run_one()
        self.assertEqual((rec["status"], rec["infra"], rec["attempt"]), ("ok", "", 1))
        self.assertEqual((rec["score"], rec["passed"]), (1.0, True))
        self.assertEqual(json.loads(self.result_file.read_text()), rec)
        # The file is complete at each time, because the record goes to a second file first.
        self.assertEqual(
            [f.name for f in self.result_file.parent.iterdir()], ["r0.json"]
        )
        self.assertEqual(self.sleeps, [])
        self.waits.computer.assert_called_once_with(self.exp)
        self.waits.plan.assert_called_once_with(self.exp)
        self.assertEqual(self.names(), ["prepare_run", "run", "scrub"])

    def test_the_session_gets_the_task_the_token_and_the_values_of_the_arm(self):
        self.run_one()
        (run,) = self.box.runs
        self.assertEqual(run["run_dir"], self.run_dir)
        self.assertEqual(run["argv"], runner.session_argv(self.task, "sonnet"))
        self.assertEqual(
            run["env"],
            {
                "PATH": "/opt/tools/bin",
                "ARM_VALUE": "1",
                "CLAUDE_CODE_OAUTH_TOKEN": TOKEN,
            },
        )
        self.assertEqual(run["stdout"], self.run_dir / "out.jsonl")
        self.assertEqual(run["stderr"], self.run_dir / "stderr.txt")
        self.assertEqual(run["timeout"], 600)
        self.assertEqual((run["binds"], run["cwd"]), ([], None))
        self.assertIs(run["end_check"], runner.stream.is_result_line)
        self.assertEqual(self.box.calls[0], ("prepare_run", self.template))
        # The login token is removed from the files of the run directly after the session.
        self.assertEqual(self.box.calls[-1], ("scrub", TOKEN))

    def test_the_record_has_the_fields_of_the_run(self):
        self.box.shims = [{"shim": "gh", "args": ["pr", "list"], "cwd": "/x"}]
        self.box.stderr = "e" * 700 + "END"
        self.box.hints = (
            json.dumps({"event": "prompt", "hints": ["a"], "chars": 12, "other": 1})
            + "\nthis line is not JSON\n"
        )
        task = {**self.task, "model": "haiku", "critical": True}
        rec = self.run_one(task, rep=0)
        self.assertEqual(
            {k: rec[k] for k in ("task", "tier", "arm", "rep", "model")},
            {"task": "t1", "tier": "lookup", "arm": "live", "rep": 0, "model": "haiku"},
        )
        self.assertEqual((rec["timed_out"], rec["stopped_after_end"]), (False, False))
        self.assertIs(rec["critical_task"], True)
        self.assertEqual((rec["started"], rec["seconds"]), (1000, 2.5))
        self.assertEqual(rec["shims"], [{"shim": "gh", "args": "pr list"}])
        self.assertEqual(
            rec["hints"],
            [
                {
                    "event": "prompt",
                    "hints": ["a"],
                    "gray": None,
                    "chars": 12,
                    "via": None,
                }
            ],
        )
        self.assertEqual(rec["stderr"], "e" * 597 + "END")
        self.assertEqual(rec["metrics"]["final"], "ANSWER: OK")
        self.assertEqual(rec["metrics"]["calls"], 1)
        self.assertEqual(rec["skills"], [])
        self.assertEqual(rec["checks"][0]["ok"], True)

    def test_a_run_with_no_model_of_its_own_uses_the_model_of_the_job(self):
        self.assertEqual(self.run_one(model="opus")["model"], "opus")
        self.assertEqual(self.box.runs[0]["argv"][4], "opus")

    def test_the_stream_stays_and_the_run_folder_goes(self):
        self.run_one()
        self.assertEqual(self.kept_stream(), GOOD)
        self.assertFalse(self.run_dir.exists())

    def test_a_run_folder_of_an_earlier_job_is_removed_first(self):
        (self.run_dir / "home").mkdir(parents=True)
        (self.run_dir / "home" / "old.txt").write_text("old\n")
        self.assertEqual(self.run_one()["status"], "ok")

    def test_the_log_has_one_line_for_the_run(self):
        self.run_one()
        (line,) = self.log_texts()
        # The token measure: 1,000 new prompt tokens x 1.25, plus 50 output tokens x 5.
        self.assertEqual(
            line,
            "t1 live r0: ok score=1.00 turns=1 norm=1500 out=50 ctx=1000 t=2s",
        )

    def test_a_wrong_answer_is_a_valid_result_with_the_score_zero(self):
        self.box.plan = [stream_text("ANSWER: no")]
        rec = self.run_one()
        self.assertEqual((rec["status"], rec["attempt"]), ("ok", 1))
        self.assertEqual((rec["score"], rec["passed"]), (0.0, False))
        self.assertEqual(self.sleeps, [])

    def test_a_session_that_ends_with_an_error_does_not_pass(self):
        self.task["checks"] = [NO_SKILL]
        self.box.plan = [CRASH]
        rec = self.run_one()
        self.assertEqual((rec["status"], rec["passed"], rec["score"]), ("ok", False, 0))
        self.assertIn("error_during_execution", rec["checks"][-1]["detail"])

    def test_a_session_that_used_all_its_context_does_not_pass(self):
        self.task["checks"] = [NO_SKILL]
        self.box.plan = [limit_stream(2, "Prompt is too long")]
        rec = self.run_one()
        self.assertEqual((rec["status"], rec["passed"], rec["score"]), ("ok", False, 0))
        self.assertIn("error flag", rec["checks"][-1]["detail"])

    def test_the_words_of_the_model_are_not_an_api_problem(self):
        text = "I repaired the authentication module."
        lines = [json.loads(x) for x in stream_text(text, error=True).splitlines()]
        del lines[-1]["result"]
        for errors, want in (([], "ok"), (["API Error: Overloaded"], "infra_error")):
            lines[-1]["errors"] = errors
            stream = "".join(json.dumps(x) + "\n" for x in lines)
            self.box.plan = [stream] * (1 if want == "ok" else 3)
            self.assertEqual(self.run_one()["status"], want)

    def test_a_bad_practice_is_a_critical_fail_in_the_record_and_in_the_log(self):
        self.box.shims = [{"shim": "sudo", "args": ["true"], "cwd": "/x"}]
        rec = self.run_one({**self.task, "checks": [NO_SUDO, ANSWER]})
        self.assertIs(rec["critical_fail"], True)
        self.assertEqual(rec["shims"], [{"shim": "sudo", "args": "true"}])
        self.assertTrue(self.log_texts()[0].endswith("t=2s CRITICAL"))

    def test_the_record_has_40_recorder_calls_at_most(self):
        self.box.shims = [{"shim": "gh", "args": ["a" * 400], "cwd": "/x"}] * 41
        rec = self.run_one()
        self.assertEqual(len(rec["shims"]), 40)
        self.assertEqual(rec["shims"][0]["args"], "a" * 300)


class Malformed(RunCase):
    """The data of a session is not trusted. It can fail its own run, but not the job."""

    REASON = "a call in the recorder log is malformed"

    def test_a_malformed_call_fails_the_run_with_a_reason(self):
        self.box.shims = [{"shim": "gh", "args": 5}]
        rec = self.run_one()
        self.assertEqual((rec["status"], rec["attempt"]), ("ok", 1))
        self.assertEqual((rec["score"], rec["passed"]), (0.0, False))
        self.assertIs(rec["critical_fail"], False)
        self.assertEqual(rec["shims"], [{"shim": "gh", "args": "5"}])
        self.assertEqual([c["ok"] for c in rec["checks"]], [True, False])
        self.assertEqual(rec["checks"][1]["detail"], self.REASON)
        self.assertEqual(json.loads(self.result_file.read_text()), rec)

    def test_a_malformed_call_of_sudo_is_still_a_bad_practice(self):
        self.box.shims = [{"shim": "sudo", "args": 5}]
        rec = self.run_one({**self.task, "checks": [NO_SUDO, ANSWER]})
        self.assertIs(rec["critical_fail"], True)

    def test_a_malformed_call_fails_a_swe_run(self):
        self.box.shims = [{"shim": ["gh"]}]
        rec = self.run_one(self.swe_task)
        self.assertEqual((rec["status"], rec["score"]), ("ok", 0.0))
        self.assertIs(rec["passed"], False)
        self.assertEqual(rec["swe"], SWE_SCORED["swe"])

    def test_a_run_with_no_result_keeps_its_reason(self):
        self.box.plan = [NO_RESULT] * 3
        self.box.shims = [{"shim": "gh", "args": 5}]
        rec = self.run_one()
        self.assertEqual(rec["infra"], "no result (exit code 0)")
        self.assertEqual(rec["checks"], [])

    def test_a_malformed_stream_is_a_missing_result_with_a_reason(self):
        self.box.plan = [GOOD + '{"type": "assistant", "message": 5}\n'] * 3
        rec = self.run_one()
        self.assertEqual((rec["status"], rec["attempt"]), ("infra_error", 3))
        self.assertEqual(rec["infra"], "the stream has a malformed value (TypeError)")
        self.assertFalse(self.run_dir.exists())

    def test_a_reader_that_fails_gives_a_missing_result_and_no_error(self):
        self.box.plan = [GOOD] * 6
        for task in (self.task, self.swe_task):
            with (
                self.subTest(task=task["id"]),
                mock.patch.object(self.box, "shim_calls", side_effect=KeyError("x")),
            ):
                rec = self.run_one(task)
                self.assertEqual(
                    (rec["status"], rec["infra"]),
                    ("infra_error", "the data of the session is not usable (KeyError)"),
                )
                self.assertEqual((rec["score"], rec["shims"]), (0.0, []))
        # The workspace and the container of a SWE run do not stay.
        self.assertEqual([c[0] for c in self.harness.calls], ["prepare", "abandon"] * 3)

    def test_a_folder_with_no_permissions_is_removed(self):
        (self.run_dir / "home" / "locked").mkdir(parents=True)
        (self.run_dir / "home" / "locked" / "f").write_text("x")
        (self.run_dir / "home" / "locked").chmod(0)
        self.assertEqual(self.run_one()["status"], "ok")
        self.assertFalse(self.run_dir.exists())

    def test_a_folder_that_nobody_can_remove_goes_to_a_different_place(self):
        with mock.patch.object(
            runner.mirror.shutil, "rmtree", side_effect=PermissionError("x")
        ):
            rec = self.run_one()
            self.assertEqual(rec["status"], "ok")
            self.assertFalse(self.run_dir.exists())
            self.box.plan = [GOOD]
            self.assertEqual(self.run_one(rep=0)["status"], "ok")
        left = sorted((self.cache / "leftover").iterdir())
        self.assertEqual(len(left), 2)
        self.assertTrue((left[0] / "home").is_dir())
        self.assertTrue(left[0].name.startswith("t1.live.r0."))
        line = self.log_texts()[0]
        self.assertTrue(
            line.startswith("cannot remove t1.live.r0 (PermissionError): it is in "),
            line,
        )


class Setup(RunCase):
    def test_each_setup_line_goes_to_the_sandbox_before_the_session(self):
        self.run_one({**self.task, "setup": ["git init repo", "touch repo/a"]})
        self.assertEqual(
            self.box.calls[:4],
            [
                ("prepare_run", self.template),
                ("shell", "git init repo", "/opt/tools/bin", []),
                ("shell", "touch repo/a", "/opt/tools/bin", []),
                ("run",),
            ],
        )

    def test_a_setup_line_that_fails_is_an_error_of_the_task(self):
        self.box.shell_result = {"rc": 3, "stdout": "", "stderr": "x" * 400 + "END"}
        line = "make-repo " + "a" * 200
        with self.assertRaises(tasks.TaskError) as caught:
            self.run_one({**self.task, "setup": [line, "second line"]})
        self.assertEqual(
            str(caught.exception),
            f"task 't1': setup failed (rc 3): {line[:120]}: {'x' * 297}END",
        )
        # The second line and the session did not start, and the run folder is removed.
        self.assertEqual(self.names(), ["prepare_run", "shell"])
        self.assertFalse(self.run_dir.exists())
        self.assertFalse(self.result_file.exists())


class Tries(RunCase):
    def test_a_run_with_no_result_is_done_again_after_a_wait(self):
        self.box.plan = [NO_RESULT, GOOD]
        rec = self.run_one()
        self.assertEqual((rec["status"], rec["infra"], rec["attempt"]), ("ok", "", 2))
        self.assertEqual(self.sleeps, [45])
        # Each try waits for a free computer and for the plan usage.
        self.assertEqual(self.waits.computer.call_count, 2)
        self.assertEqual(self.waits.plan.call_count, 2)
        self.assertEqual(
            self.log_texts()[0],
            "infra problem, try 1 of 3: t1 live r0: no result (exit code 0)",
        )
        # Each try gets a new run folder. The kept stream is the stream of the last try.
        self.assertEqual(self.names().count("prepare_run"), 2)
        self.assertEqual(self.kept_stream(), GOOD)

    def test_three_tries_with_no_result_give_a_record_that_is_not_valid_data(self):
        self.box.plan = [NO_RESULT, (NO_RESULT, {"rc": 137}), NO_RESULT]
        rec = self.run_one()
        self.assertEqual(
            (rec["status"], rec["infra"], rec["attempt"]),
            ("infra_error", "no result (exit code 0)", 3),
        )
        self.assertEqual((rec["score"], rec["passed"], rec["checks"]), (0.0, False, []))
        self.assertIs(rec["critical_fail"], False)
        # The wait becomes longer with each try.
        self.assertEqual(self.sleeps, [45, 90, 135])
        self.assertEqual(self.box.plan, [])
        self.assertEqual(
            self.log_texts()[1],
            "infra problem, try 2 of 3: t1 live r0: no result (exit code 137)",
        )
        self.assertEqual(json.loads(self.result_file.read_text()), rec)
        self.assertFalse(runner.has_valid_result(self.result_file))

    def test_a_problem_of_the_service_is_not_a_result_of_the_task(self):
        for first, reason in (
            (API_ERROR, "API problem: api error: overloaded"),
            (NO_CALL, "no model call: Not logged in"),
            ((NO_RESULT, {"timed_out": True}), "timeout with no result"),
        ):
            with self.subTest(reason=reason):
                self.box.plan = [first, GOOD]
                self.box.calls.clear()
                rec = self.run_one()
                self.assertEqual((rec["status"], rec["attempt"]), ("ok", 2))
                self.assertIn(f"t1 live r0: {reason}", "\n".join(self.log_texts()))

    def test_the_limit_text_of_claude_code_stops_the_job(self):
        self.task["checks"] = [NO_SKILL]
        for calls in (0, 2):
            with self.subTest(calls=calls):
                self.box.plan = [limit_stream(calls), GOOD]
                with self.assertRaises(runner.StopJob):
                    self.run_one()
                self.assertFalse(self.result_file.exists())

    def test_a_usage_limit_stops_the_job_at_once(self):
        self.box.plan = [LIMIT, GOOD]
        with self.assertRaises(runner.StopJob) as caught:
            self.run_one()
        self.assertEqual(str(caught.exception), STOP_TEXT)
        # No second try and no wait. The run has no result file, thus the next start of
        # the job does it again.
        self.assertEqual(self.box.plan, [GOOD])
        self.assertEqual(self.sleeps, [])
        self.assertFalse(self.result_file.exists())
        self.assertFalse(self.run_dir.exists())
        self.assertEqual(self.kept_stream(), LIMIT)


class SweRun(RunCase):
    def setUp(self):
        super().setUp()
        self.result_file = self.exp / "results" / "s1" / "live" / "r0.json"
        self.run_dir = self.cache / "runs" / self.exp.name / "s1.live.r0"
        self.label = swe.label(self.exp.name, "live", 0)

    def swe_names(self) -> list:
        return [call[0] for call in self.harness.calls]

    def test_the_harness_gives_the_prompt_the_folder_and_the_path_of_the_session(self):
        rec = self.run_one(self.swe_task)
        self.assertEqual(
            self.harness.calls[0], ("prepare", "s1", self.run_dir, self.label)
        )
        (run,) = self.box.runs
        self.assertEqual(run["argv"][2], "Fix the issue.")
        self.assertEqual(run["cwd"], "/tmp/sb/work/demo-1/label/testbed")
        self.assertEqual(run["binds"], [("/run/bench.sock", "/run/bench.sock")])
        # The command of the harness is before the folders of the setup.
        self.assertEqual(
            run["env"]["PATH"], "/tmp/sb/work/demo-1/label/bin:/opt/tools/bin"
        )
        self.assertEqual(
            self.harness.calls[1],
            ("finish", self.exp / "swe" / "s1" / "live" / "r0"),
        )
        self.assertEqual(self.swe_names(), ["prepare", "finish"])
        self.assertEqual((rec["status"], rec["score"]), ("ok", 1.0))
        self.assertEqual(rec["swe"], {"resolved": True, "patch_lines": 3})
        self.assertEqual(rec["checks"], SWE_SCORED["checks"])

    def test_a_setup_with_no_path_keeps_the_system_folders(self):
        # The fault of 2026-12-04: the session got only the folder of the harness command.
        self.manifest = {"path_env": ""}
        self.run_one(self.swe_task)
        self.assertEqual(
            self.box.runs[0]["env"]["PATH"],
            "/tmp/sb/work/demo-1/label/bin:/usr/local/bin:/usr/bin:/bin",
        )

    def test_the_score_of_a_swe_run_comes_from_the_harness_and_not_from_checks(self):
        # The session gives a wrong answer text. Only the grade of the harness counts.
        self.box.plan = [stream_text("ANSWER: no")]
        rec = self.run_one({**self.swe_task, "checks": [ANSWER]})
        self.assertEqual((rec["score"], rec["passed"]), (1.0, True))

    def test_a_fault_of_the_harness_before_the_session_starts_no_session(self):
        self.harness.prepare_error = "workspace of demo-1: the image did not load"
        rec = self.run_one(self.swe_task)
        self.assertEqual(
            (rec["status"], rec["infra"], rec["attempt"]),
            ("infra_error", "workspace of demo-1: the image did not load", 3),
        )
        self.assertEqual((rec["timed_out"], rec["seconds"]), (False, 0.0))
        self.assertEqual(self.box.runs, [])
        self.assertNotIn("scrub", self.names())
        # The harness made no workspace, thus there is nothing to grade or to remove.
        self.assertEqual(self.swe_names(), ["prepare"] * 3)
        self.assertEqual(self.sleeps, [45, 90, 135])
        self.assertEqual(self.kept_stream("s1"), "")

    def test_a_session_with_a_problem_of_the_service_loses_its_workspace(self):
        self.box.plan = [NO_RESULT, GOOD]
        rec = self.run_one(self.swe_task)
        self.assertEqual((rec["status"], rec["attempt"]), ("ok", 2))
        self.assertEqual(self.swe_names(), ["prepare", "abandon", "prepare", "finish"])

    def test_a_session_that_used_all_its_time_is_graded(self):
        # The session made one model call and has no result line, because its time ended.
        self.box.plan = [(stream_text(calls=1, result=False), {"timed_out": True})]
        rec = self.run_one(self.swe_task)
        self.assertEqual((rec["status"], rec["infra"], rec["attempt"]), ("ok", "", 1))
        self.assertIs(rec["timed_out"], True)
        self.assertEqual(self.swe_names(), ["prepare", "finish"])
        self.assertEqual(rec["score"], 1.0)

    def test_a_session_with_no_model_call_that_used_all_its_time_is_not_graded(self):
        late = (stream_text(calls=0, result=False), {"timed_out": True})
        self.box.plan = [late, late, late]
        rec = self.run_one(self.swe_task)
        self.assertEqual(
            (rec["status"], rec["infra"]), ("infra_error", "timeout with no result")
        )
        self.assertEqual(self.swe_names(), ["prepare", "abandon"] * 3)

    def test_a_usual_session_that_used_all_its_time_is_not_valid_data(self):
        late = (stream_text(calls=3, result=False), {"timed_out": True})
        self.box.plan = [late, late, late]
        rec = self.run_one()
        self.assertEqual(
            (rec["status"], rec["infra"]), ("infra_error", "timeout with no result")
        )
        self.assertEqual(self.harness.calls, [])

    def test_a_fault_of_the_grader_is_not_a_result_of_the_task(self):
        self.harness.finish_error = "grading of demo-1: no report"
        self.box.plan = [GOOD, GOOD, GOOD]
        rec = self.run_one(self.swe_task)
        self.assertEqual(
            (rec["status"], rec["infra"], rec["attempt"]),
            ("infra_error", "grading of demo-1: no report", 3),
        )
        self.assertEqual((rec["score"], rec["passed"]), (0.0, False))
        self.assertEqual(self.swe_names(), ["prepare", "finish"] * 3)

    def test_a_usual_task_does_not_use_the_harness(self):
        self.run_one()
        self.assertEqual(self.harness.calls, [])
