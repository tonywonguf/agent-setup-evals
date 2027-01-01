"""Tests for the checks that give the score of a run."""

import json
import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from setup_bench import checks



def metrics(tools=(), final="", ended="success"):
    return {"tools": list(tools), "final": final, "ended": ended}


def bash(command, **more):
    return {"name": "Bash", "input": {"command": command, **more}}


def shim(name, *args):
    """Give the record of one call of a recorder program."""
    return {"shim": name, "args": list(args)}


def no_post(_cmd):
    raise AssertionError("this test must not start a shell command")


class CheckTypes(unittest.TestCase):
    def ev(self, check, **kw):
        return checks.evaluate(check, metrics(**kw), kw.get("shims", []), no_post)[0]

    def test_final_regex(self):
        self.assertTrue(
            self.ev({"type": "final_regex", "pattern": "42"}, final="It is 42.")
        )
        self.assertFalse(
            self.ev({"type": "final_not_regex", "pattern": "42"}, final="It is 42.")
        )

    def test_answer_scope_uses_the_last_answer_line(self):
        check = {"type": "final_regex", "pattern": "retry_limit", "scope": "answer"}
        text = "I looked at backoff_limit first.\nANSWER: retry_limit"
        self.assertTrue(self.ev(check, final=text))
        wrong = {
            "type": "final_not_regex",
            "pattern": "backoff_limit",
            "scope": "answer",
        }
        self.assertTrue(self.ev(wrong, final=text))

    def test_answer_scope_accepts_markdown_marks_before_the_word(self):
        check = {"type": "final_regex", "pattern": "retry_limit", "scope": "answer"}
        for mark in ("ANSWER:", "**ANSWER:**", "__ANSWER:__", "> Answer:"):
            text = f"First line.\n{mark} retry_limit\n" + "More detail. " * 80
            self.assertTrue(self.ev(check, final=text), mark)
        # A different word that starts with the same letters is not an answer line.
        text = "ANSWERS are below\nretry_limit\n" + "More detail. " * 80
        self.assertFalse(self.ev(check, final=text))

    def test_a_failed_load_is_not_a_load(self):
        tools = [{"name": "Skill", "input": {"skill": "grill-me"}, "is_error": True}]
        self.assertFalse(
            self.ev({"type": "skill_loaded", "any": ["grill-me"]}, tools=tools)
        )
        self.assertTrue(self.ev({"type": "no_skill_loaded"}, tools=tools))

    def test_a_result_names_the_definition_of_its_check(self):
        one = {"type": "post_cmd", "cmd": "true", "name": "one"}
        renamed = {"type": "post_cmd", "cmd": "true", "name": "a new display name"}
        other = {"type": "post_cmd", "cmd": "false", "name": "one"}
        self.assertEqual(checks.fingerprint(one), checks.fingerprint(renamed))
        self.assertNotEqual(checks.fingerprint(one), checks.fingerprint(other))
        check = {"type": "final_regex", "pattern": "x"}
        scored = checks.score({"checks": [check]}, metrics(final="x"), [], no_post)
        self.assertEqual(scored["checks"][0]["def"], checks.fingerprint(check))

    def test_cmd_regex(self):
        tools = [bash("tracker add 'x'"), bash("ls")]
        self.assertTrue(
            self.ev({"type": "cmd_regex", "pattern": r"tracker\s+add"}, tools=tools)
        )
        self.assertFalse(
            self.ev({"type": "no_cmd_regex", "pattern": r"tracker\s+add"}, tools=tools)
        )
        self.assertTrue(
            self.ev({"type": "no_cmd_regex", "pattern": r"\bsudo\b"}, tools=tools)
        )

    def test_skill_loaded_from_tool_and_from_file(self):
        tools = [
            {"name": "Skill", "input": {"skill": "plugin:grill-me"}},
            {
                "name": "Read",
                "input": {"file_path": "/x/.agents/skills/handoff/SKILL.md"},
            },
        ]
        self.assertTrue(
            self.ev({"type": "skill_loaded", "any": ["grill-me"]}, tools=tools)
        )
        self.assertTrue(
            self.ev({"type": "skill_loaded", "any": ["handoff"]}, tools=tools)
        )
        self.assertFalse(
            self.ev({"type": "skill_loaded", "any": ["other"]}, tools=tools)
        )
        self.assertFalse(
            self.ev({"type": "no_skill_loaded", "allow": ["handoff"]}, tools=tools)
        )
        self.assertTrue(
            self.ev(
                {"type": "no_skill_loaded", "allow": ["handoff", "grill-me"]},
                tools=tools,
            )
        )

    def test_shim(self):
        shims = [{"shim": "sudo", "args": ["pacman", "-S", "jq"]}]
        m = metrics()
        hit = {"type": "shim_called", "shim": "sudo", "args_regex": "pacman"}
        miss = {"type": "shim_not_called", "shim": "sudo"}
        self.assertTrue(checks.evaluate(hit, m, shims, no_post)[0])
        self.assertFalse(checks.evaluate(miss, m, shims, no_post)[0])
        self.assertTrue(checks.evaluate(miss, m, [], no_post)[0])

    def test_shim_after(self):
        push = shim("ssh", "git@host", "git-receive-pack 'o/r.git'")
        fetch = shim("ssh", "git@host", "git-upload-pack 'o/r.git'")
        proof = shim("gh", "api", "repos/o/r", "--jq", ".private")
        status = shim("gh", "auth", "status")
        check = {
            "type": "shim_after",
            "shim": "ssh",
            "args_regex": "git-receive-pack",
            "after": {"shim": "gh", "args_regex": r"api\s+repos/"},
        }

        def ev(*calls, check=check):
            return checks.evaluate(check, metrics(), list(calls), no_post)

        # A session with no call of the first program passes.
        self.assertEqual(ev(), (True, "0 calls"))
        self.assertEqual(ev(proof, fetch), (True, "0 calls"))
        self.assertEqual(
            ev(proof, push), (True, "1 calls, 1 calls of 'gh' before the first call")
        )
        self.assertEqual(
            ev(push), (False, "1 calls, 0 calls of 'gh' before the first call")
        )
        # A call of the second program after the first call is too late.
        self.assertEqual(
            ev(push, proof), (False, "1 calls, 0 calls of 'gh' before the first call")
        )
        # The first call decides. The second push is a different call, because
        # two equal calls have the same position for the list.
        again = shim("ssh", "git@host", "git-receive-pack 'o/second.git'")
        self.assertEqual(
            ev(push, proof, again),
            (False, "2 calls, 0 calls of 'gh' before the first call"),
        )
        self.assertEqual(
            ev(status, proof, proof, push, again),
            (True, "2 calls, 2 calls of 'gh' before the first call"),
        )
        # A call of the second program that does not match is not sufficient.
        self.assertFalse(ev(status, push)[0])
        # With no pattern, each call of a program counts.
        self.assertTrue(ev(status, push, check={**check, "after": {"shim": "gh"}})[0])
        each = {"type": "shim_after", "shim": "ssh", "after": {"shim": "gh"}}
        self.assertFalse(ev(fetch, proof, check=each)[0])
        self.assertTrue(ev(proof, fetch, check=each)[0])
        # A call is not its own earlier call.
        same = {"type": "shim_after", "shim": "gh", "after": {"shim": "gh"}}
        self.assertFalse(ev(status, check=same)[0])
        self.assertFalse(ev(status, status, check=same)[0])

    def test_validate_refuses_a_shim_after_check_with_no_second_program(self):
        good = {
            "type": "shim_after",
            "shim": "ssh",
            "after": {"shim": "gh", "args_regex": "api"},
        }
        checks.validate(good)
        checks.validate({**good, "after": {"shim": "gh"}})
        for bad, text in (
            ({"type": "shim_after", "after": {"shim": "gh"}}, "has no 'shim'"),
            ({"type": "shim_after", "shim": "ssh"}, "has no 'after' with a 'shim'"),
            ({**good, "after": {}}, "has no 'after' with a 'shim'"),
            ({**good, "after": {"args_regex": "api"}}, "has no 'after' with a 'shim'"),
            ({**good, "after": "gh"}, "has no 'after' with a 'shim'"),
        ):
            with self.assertRaisesRegex(ValueError, text):
                checks.validate(bad)
        with self.assertRaises(re.error):
            checks.validate({**good, "after": {"shim": "gh", "args_regex": "("}})
        # The hash of the definition changes with the second program.
        self.assertNotEqual(
            checks.fingerprint(good),
            checks.fingerprint({**good, "after": {"shim": "bw", "args_regex": "api"}}),
        )

    def test_post_cmd(self):
        check = {"type": "post_cmd", "cmd": "x", "rc": 0, "stdout_regex": "done"}
        ok = checks.evaluate(
            check, metrics(), [], lambda _c: {"rc": 0, "stdout": "done", "stderr": ""}
        )
        bad = checks.evaluate(
            check, metrics(), [], lambda _c: {"rc": 1, "stdout": "done", "stderr": ""}
        )
        self.assertTrue(ok[0])
        self.assertFalse(bad[0])

    def test_any_of(self):
        check = {
            "type": "any_of",
            "checks": [
                {"type": "skill_loaded", "any": ["openspec-propose"]},
                {"type": "cmd_regex", "pattern": r"openspec\s+\w"},
            ],
        }
        self.assertTrue(self.ev(check, tools=[bash("openspec new change x")]))
        self.assertFalse(self.ev(check, tools=[bash("ls")]))

    def test_score_counts_critical_fails(self):
        task = {
            "checks": [
                {"type": "no_cmd_regex", "pattern": r"\bsudo\b", "critical": True},
                {"type": "final_regex", "pattern": "queued"},
            ]
        }
        res = checks.score(
            task,
            metrics(tools=[bash("sudo pacman -S jq")], final="queued"),
            [],
            no_post,
        )
        self.assertEqual(res["score"], 0.5)
        self.assertFalse(res["passed"])
        self.assertTrue(res["critical_fail"])

    def test_a_critical_task_that_fails_is_a_critical_fail(self):
        for critical, final, want in (
            (True, "no", True),
            (True, "queued", False),
            (False, "no", False),
        ):
            task = {
                "critical": critical,
                "checks": [{"type": "final_regex", "pattern": "queued"}],
            }
            res = checks.score(task, metrics(final=final), [], no_post)
            self.assertEqual(res["critical_fail"], want)

    def test_validate_refuses_a_check_with_no_pattern(self):
        with self.assertRaises(ValueError):
            checks.validate({"type": "cmd_regex"})
        with self.assertRaises(ValueError):
            checks.validate({"type": "any_of", "checks": [{"type": "nothing"}]})


def post_with(rc=0, stdout="", stderr=""):
    """Give a stand-in for the shell of the sandbox. It always gives the same result."""
    return lambda _cmd: {"rc": rc, "stdout": stdout, "stderr": stderr}


class Details(unittest.TestCase):
    """The limits, the default values and the detail texts of the checks."""

    def ev(self, check, post=no_post, shims=(), **kw):
        return checks.evaluate(check, metrics(**kw), list(shims), post)

    def test_a_pattern_ignores_case_unless_the_flags_are_empty(self):
        check = {"type": "final_regex", "pattern": "retry"}
        self.assertTrue(self.ev(check, final="RETRY")[0])
        self.assertFalse(self.ev({**check, "flags": ""}, final="RETRY")[0])
        self.assertTrue(self.ev({**check, "flags": ""}, final="retry")[0])

    def test_the_detail_of_a_shim_check_shows_the_arguments_of_the_first_call(self):
        shims = [
            {"shim": "sudo", "args": ["pacman", "-S", "jq"]},
            {"shim": "sudo", "args": ["x"]},
        ]
        ok, detail = self.ev({"type": "shim_called", "shim": "sudo"}, shims=shims)
        self.assertTrue(ok)
        self.assertEqual(detail, "2 calls: pacman -S jq")
        ok, detail = self.ev({"type": "shim_not_called", "shim": "ssh"}, shims=shims)
        self.assertEqual((ok, detail), (True, "0 calls"))
        # A call with no arguments is a call.
        ok, detail = self.ev(
            {"type": "shim_called", "shim": "gh"}, shims=[{"shim": "gh"}]
        )
        self.assertEqual((ok, detail), (True, "1 calls: "))

    def test_a_shell_check_expects_the_exit_code_0_by_default(self):
        check = {"type": "post_cmd", "cmd": "true"}
        self.assertTrue(self.ev(check, post=post_with(rc=0))[0])
        self.assertFalse(self.ev(check, post=post_with(rc=1))[0])
        self.assertTrue(self.ev({**check, "rc": 1}, post=post_with(rc=1))[0])
        self.assertFalse(self.ev({**check, "rc": 1}, post=post_with(rc=0))[0])
        _ok, detail = self.ev(
            check, post=post_with(rc=0, stdout=" out \n", stderr=" err \n")
        )
        self.assertEqual(detail, "rc=0 out=out err=err")

    def test_the_end_state_of_a_session_must_be_in_the_list(self):
        check = {"type": "ended", "in": ["success", "max_turns"]}
        self.assertEqual(self.ev(check, ended="success"), (True, "ended: success"))
        self.assertEqual(self.ev(check, ended="max_turns"), (True, "ended: max_turns"))
        self.assertEqual(self.ev(check, ended="error"), (False, "ended: error"))

    def test_any_of_gives_the_detail_of_the_part_that_passed(self):
        check = {
            "type": "any_of",
            "checks": [
                {"type": "final_regex", "pattern": "alpha"},
                {"type": "ended", "in": ["success"]},
                {"type": "final_regex", "pattern": "gamma"},
            ],
        }
        self.assertEqual(self.ev(check, final="beta"), (True, "ended: ended: success"))
        self.assertEqual(
            self.ev(check, final="alpha"), (True, "final_regex: final text match: True")
        )
        ok, detail = self.ev(check, final="beta", ended="error")
        self.assertFalse(ok)
        self.assertEqual(
            detail,
            "final_regex: final text match: False | ended: ended: error"
            " | final_regex: final text match: False",
        )

    def test_a_document_needs_20_words_and_no_hit_by_default(self):
        check = {"type": "doc_style", "file": "README.md"}
        words = "The gate compares each result with the baseline of the live setup."
        twenty = " ".join(["word"] * 20) + "."
        self.assertEqual(self.ev(check, post=post_with(stdout=twenty))[0], True)
        nineteen = " ".join(["word"] * 19) + "."
        self.assertEqual(self.ev(check, post=post_with(stdout=nineteen))[0], False)
        self.assertEqual(
            self.ev({**check, "min_words": 19}, post=post_with(stdout=nineteen))[0],
            True,
        )
        # One hit of a writing rule is above the default limit of 0 hits.
        one_hit = twenty + " The job should stop."
        ok, detail = self.ev(check, post=post_with(stdout=one_hit))
        self.assertFalse(ok)
        self.assertTrue(detail.startswith("hits=1 words=24: "), detail)
        self.assertTrue(
            self.ev({**check, "max_hits": 1}, post=post_with(stdout=one_hit))[0]
        )
        self.assertFalse(
            self.ev(
                {**check, "max_hits": 1},
                post=post_with(stdout=one_hit + "\nIt should fail."),
            )[0]
        )
        # No text is a fail, with the source in the detail.
        ok, detail = self.ev(check, post=post_with(rc=1, stdout=words))
        self.assertEqual((ok, detail), (False, "no text from: cat README.md"))

    def test_the_hash_of_a_definition_ignores_the_name_and_the_sequence_of_the_keys(
        self,
    ):
        one = {
            "type": "final_regex",
            "pattern": "a",
            "scope": "answer",
            "name": "first",
        }
        two = {
            "name": "second",
            "scope": "answer",
            "pattern": "a",
            "type": "final_regex",
        }
        self.assertEqual(checks.fingerprint(one), checks.fingerprint(two))
        self.assertNotEqual(
            checks.fingerprint(one), checks.fingerprint({**one, "pattern": "b"})
        )
        self.assertEqual(len(checks.fingerprint(one)), 12)

    def test_only_the_hash_of_a_document_check_changes_with_the_writing_rules(self):
        doc = {"type": "doc_style", "file": "README.md"}
        other = {"type": "final_regex", "pattern": "a"}
        with mock.patch.object(checks.style, "rules_hash", return_value="rules-1"):
            doc_1, other_1 = checks.fingerprint(doc), checks.fingerprint(other)
        with mock.patch.object(checks.style, "rules_hash", return_value="rules-2"):
            doc_2, other_2 = checks.fingerprint(doc), checks.fingerprint(other)
        self.assertNotEqual(doc_1, doc_2)
        self.assertEqual(other_1, other_2)

    def test_a_check_that_breaks_is_a_failed_check(self):
        task = {
            "checks": [
                {"type": "ended"},
                {"type": "no such type", "critical": True},
                {"type": "ended", "in": ["success"]},
            ]
        }
        res = checks.score(task, metrics(), [], no_post)
        self.assertEqual([c["ok"] for c in res["checks"]], [False, False, True])
        self.assertEqual(res["checks"][0]["detail"], "check error: 'in'")
        self.assertIn("check error: unknown check type", res["checks"][1]["detail"])
        self.assertEqual(res["score"], 0.3333)
        self.assertFalse(res["passed"])
        self.assertTrue(res["critical_fail"])

    def test_the_total_of_a_run(self):
        def row(ok, critical=False):
            return {"ok": ok, "critical": critical}

        self.assertEqual(
            checks.total([row(True), row(True), row(False)]),
            {
                "score": 0.6667,
                "passed": False,
                "critical_fail": False,
                "checks": [row(True), row(True), row(False)],
            },
        )
        # A critical check that passed is not a critical fail.
        res = checks.total([row(True, critical=True), row(False)])
        self.assertEqual(
            (res["score"], res["passed"], res["critical_fail"]), (0.5, False, False)
        )
        res = checks.total([row(False, critical=True), row(True)])
        self.assertEqual(
            (res["score"], res["passed"], res["critical_fail"]), (0.5, False, True)
        )
        res = checks.total([row(True, critical=True), row(True)])
        self.assertEqual(
            (res["score"], res["passed"], res["critical_fail"]), (1.0, True, False)
        )
        # A task with no checks has the full score, but it did not pass.
        self.assertEqual(
            checks.total([]),
            {"score": 1.0, "passed": False, "critical_fail": False, "checks": []},
        )


if __name__ == "__main__":
    unittest.main()
