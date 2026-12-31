"""Tests for the count of the breaks of the writing rules."""

import contextlib
import importlib.util
import io
import tempfile
import unittest
from pathlib import Path

from setup_bench import checks, style

BAD = """# Notes

It's **important** that you should check the job; it has been stuck before.
The tool is robust -- it could fail, making the index bad.

```sh
echo "it's fine; should not count"
```

Use `don't` in code spans without a hit.
"""

GOOD = """# Restart the sync job

1. Make sure that no backup operates: `pgrep -f restic` shows no process.
2. Restart the job with `systemctl --user restart sync.service`.

Do not restart the job during a backup. The restart can damage the index.
"""

SCRIPT = Path.home() / ".claude/skills/simple-english/scripts/slop-check.py"


class Hits(unittest.TestCase):
    def test_document_rules(self):
        found = style.doc_hits(BAD)
        for rule in (
            "contraction",
            "bold",
            "modal",
            "semicolon",
            "present perfect",
            "slop word",
            "em or en dash",
            "'-ing' after a comma",
        ):
            self.assertIn(rule, found, rule)
        self.assertEqual(found["modal"], 2)

    def test_code_is_not_text(self):
        self.assertEqual(style.doc_hits("```\nit's; should\n```\n`don't`\n"), {})

    def test_a_good_text_has_no_hits(self):
        self.assertEqual(style.doc_hits(GOOD), {})
        self.assertEqual(style.reply_hits(GOOD), {})

    def test_reply_rules_are_a_part_of_the_document_rules(self):
        found = style.reply_hits(BAD)
        self.assertEqual(sorted(found), ["bold", "contraction", "em or en dash"])
        self.assertNotIn("modal", found)

    def test_the_reply_count_does_not_change_with_the_line_ends(self):
        one = style.reply_hits("**A** and **B**, and it's done")
        two = style.reply_hits("**A** and\n**B**, and\nit's done")
        self.assertEqual(one, two)
        self.assertEqual(one, {"bold": 2, "contraction": 1})

    def test_words(self):
        self.assertEqual(style.words("Restart the job. It is safe."), 6)

    @unittest.skipUnless(SCRIPT.is_file(), "the skill script is not on this computer")
    def test_the_count_is_the_same_as_the_script_of_the_skill(self):
        spec = importlib.util.spec_from_file_location("slop_check", SCRIPT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for text in (BAD, GOOD):
            with tempfile.NamedTemporaryFile("w", suffix=".md") as f:
                f.write(text)
                f.flush()
                with (
                    contextlib.redirect_stdout(io.StringIO()),
                    contextlib.redirect_stderr(io.StringIO()) as err,
                ):
                    mod.main(["slop-check.py", f.name])
            script_hits = int(err.getvalue().split()[0])
            self.assertEqual(sum(style.doc_hits(text).values()), script_hits)


class DocCheck(unittest.TestCase):
    def run_check(self, text, rc=0, **more):
        check = {"type": "doc_style", "file": "/x/README.md", **more}
        seen = []

        def post(cmd):
            seen.append(cmd)
            return {"rc": rc, "stdout": text, "stderr": ""}

        ok, detail = checks.evaluate(check, {"tools": []}, [], post)
        return ok, detail, seen

    def test_a_good_document_passes(self):
        ok, detail, seen = self.run_check(GOOD)
        self.assertTrue(ok, detail)
        self.assertTrue(detail.startswith("hits=0 words="))
        self.assertEqual(seen, ["cat /x/README.md"])

    def test_a_bad_document_fails_and_the_detail_has_the_count(self):
        ok, detail, _seen = self.run_check(BAD, max_hits=2)
        self.assertFalse(ok)
        self.assertRegex(detail, r"^hits=\d+ words=\d+: ")

    def test_a_short_document_fails(self):
        self.assertFalse(self.run_check("Restart it.")[0])

    def test_no_file_fails(self):
        self.assertFalse(self.run_check("", rc=1)[0])

    def test_the_text_can_come_from_a_command(self):
        check = {"type": "doc_style", "cmd": "git log -1 --format=%B", "min_words": 3}
        ok, _detail = checks.evaluate(
            check,
            {"tools": []},
            [],
            lambda cmd: {
                "rc": 0,
                "stdout": "Add the retry loop to fetch",
                "stderr": "",
            },
        )
        self.assertTrue(ok)
        with self.assertRaises(ValueError):
            checks.validate({"type": "doc_style"})


class Summary(unittest.TestCase):
    def test_means_for_each_arm(self):
        def rec(arm, final, detail=None):
            checks_ = (
                [{"type": "doc_style", "detail": detail, "ok": True}] if detail else []
            )
            return {
                "arm": arm,
                "status": "ok",
                "metrics": {"final": final},
                "checks": checks_,
            }

        out = style.summarize(
            [
                rec("live", "The answer is **42**.", "hits=3 words=90: modal x3"),
                rec("live", "The answer is 42.", "hits=1 words=80: bold x1"),
                rec("new", "It's 42."),
                {"arm": "new", "status": "infra_error"},
            ]
        )
        self.assertEqual(out["live"]["reply_mean"], 0.5)
        self.assertEqual(out["live"]["doc_mean"], 2.0)
        self.assertEqual(out["new"]["reply_mean"], 1.0)
        self.assertEqual(out["new"]["docs"], 0)


if __name__ == "__main__":
    unittest.main()
