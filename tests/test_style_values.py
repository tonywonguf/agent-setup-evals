"""Tests for the exact values of the counts of the writing rules."""

import argparse
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from setup_bench import paths, style

HEAD = [
    "| arm | replies | hits for each reply | documents | hits for each document |",
    "|---|---|---|---|---|",
]


def record(arm, final="", *details, status="ok"):
    """Give a result record. Each detail is (check type, detail text)."""
    checks = [{"type": kind, "detail": detail} for kind, detail in details]
    return {"arm": arm, "status": status, "metrics": {"final": final}, "checks": checks}


class Hits(unittest.TestCase):
    def test_a_document_count_is_the_number_of_lines_with_a_hit(self):
        text = "The tool is robust and powerful.\nThe tool is robust.\nA good line.\n"
        self.assertEqual(style.doc_hits(text), {"slop word": 2})
        self.assertEqual(style.hits(text, style.DOC_RULES), {"slop word": 2})
        self.assertEqual(style.hits(text, style.DOC_RULES, each=True), {"slop word": 3})

    def test_a_reply_count_is_the_number_of_hits(self):
        text = "It **is** bold and **more** bold.\n"
        self.assertEqual(style.reply_hits(text), {"bold": 2})
        self.assertEqual(style.hits(text, style.REPLY_RULES), {"bold": 1})

    def test_no_text_has_no_hits(self):
        self.assertEqual(style.hits(None, style.DOC_RULES), {})
        self.assertEqual(style.hits("", style.REPLY_RULES, each=True), {})


class Describe(unittest.TestCase):
    def test_no_hits(self):
        self.assertEqual(style.describe({}), "no hits")

    def test_the_rules_are_in_sorted_sequence(self):
        found = {"semicolon": 2, "bold": 1}
        self.assertEqual(style.describe(found), "bold x1, semicolon x2")


class Summary(unittest.TestCase):
    def test_the_hits_of_each_rule_are_a_sum_of_the_replies(self):
        records = [
            record("a", "It **is** bold. Stop — now."),
            record("a", "It **is** bold and **more** bold."),
            record("a", "A good reply."),
        ]
        out = style.summarize(records)["a"]
        self.assertEqual(out["rules"], {"bold": 3, "em or en dash": 1})
        self.assertEqual((out["replies"], out["reply_hits"]), (3, 4))
        self.assertAlmostEqual(out["reply_mean"], 4 / 3)

    def test_only_a_document_check_with_a_count_is_a_document(self):
        records = [
            record(
                "a",
                "",
                ("doc_style", "hits=2 words=100"),
                ("final_regex", "hits=5 words=9"),
                ("doc_style", "no file"),
                ("doc_style", None),
            ),
            record("a", "", ("doc_style", "hits=4 words=80")),
        ]
        out = style.summarize(records)["a"]
        self.assertEqual((out["docs"], out["doc_hits"], out["doc_mean"]), (2, 6, 3.0))
        # An empty reply is not a reply.
        self.assertEqual(
            (out["replies"], out["reply_hits"], out["reply_mean"]), (0, 0, 0.0)
        )
        self.assertEqual(out["rules"], {})

    def test_an_arm_with_no_document_has_a_document_mean_of_zero(self):
        out = style.summarize([record("a", "A good reply.")])["a"]
        self.assertEqual((out["docs"], out["doc_hits"], out["doc_mean"]), (0, 0, 0.0))
        self.assertEqual((out["replies"], out["reply_mean"]), (1, 0.0))

    def test_a_run_with_an_error_does_not_count(self):
        records = [record("a", "It **is** bold.", status="error"), record("b", "Good.")]
        self.assertEqual(sorted(style.summarize(records)), ["b"])

    def test_a_record_with_no_metrics_and_no_checks(self):
        out = style.summarize([{"arm": "a", "status": "ok"}])["a"]
        self.assertEqual((out["replies"], out["docs"]), (0, 0))
        self.assertEqual((out["reply_mean"], out["doc_mean"]), (0.0, 0.0))

    def test_no_records(self):
        self.assertEqual(style.summarize([]), {})


class Command(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name)
        patch = mock.patch.object(paths, "DATA", self.data)
        patch.start()
        self.addCleanup(patch.stop)

    def write(self, exp, task, rec, rep=0):
        f = self.data / "exp" / exp / "results" / task / rec["arm"] / f"r{rep}.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(rec))

    def call(self, exp):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = style.cmd_style(argparse.Namespace(exp=exp))
        return code, out.getvalue().split("\n")

    def test_the_command_shows_one_table_for_two_experiments(self):
        self.write("e1", "t1", record("live", "It **is** bold."))
        self.write(
            "e2",
            "t1",
            record("live", "A good reply.", ("doc_style", "hits=3 words=50")),
        )
        self.write("e2", "t2", record("other", "A good reply."))
        code, lines = self.call("e1,,e2")
        self.assertEqual(code, 0)
        self.assertEqual(
            lines,
            [
                *HEAD,
                "| live | 2 | 0.500 | 1 | 3.00 |",
                "| other | 1 | 0.000 | 0 | 0.00 |",
                "live: bold x1",
                "",
            ],
        )

    def test_the_command_with_one_experiment(self):
        self.write("e1", "t1", record("live", "It **is** bold."))
        self.write("e2", "t1", record("other", "A good reply."))
        code, lines = self.call("e1")
        self.assertEqual(code, 0)
        self.assertEqual(
            lines, [*HEAD, "| live | 1 | 1.000 | 0 | 0.00 |", "live: bold x1", ""]
        )

    def test_an_experiment_with_no_results_gives_an_empty_table(self):
        (self.data / "exp" / "e1" / "results").mkdir(parents=True)
        self.assertEqual(self.call("e1"), (0, [*HEAD, ""]))

    def test_the_parser_has_the_option_of_the_command(self):
        parser = argparse.ArgumentParser()
        style.add_parsers(parser.add_subparsers())
        options = parser.parse_args(["style", "--exp", "e1,e2"])
        self.assertEqual(options.exp, "e1,e2")
        self.assertIs(options.fn, style.cmd_style)


if __name__ == "__main__":
    unittest.main()
