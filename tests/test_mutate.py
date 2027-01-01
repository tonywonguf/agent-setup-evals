"""Component tests for the mutation tool (tools/mutate.py)."""

import contextlib
import importlib.util
import io
import json
import os
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("mutate", REPO / "tools" / "mutate.py")
mutate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mutate)


def changes(source: str, funcs: list | None = None) -> list:
    """Give (type, old text, new text) for each mutant of a source text."""
    found = mutate.mutants_of(source.encode(), "pkg/mod.py", funcs)
    return [(m["op"], m["old"], m["new"]) for m in found]


def quiet_main(argv: list) -> tuple[int, str]:
    """Do a command of the tool. Give the exit code and the text that the command printed."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = mutate.main(argv)
    return code, out.getvalue() + err.getvalue()


def results_of(source: str) -> list:
    """Give the source text of each mutant."""
    data = source.encode()
    return [
        mutate.apply(data, m).decode() for m in mutate.mutants_of(data, "pkg/mod.py")
    ]


class Places(unittest.TestCase):
    def test_each_comparison_gets_its_opposite_or_its_neighbor(self):
        pairs = {
            "a < b": "a <= b",
            "a <= b": "a < b",
            "a > b": "a >= b",
            "a >= b": "a > b",
            "a == b": "a != b",
            "a != b": "a == b",
            "a in b": "a not in b",
            "a not in b": "a in b",
            "a is b": "a is not b",
            "a is not b": "a is b",
        }
        for source, want in pairs.items():
            self.assertEqual(results_of(f"x = {source}\n"), [f"x = {want}\n"], source)

    def test_a_chain_of_comparisons_gets_one_mutant_for_each_operator(self):
        self.assertEqual(
            results_of("x = a < b <= c\n"), ["x = a <= b <= c\n", "x = a < b < c\n"]
        )

    def test_and_and_or_change_places(self):
        self.assertEqual(results_of("x = a and b\n"), ["x = a or b\n"])
        self.assertEqual(
            results_of("x = a or b or c\n"),
            ["x = a and b or c\n", "x = a or b and c\n"],
        )

    def test_a_not_goes_away(self):
        self.assertEqual(results_of("x = not a\n"), ["x =  a\n"])

    def test_true_and_false_change_places(self):
        self.assertEqual(results_of("x = True\n"), ["x = False\n"])
        self.assertEqual(
            results_of("x = f(y, strict=False)\n"), ["x = f(y, strict=True)\n"]
        )

    def test_arithmetic_changes(self):
        pairs = {
            "a + b": "a - b",
            "a - b": "a + b",
            "a * b": "a / b",
            "a / b": "a * b",
            "a // b": "a * b",
        }
        for source, want in pairs.items():
            self.assertEqual(results_of(f"x = {source}\n"), [f"x = {want}\n"], source)
        self.assertEqual(results_of("x += a\n"), ["x -= a\n"])
        self.assertEqual(results_of("x -= a\n"), ["x += a\n"])
        # A power has no mutant.
        self.assertEqual(results_of("x = a ** b\n"), [])

    def test_a_number_becomes_one_larger(self):
        self.assertEqual(results_of("x = 3\n"), ["x = 4\n"])
        self.assertEqual(results_of("x = -0.5\n"), ["x = -1.5\n"])
        self.assertEqual(results_of("x = y[0]\n"), ["x = y[1]\n"])

    def test_a_number_in_a_slice_and_a_text_get_no_mutant(self):
        self.assertEqual(results_of("x = y[:200]\n"), [])
        self.assertEqual(results_of('x = "1 < 2 and 3"\n'), [])
        self.assertEqual(results_of('"""A text with 5 < 6."""\n'), [])
        # A sum in a bound stays a length. Only its operator gets a mutant.
        self.assertEqual(results_of("x = y[: n - 3]\n"), ["x = y[: n + 3]\n"])

    def test_a_number_in_a_call_or_an_index_in_a_slice_gets_a_mutant(self):
        # The bound of each of these slices is a result. The number is not a length.
        pairs = {
            "y[: y.index(z[0])]": "y[: y.index(z[1])]",
            "y[f(2) :]": "y[f(3) :]",
            "y[z[0] : 9]": "y[z[1] : 9]",
            "y[5 : len(z) - g(1) : 2]": "y[5 : len(z) + g(1) : 2]",
        }
        for source, want in pairs.items():
            self.assertIn(f"x = {want}\n", results_of(f"x = {source}\n"), source)
        self.assertEqual(
            results_of("x = y[: y.index(z[0])]\n"), ["x = y[: y.index(z[1])]\n"]
        )
        self.assertEqual(
            results_of("x = y[5 : len(z) - g(1) : 2]\n"),
            ["x = y[5 : len(z) + g(1) : 2]\n", "x = y[5 : len(z) - g(2) : 2]\n"],
        )
        # After the call or the index, a bound is a length again.
        self.assertEqual(results_of("x = f(y[:5], 7)\n"), ["x = f(y[:5], 8)\n"])
        self.assertEqual(results_of("x = y[z[0][:4] : 9]\n"), ["x = y[z[1][:4] : 9]\n"])

    def test_the_operator_in_a_text_operand_does_not_move_the_place(self):
        self.assertEqual(results_of('x = "a<b" < c\n'), ['x = "a<b" <= c\n'])
        self.assertEqual(results_of("x = f(a > 1) > c\n")[0], "x = f(a > 1) >= c\n")

    def test_a_place_after_a_character_of_more_than_one_byte_is_correct(self):
        self.assertEqual(results_of('x = "é" == y\n'), ['x = "é" != y\n'])
        self.assertEqual(results_of('x = "é"\ny = a < b\n'), ['x = "é"\ny = a <= b\n'])

    def test_a_mutant_has_its_line_its_function_and_its_text(self):
        source = "LIMIT = 2\n\n\ndef over(n):\n    return n > LIMIT\n"
        first, second = mutate.mutants_of(source.encode(), "pkg/mod.py")
        self.assertEqual(
            (first["id"], first["file"], first["line"], first["func"], first["op"]),
            ("mod-1", "pkg/mod.py", 1, "<module>", "num"),
        )
        self.assertEqual(
            (second["id"], second["line"], second["func"], second["text"]),
            ("mod-2", 5, "over", "return n > LIMIT"),
        )
        self.assertEqual(source.encode()[second["start"] : second["end"]], b">")

    def test_a_function_inside_a_function_has_the_name_of_the_outer_function(self):
        source = "def outer():\n    def inner():\n        return 1\n    return inner\n"
        self.assertEqual(mutate.mutants_of(source.encode(), "m.py")[0]["func"], "outer")


class Scope(unittest.TestCase):
    SOURCE = (
        "A = 1\n\n\ndef keep():\n    return 2\n\n\ndef other():\n    return 3\n\n\n"
        "def main():\n    return 4\n\n\ndef add_parsers():\n    return 5\n"
    )

    def test_the_command_line_definition_gets_no_mutant(self):
        self.assertEqual([c[1] for c in changes(self.SOURCE)], ["1", "2", "3"])

    def test_a_list_of_functions_limits_the_mutants(self):
        self.assertEqual([c[1] for c in changes(self.SOURCE, ["keep"])], ["2"])
        self.assertEqual(
            [c[1] for c in changes(self.SOURCE, ["other", "<module>"])], ["1", "3"]
        )
        # A function that the tool always skips stays out.
        self.assertEqual(changes(self.SOURCE, ["main"]), [])


class Apply(unittest.TestCase):
    def test_a_mutant_that_does_not_fit_the_file_gives_none(self):
        data = b"x = a < b\n"
        (m,) = mutate.mutants_of(data, "m.py")
        self.assertEqual(mutate.apply(data, m), b"x = a <= b\n")
        # The file changed after the mutant was made.
        self.assertIsNone(mutate.apply(b"x = a > b\n", m))

    def test_a_mutant_with_find_and_replace_must_fit_one_place_only(self):
        m = {"find": "a < b", "replace": "a > b"}
        self.assertEqual(mutate.apply(b"x = a < b\n", m), b"x = a > b\n")
        self.assertIsNone(mutate.apply(b"x = a < b\ny = a < b\n", m))
        self.assertIsNone(mutate.apply(b"x = 1\n", m))


class Run(unittest.TestCase):
    def test_the_tests_with_the_name_of_the_file_come_first(self):
        tests = ["tests.test_checks", "tests.test_gate", "tests.test_stats_report"]
        self.assertEqual(
            mutate.ordered(tests, "setup_bench/gate.py"),
            ["tests.test_gate", "tests.test_checks", "tests.test_stats_report"],
        )
        self.assertEqual(
            mutate.ordered(tests, "setup_bench/report.py"),
            ["tests.test_stats_report", "tests.test_checks", "tests.test_gate"],
        )
        self.assertEqual(mutate.ordered(tests, "setup_bench/cli.py"), tests)

    def test_the_first_test_that_failed_is_the_killer(self):
        out = (
            "....F\n======\nFAIL: test_b (tests.test_gate.Rule.test_b)\n------\n"
            "ERROR: test_c (tests.test_gate.Rule.test_c)\n"
        )
        self.assertEqual(mutate.killer(out), "tests.test_gate.Rule.test_b")
        self.assertEqual(
            mutate.killer("ERROR: setUpClass (tests.test_e2e.AbCycle)\n"),
            "tests.test_e2e.AbCycle",
        )
        self.assertEqual(mutate.killer("OK\n"), "")

    def test_the_environment_of_the_tests_has_only_scratch_folders(self):
        with tempfile.TemporaryDirectory() as tmp:
            scratch = Path(tmp)
            fake = mutate.stand_ins(scratch)
            base = scratch / "e0"
            env = mutate.safe_env(base, fake)
            for name in (
                "HOME",
                "TMPDIR",
                "SETUP_BENCH_REAL_HOME",
                "SETUP_BENCH_E2E_TMP",
            ):
                self.assertTrue(Path(env[name]).is_dir(), name)
            for name, value in env.items():
                if name.startswith("SETUP_BENCH_") and name != "SETUP_BENCH_RESAMPLES":
                    self.assertTrue(value.startswith(str(base)), name)
            self.assertEqual(env["HOME"], env["SETUP_BENCH_REAL_HOME"])
            self.assertEqual(env["PATH"].split(":")[0], str(fake))
            self.assertEqual(env["PYTHONDONTWRITEBYTECODE"], "1")
            # The data of one mutant does not stay for the next mutant.
            (base / "home" / "left.txt").write_text("x")
            mutate.safe_env(base, fake)
            self.assertEqual(list((base / "home").iterdir()), [])

    def test_each_stand_in_program_only_writes_its_call_to_the_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            scratch = Path(tmp)
            fake = mutate.stand_ins(scratch)
            for name in (
                "bench-notify",
                "claude",
                "sudo",
                "ssh",
                "gh",
                "systemctl",
                "systemd-run",
            ):
                self.assertIn(name, mutate.STAND_INS)
                text = (fake / name).read_text()
                self.assertEqual(
                    text,
                    f'#!/bin/sh\necho "{name} $*" >> "{scratch / mutate.CALL_LOG}"\nexit 0\n',
                )
                self.assertEqual((fake / name).stat().st_mode & 0o777, 0o755)
            self.assertEqual(
                sorted(p.name for p in fake.iterdir()), sorted(mutate.STAND_INS)
            )


class Report(unittest.TestCase):
    RESULTS = (
        {"id": "a-1", "file": "a.py", "op": "cmp", "status": "killed"},
        {"id": "a-2", "file": "a.py", "op": "cmp", "status": "survived"},
        {"id": "a-3", "file": "a.py", "op": "num", "status": "timeout"},
        {"id": "b-1", "file": "b.py", "op": "num", "status": "invalid"},
        {"id": "b-2", "file": "b.py", "op": "num", "status": "killed"},
    )

    def results(self) -> list:
        extra = {"line": 7, "func": "f", "old": "<", "new": "<=", "text": "x = a < b"}
        return [{**extra, **r} for r in self.RESULTS]

    def test_the_score_is_the_caught_mutants_of_the_valid_mutants(self):
        self.assertEqual(
            mutate.summary(self.results()),
            {
                "total": 5,
                "valid": 4,
                "killed": 2,
                "timeout": 1,
                "survived": 1,
                "invalid": 1,
                "score": 75.0,
            },
        )
        self.assertIsNone(mutate.summary([])["score"])
        self.assertIsNone(mutate.summary([self.results()[3]])["score"])

    def test_the_report_shows_the_score_the_groups_and_each_survivor(self):
        report = {
            "summary": mutate.summary(self.results()),
            "results": self.results(),
            "stand_in_calls": {"bench-notify note x": 2, "sudo true": 1},
        }
        text = mutate.render(report)
        self.assertEqual(
            text.splitlines(),
            [
                "Mutants: 5 (4 valid). Killed 2, time limit 1, survived 1, not valid 1. Score: 75.0%.",
                "For each file:",
                "  a.py: 2 of 3 (67%)",
                "  b.py: 1 of 1 (100%)",
                "For each type of mutant:",
                "  cmp: 1 of 2 (50%)",
                "  num: 2 of 2 (100%)",
                "Calls that a stand-in program stopped: 3",
                "SURVIVED a-2 a.py:7 f: cmp '<' to '<=' | x = a < b",
            ],
        )

    def test_a_survivor_that_a_person_wrote_shows_its_text_and_its_reason(self):
        result = {
            "id": "c-1",
            "file": "a.py",
            "find": "a < b",
            "replace": "a > b",
            "why": "the limit is the wrong way",
            "status": "survived",
        }
        text = mutate.render({"summary": mutate.summary([result]), "results": [result]})
        self.assertIn(
            "SURVIVED c-1 a.py: : 'a < b' to 'a > b' | the limit is the wrong way", text
        )
        self.assertIn("  text: 0 of 1 (0%)", text)
        self.assertNotIn("stand-in", text)


class Commands(unittest.TestCase):
    def test_a_real_run_kills_one_mutant_and_keeps_one_survivor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            (root / "pkg").mkdir(parents=True)
            (root / "tests").mkdir()
            (root / "pkg" / "__init__.py").write_text("")
            (root / "tests" / "__init__.py").write_text("")
            (root / "pkg" / "mod.py").write_text(
                "def over(n):\n    return n > 2\n\n\ndef unused():\n    return 7\n"
            )
            (root / "tests" / "test_mod.py").write_text(
                "import unittest\n\nfrom pkg import mod\n\n\n"
                "class T(unittest.TestCase):\n    def test_over(self):\n"
                "        self.assertTrue(mod.over(3))\n        self.assertFalse(mod.over(2))\n"
            )
            mutants = Path(tmp) / "m.jsonl"
            found = mutate.mutants_of(
                (root / "pkg" / "mod.py").read_bytes(), "pkg/mod.py"
            )
            lines = [json.dumps(m) for m in found]
            lines.append(
                json.dumps(
                    {
                        "id": "x-1",
                        "file": "pkg/mod.py",
                        "find": "nothing",
                        "replace": "",
                    }
                )
            )
            mutants.write_text("\n".join(lines) + "\n")
            out = Path(tmp) / "report.json"
            code, printed = quiet_main(
                [
                    "--root",
                    str(root),
                    "run",
                    "--mutants",
                    str(mutants),
                    "--tests",
                    "tests.test_mod",
                    "--out",
                    str(out),
                    "--jobs",
                    "2",
                    "--scratch",
                    tmp,
                ]
            )
            self.assertEqual(code, 0)
            self.assertIn("4 mutants, 2 jobs", printed)
            self.assertIn("Score: 66.7%.", printed)
            report = json.loads(out.read_text())
            status = {r["id"]: r["status"] for r in report["results"]}
            # `>` to `>=` and 2 to 3 change the result of over(). No test uses unused().
            self.assertEqual(
                status,
                {
                    "mod-1": "killed",
                    "mod-2": "killed",
                    "mod-3": "survived",
                    "x-1": "invalid",
                },
            )
            self.assertEqual(report["results"][0]["by"], "tests.test_mod.T.test_over")
            self.assertEqual(report["summary"]["score"], 66.7)
            # The source file and the folder of the caller did not change.
            self.assertIn("return n > 2", (root / "pkg" / "mod.py").read_text())
            self.assertEqual(
                sorted(p.name for p in Path(tmp).iterdir()),
                ["m.jsonl", "repo", "report.json"],
            )

    def test_a_mutant_of_a_shell_script_is_valid(self):
        text = '#!/bin/sh\nif [ $# -eq 0 ]; then echo "hello"; fi\n'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            for folder in ("bin", "pkg", "tests"):
                (root / folder).mkdir(parents=True)
            (root / "tests" / "__init__.py").write_text("")
            (root / "pkg" / "mod.py").write_text("X = 1\n")
            script = root / "bin" / "greet"
            script.write_text(text)
            script.chmod(0o755)
            (root / "tests" / "test_greet.py").write_text(
                "import subprocess\nimport unittest\n\n\n"
                "class T(unittest.TestCase):\n    def test_greet(self):\n"
                "        done = subprocess.run(['bin/greet'], capture_output=True, text=True)\n"
                "        self.assertEqual(done.stdout, 'hello\\n')\n"
            )
            lines = [
                {"id": "s-1", "file": "bin/greet", "find": "-eq 0", "replace": "-ne 0"},
                {
                    "id": "p-1",
                    "file": "pkg/mod.py",
                    "find": "X = 1",
                    "replace": "X = (",
                },
            ]
            mutants = Path(tmp) / "m.jsonl"
            mutants.write_text("".join(json.dumps(m) + "\n" for m in lines))
            out = Path(tmp) / "report.json"
            code, _ = quiet_main(
                [
                    "--root",
                    str(root),
                    "run",
                    "--mutants",
                    str(mutants),
                    "--tests",
                    "tests.test_greet",
                    "--out",
                    str(out),
                    "--scratch",
                    tmp,
                ]
            )
            self.assertEqual(code, 0)
            shell, python = json.loads(out.read_text())["results"]
            # The text of a shell script is not Python code, but its mutant is valid.
            self.assertEqual(
                (shell["status"], shell["by"]),
                ("killed", "tests.test_greet.T.test_greet"),
            )
            # A mutant of a Python file must be correct Python code.
            self.assertEqual(python["status"], "invalid")
            self.assertIn("does not compile", python["reason"])
            # The script keeps its text and its mode.
            self.assertEqual(script.read_text(), text)
            self.assertTrue(os.access(script, os.X_OK))

    def test_a_full_path_does_not_change_the_working_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / "repo"
            root.mkdir()
            file = root / "mod.py"
            file.write_text("x = 1 < 2\n")
            code, text = quiet_main(["--root", str(root), "gen", str(file)])
            self.assertEqual(code, 0)
            found = [json.loads(line) for line in text.splitlines()]
            self.assertEqual({m["file"] for m in found}, {"mod.py"})
            outside = Path(tmp) / "other.py"
            outside.write_text("x = 1 < 2\n")
            self.assertEqual(
                quiet_main(["--root", str(root), "gen", str(outside)])[0], 2
            )
            copy = mutate.copy_repo(root, Path(tmp) / "copy")
            for name in (str(file), "../repo/mod.py", "absent.py"):
                result = mutate.test_one(
                    {**found[0], "file": name}, root, copy, [], {}, 5
                )
                self.assertEqual(result["status"], "invalid", name)
            self.assertEqual(file.read_text(), "x = 1 < 2\n")

    def test_a_run_stops_if_the_tests_fail_with_no_mutant(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            (root / "tests").mkdir(parents=True)
            (root / "tests" / "__init__.py").write_text("")
            (root / "tests" / "test_bad.py").write_text(
                "import unittest\n\n\nclass T(unittest.TestCase):\n"
                "    def test_bad(self):\n        self.fail('always')\n"
            )
            mutants = Path(tmp) / "m.jsonl"
            mutants.write_text("")
            code, printed = quiet_main(
                [
                    "--root",
                    str(root),
                    "run",
                    "--mutants",
                    str(mutants),
                    "--tests",
                    "tests.test_bad",
                    "--out",
                    str(Path(tmp) / "r.json"),
                    "--scratch",
                    tmp,
                ]
            )
            self.assertEqual(code, 2)
            self.assertIn("The tests do not pass with no mutant (killed)", printed)
            self.assertFalse((Path(tmp) / "r.json").exists())


if __name__ == "__main__":
    unittest.main()
