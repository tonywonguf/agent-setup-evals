"""Tests for the loader of the task files and for the fixtures."""

import collections
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from setup_bench import paths, sandbox, tasks

REPO = Path(__file__).resolve().parent.parent
CHECK = {"type": "final_regex", "pattern": "done"}
GIT_ENV = {
    "GIT_AUTHOR_NAME": "test",
    "GIT_AUTHOR_EMAIL": "test@example.invalid",
    "GIT_COMMITTER_NAME": "test",
    "GIT_COMMITTER_EMAIL": "test@example.invalid",
    "GIT_CONFIG_GLOBAL": "/dev/null",
    "GIT_CONFIG_NOSYSTEM": "1",
}


class Folders(unittest.TestCase):
    """A folder for the task files and a folder for the cache."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.tasks = self.root / "tasks"
        self.tasks.mkdir()
        self.cache = self.root / "cache" / "setup-bench"
        for name, value in (("TASKS", self.tasks), ("CACHE", self.cache)):
            patch = mock.patch.object(paths, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def tier(self, name: str, task_list: list, **more) -> None:
        (self.tasks / f"{name}.json").write_text(
            json.dumps({"tier": name, "tasks": task_list, **more})
        )


class LoadTier(Folders):
    def test_a_task_gets_the_default_values(self):
        self.tier("lookup", [{"id": "a", "prompt": "Say done.", "checks": [CHECK]}])
        task = tasks.load_tier("lookup")["tasks"][0]
        want = {
            "id": "a",
            "prompt": "Say done.",
            "checks": [CHECK],
            "tier": "lookup",
            "setup": [],
            "fixtures": [],
            "max_turns": 25,
            "timeout_s": 600,
            "gate": False,
            "critical": False,
            "kind": "session",
        }
        self.assertEqual(task, want)

    def test_the_definition_has_a_hash_for_the_session_and_one_for_the_score(self):
        one = {**tasks.DEFAULTS, "id": "a", "prompt": "p", "fixtures": ["f"]}
        one["checks"] = [{**CHECK, "name": "n"}]
        fixtures = {"f": {"rev": "1"}, "other": {"rev": "1"}}
        first = tasks.definition(one, fixtures)
        new = [{**CHECK, "critical": True}]
        for changes, files, same in (
            ({"prompt": "q"}, {}, {"checks"}),
            ({"timeout_s": 1}, {}, {"checks"}),
            ({}, {"f": {"rev": "2"}}, {"checks"}),
            ({"checks": new}, {}, {"run"}),
            ({"critical": True}, {}, {"run"}),
            ({"gate": True, "checks": [CHECK]}, {"other": 2}, {"run", "checks"}),
        ):
            got = tasks.definition({**one, **changes}, {**fixtures, **files})
            self.assertEqual({k for k in first if got[k] == first[k]}, same, changes)

    def test_the_values_of_the_file_and_of_the_task_come_before_the_defaults(self):
        one = {"id": "a", "prompt": "p", "checks": [CHECK], "timeout_s": 30}
        self.tier("lookup", [one], defaults={"max_turns": 9, "timeout_s": 60})
        task = tasks.load_tier("lookup")["tasks"][0]
        self.assertEqual((task["max_turns"], task["timeout_s"]), (9, 30))

    def test_only_a_task_of_the_context_tier_can_have_no_checks(self):
        self.tier("context", [{"id": "c", "prompt": "p"}])
        self.assertEqual(tasks.load_tier("context")["tasks"][0]["checks"], [])
        self.tier("lookup", [{"id": "a", "prompt": "p"}])
        with self.assertRaisesRegex(tasks.TaskError, "task 'a' has no checks"):
            tasks.load_tier("lookup")

    def test_errors_of_a_task_file(self):
        with self.assertRaisesRegex(tasks.TaskError, "no task file"):
            tasks.load_tier("absent")
        self.tier("lookup", [{"id": "a", "checks": [CHECK]}])
        with self.assertRaisesRegex(tasks.TaskError, "a task has no 'prompt'"):
            tasks.load_tier("lookup")
        both = {"id": "a", "prompt": "p", "checks": [CHECK]}
        self.tier("lookup", [both, both])
        with self.assertRaisesRegex(tasks.TaskError, "task id 'a' occurs two times"):
            tasks.load_tier("lookup")
        self.tier("lookup", [{**both, "checks": [{"type": "no such type"}]}])
        with self.assertRaisesRegex(tasks.TaskError, "task 'a': "):
            tasks.load_tier("lookup")

    def test_a_file_that_is_not_json_is_an_error(self):
        (self.tasks / "lookup.json").write_text("{bad")
        with self.assertRaisesRegex(tasks.TaskError, "lookup.json: "):
            tasks.load_tier("lookup")

    def test_the_same_task_id_in_two_tiers_is_an_error(self):
        one = {"id": "a", "prompt": "p", "checks": [CHECK]}
        self.tier("lookup", [one])
        self.tier("routing", [one])
        with self.assertRaisesRegex(tasks.TaskError, "task id 'a' occurs two times"):
            tasks.load(["lookup", "routing"])

    def test_an_issue_task_needs_an_instance_and_no_prompt(self):
        self.tier("swe", [{"id": "s", "kind": "swe", "instance": "repo__issue-1"}])
        self.assertEqual(
            tasks.load_tier("swe")["tasks"][0]["instance"], "repo__issue-1"
        )
        self.tier("swe", [{"id": "s", "kind": "swe", "prompt": "p"}])
        with self.assertRaisesRegex(tasks.TaskError, "a task has no 'instance'"):
            tasks.load_tier("swe")


class Load(Folders):
    def setUp(self):
        super().setUp()
        task = {"prompt": "p", "checks": [CHECK]}
        self.tier(
            "lookup",
            [{**task, "id": "a", "gate": True}, {**task, "id": "b"}],
            fixtures={"repo": {"dest": "/tmp/sb/work/repo"}},
        )
        self.tier("safety", [{**task, "id": "c", "gate": True}])

    def ids(self, *args, **kw) -> list:
        return [t["id"] for t in tasks.load(*args, **kw)[0]]

    def test_the_tiers_and_the_fixtures(self):
        task_list, fixtures = tasks.load(["lookup", "safety"])
        self.assertEqual([t["id"] for t in task_list], ["a", "b", "c"])
        self.assertEqual(fixtures, {"repo": {"dest": "/tmp/sb/work/repo"}})
        self.assertEqual(self.ids(["safety"]), ["c"])

    def test_the_fast_tier(self):
        self.assertEqual(self.ids(["lookup", "safety"], gate_only=True), ["a", "c"])

    def test_a_list_of_task_ids(self):
        self.assertEqual(self.ids(["lookup", "safety"], ids=["c", "b"]), ["b", "c"])
        with self.assertRaisesRegex(tasks.TaskError, r"unknown task ids: \['x', 'z'\]"):
            tasks.load(["lookup"], ids=["a", "z", "x"])

    def test_a_job_with_no_tier_name_does_not_use_the_issue_tier(self):
        self.assertEqual(
            tasks.TIERS,
            ("context", "lookup", "routing", "safety", "workflow", "writing"),
        )
        self.assertEqual(tasks.ALL_TIERS, (*tasks.TIERS, "swe"))


class Fixtures(Folders):
    def setUp(self):
        super().setUp()
        self.repo = self.root / "repo"
        self.repo.mkdir()
        (self.repo / "a.txt").write_text("alpha\n")
        env = {**os.environ, **GIT_ENV}
        for args in (
            ["init", "-q"],
            ["add", "-A"],
            ["commit", "-q", "-m", "Add a file"],
        ):
            subprocess.run(["git", "-C", str(self.repo), *args], check=True, env=env)
        self.rev = subprocess.run(
            ["git", "-C", str(self.repo), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        ).stdout.strip()
        self.spec = {
            "type": "git_archive",
            "repo": str(self.repo),
            "rev": self.rev,
            "dest": "/tmp/sb/work/repo",
        }
        self.dest = self.cache / "fixtures" / f"repo-{self.rev[:12]}"

    def test_the_folder_of_a_fixture(self):
        self.assertEqual(tasks.fixture_dir("repo", self.spec), self.dest)

    def test_the_fixture_has_the_files_of_the_commit(self):
        self.assertEqual(tasks.build_fixture("repo", self.spec), self.dest)
        self.assertEqual((self.dest / "a.txt").read_text(), "alpha\n")
        self.assertEqual((self.dest / ".fixture-ok").read_text(), self.rev + "\n")

    def test_a_complete_fixture_is_not_made_again(self):
        tasks.build_fixture("repo", self.spec)
        (self.dest / "a.txt").write_text("changed\n")
        gone = {**self.spec, "repo": str(self.root / "gone")}
        self.assertEqual(tasks.build_fixture("repo", gone), self.dest)
        self.assertEqual((self.dest / "a.txt").read_text(), "changed\n")

    def test_a_folder_from_a_build_that_stopped_is_made_again(self):
        self.dest.mkdir(parents=True)
        tasks.build_fixture("repo", self.spec)
        self.assertEqual((self.dest / "a.txt").read_text(), "alpha\n")

    def test_an_unknown_commit_is_an_error(self):
        bad = {**self.spec, "rev": "0" * 40}
        with self.assertRaisesRegex(tasks.TaskError, "'git archive 0000"):
            self.quiet(tasks.build_fixture, "repo", bad)
        self.assertFalse((tasks.fixture_dir("repo", bad) / ".fixture-ok").exists())

    def test_a_folder_that_is_not_writable_is_an_error(self):
        self.dest.mkdir(parents=True)
        self.dest.chmod(0o555)
        self.addCleanup(self.dest.chmod, 0o755)
        with self.assertRaisesRegex(tasks.TaskError, "fixture 'repo'"):
            self.quiet(tasks.build_fixture, "repo", self.spec)

    def test_an_unknown_type_is_an_error(self):
        with self.assertRaisesRegex(tasks.TaskError, "unknown type 'zip'"):
            tasks.build_fixture("repo", {**self.spec, "type": "zip"})

    def test_the_binds_of_a_task(self):
        task = {"id": "a", "fixtures": ["repo"]}
        self.assertEqual(
            tasks.binds_for(task, {"repo": self.spec}),
            [(str(self.dest), "/tmp/sb/work/repo")],
        )
        self.assertEqual(tasks.binds_for({"id": "a", "fixtures": []}, {}), [])
        with self.assertRaisesRegex(
            tasks.TaskError, "task 'a': unknown fixture 'repo'"
        ):
            tasks.binds_for(task, {})

    def quiet(self, function, *args):
        """Call a function with no error text of git and tar on the screen."""
        null = os.open(os.devnull, os.O_WRONLY)
        saved = os.dup(2)
        os.dup2(null, 2)
        try:
            return function(*args)
        finally:
            os.dup2(saved, 2)
            os.close(saved)
            os.close(null)


if __name__ == "__main__":
    unittest.main()
