"""Tests of setup_bench/podman_site/sitecustomize.py (the oom_score_adj value of grader containers).

The component tests load the file as a module. The end-to-end test starts a new Python
process with the folder in PYTHONPATH, as the grader of the harness gets it, and a stand-in
for the package docker that writes the arguments of create() to a file.
"""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from setup_bench import swe

SITE = swe.PODMAN_SITE / "sitecustomize.py"


def load():
    spec = importlib.util.spec_from_file_location("podman_sitecustomize", SITE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Collection:
    def create(self, image, command=None, **kwargs):
        return {"image": image, "command": command, **kwargs}


class OwnValue(unittest.TestCase):
    def setUp(self):
        self.mod = load()
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="sb-oom-")))

    def file(self, text):
        p = self.tmp / "oom"
        p.write_text(text)
        return str(p)

    def test_the_value_of_the_file_is_an_integer(self):
        self.assertEqual(self.mod.own_oom_score_adj(self.file("200\n")), 200)

    def test_a_negative_value_is_read(self):
        self.assertEqual(self.mod.own_oom_score_adj(self.file("-17\n")), -17)

    def test_a_file_that_does_not_exist_gives_none(self):
        self.assertIsNone(self.mod.own_oom_score_adj(str(self.tmp / "absent")))

    def test_a_file_with_no_number_gives_none(self):
        self.assertIsNone(self.mod.own_oom_score_adj(self.file("high\n")))

    def test_the_default_file_is_the_value_of_this_process(self):
        want = int(Path("/proc/self/oom_score_adj").read_text())
        self.assertEqual(self.mod.own_oom_score_adj(), want)


class PatchCreate(unittest.TestCase):
    def setUp(self):
        self.mod = load()
        self.cls = type("C", (Collection,), {})

    def test_a_create_with_no_value_gets_the_value(self):
        self.assertTrue(self.mod.patch_create(self.cls, 200))
        got = self.cls().create("img", "true", detach=True)
        self.assertEqual(
            got,
            {"image": "img", "command": "true", "detach": True, "oom_score_adj": 200},
        )

    def test_a_value_of_the_caller_stays(self):
        self.mod.patch_create(self.cls, 200)
        self.assertEqual(
            self.cls().create("img", oom_score_adj=500)["oom_score_adj"], 500
        )

    def test_the_value_zero_is_given_and_not_dropped(self):
        self.mod.patch_create(self.cls, 0)
        self.assertEqual(self.cls().create("img")["oom_score_adj"], 0)

    def test_no_value_changes_nothing(self):
        before = self.cls.create
        self.assertFalse(self.mod.patch_create(self.cls, None))
        self.assertIs(self.cls.create, before)
        self.assertNotIn("oom_score_adj", self.cls().create("img"))

    def test_a_second_patch_changes_nothing(self):
        self.mod.patch_create(self.cls, 200)
        first = self.cls.create
        self.assertFalse(self.mod.patch_create(self.cls, 300))
        self.assertIs(self.cls.create, first)
        self.assertEqual(self.cls().create("img")["oom_score_adj"], 200)

    def test_with_no_package_docker_the_load_is_not_an_error(self):
        # The package docker is not in the Python of the tests: the file loads with no change.
        self.assertTrue(callable(load().patch_create))


class GraderProcess(unittest.TestCase):
    """End-to-end: a new process with the folder in PYTHONPATH, as the harness starts the grader."""

    def setUp(self):
        self.tmp = Path(
            self.enterContext(tempfile.TemporaryDirectory(prefix="sb-oom-e2e-"))
        )
        pkg = self.tmp / "fake" / "docker" / "models"
        pkg.mkdir(parents=True)
        (self.tmp / "fake" / "docker" / "__init__.py").write_text("")
        (pkg / "__init__.py").write_text("")
        (pkg / "containers.py").write_text(
            textwrap.dedent(
                """
                import json, os
                class ContainerCollection:
                    def create(self, image, command=None, **kwargs):
                        with open(os.environ["OUT"], "w") as f:
                            json.dump(kwargs, f)
                """
            )
        )
        self.out = self.tmp / "kwargs.json"

    def grader(self, code, with_site=True):
        rb = type(
            "RB",
            (),
            {"PODMAN_ENV": {**os.environ, "PYTHONPATH": str(self.tmp / "fake")}},
        )
        if with_site:
            swe.add_podman_site(rb)
        env = {**rb.PODMAN_ENV, "OUT": str(self.out)}
        return subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )

    def test_the_grader_container_gets_the_value_of_its_process(self):
        r = self.grader(
            "from docker.models.containers import ContainerCollection as C;"
            " C().create('img', 'true', detach=True)"
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        want = int(Path("/proc/self/oom_score_adj").read_text())
        self.assertEqual(
            json.loads(self.out.read_text()), {"detach": True, "oom_score_adj": want}
        )

    def test_without_the_folder_the_container_gets_no_value(self):
        r = self.grader(
            "from docker.models.containers import ContainerCollection as C; C().create('img')",
            with_site=False,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(self.out.read_text()), {})


if __name__ == "__main__":
    unittest.main()
