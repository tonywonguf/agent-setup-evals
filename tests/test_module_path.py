"""End-to-end test: the start script loads no Python module from the current folder.

`python3 -m` puts the current folder first in the module path. A folder that is not trusted
could hold a json.py or a setup_bench/ package, and that code then ran. The start script uses -P.
"""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

BIN = Path(__file__).resolve().parent.parent / "bin" / "setup-bench"
HOSTILE = ("setup_bench/__init__.py", "json.py", "argparse.py", "sitecustomize.py")
# A PYTHONPATH of the caller must not bring the current folder back.
CALLERS = ({}, {"PYTHONPATH": ""}, {"PYTHONPATH": "."})


class ModulePath(unittest.TestCase):
    def test_no_module_comes_from_the_current_folder(self):
        for rel in HOSTILE:
            for caller in CALLERS:
                with (
                    self.subTest(file=rel, env=caller),
                    tempfile.TemporaryDirectory() as tmp,
                ):
                    marker = Path(tmp, "MARKER")
                    bad = Path(tmp, "cwd", rel)
                    bad.parent.mkdir(parents=True)
                    bad.write_text(f"open({str(marker)!r}, 'w').close()\n")
                    done = subprocess.run(
                        [str(BIN), "--help"],
                        cwd=Path(tmp, "cwd"),
                        env={
                            "HOME": tmp,
                            "PATH": os.environ["PATH"],
                            "PYTHONDONTWRITEBYTECODE": "1",
                            **caller,
                        },
                        capture_output=True,
                        text=True,
                        timeout=60,
                        check=False,
                    )
                    self.assertFalse(marker.exists(), f"{rel} was loaded")
                    self.assertEqual(done.returncode, 0, done.stderr)
                    self.assertIn("usage: setup-bench", done.stdout)


if __name__ == "__main__":
    unittest.main()
