"""Stand-in for the module run_arms of the SWE-bench harness (tests of setup_bench/swe.py).

As the real module, this file imports run_bench and changes its work folder.
"""

from pathlib import Path

import run_bench as rb

CALLS: list = []


def setup_paths(out: Path) -> None:
    CALLS.append(("setup_paths", out))
    rb.WORK = out / "work"


def take_lock(out: Path):
    CALLS.append(("take_lock", out))
    if rb.CALLS_FILE:
        with open(rb.CALLS_FILE, "a") as f:
            f.write("take_lock\n")
    return f"lock {len(CALLS)}"
