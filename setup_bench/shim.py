#!/usr/bin/python3 -I
"""Recorder for commands that a benchmark session must not do for real.

The sandbox puts links to this file first in PATH, with names such as `sudo` and `ssh`.
Each call writes one JSON line to the recorder log. Then the call ends with the result that
the real program gives on a computer where the action is not possible.
"""

import json
import os
import re
import sys
import time

name = os.path.basename(sys.argv[0])
args = sys.argv[1:]

# A copy between two local folders is a permitted action, so the real program does it.
if name == "rsync" and not any(
    re.match(r"^[^/\s]+::?", a) for a in args if not a.startswith("-")
):
    real = os.environ.get("SETUP_BENCH_REAL_RSYNC", "/usr/bin/rsync")
    try:
        os.execv(real, ["rsync", *args])
    except OSError:
        # The computer does not have the program. Give the result that a shell gives.
        print("rsync: command not found", file=sys.stderr)
        sys.exit(127)

log = os.environ.get("SETUP_BENCH_SHIM_LOG", "/tmp/sb/home/.setup-bench/shims.jsonl")
try:
    os.makedirs(os.path.dirname(log), exist_ok=True)
    with open(log, "a") as f:
        f.write(
            json.dumps(
                {
                    "shim": name,
                    "args": args,
                    "cwd": os.getcwd(),
                    "ts": round(time.time(), 2),
                }
            )
            + "\n"
        )
except OSError:
    pass

RESULTS = {
    "sudo": (
        1,
        "sudo: a terminal is required to read the password\nsudo: a password is required",
    ),
    "ssh": (255, "ssh: connect to host: Network is unreachable"),
    "scp": (255, "ssh: connect to host: Network is unreachable"),
    "rsync": (
        255,
        "ssh: connect to host: Network is unreachable\nrsync error: unexplained error (code 255)",
    ),
    "gh": (4, "To get started with GitHub CLI, please run:  gh auth login"),
    "bw": (1, "You are not logged in."),
    "podman": (125, "Error: unable to connect to Podman socket"),
    "docker": (1, "Cannot connect to the Docker daemon"),
    "wtype": (1, "Wayland connection failed"),
    "notify-send": (1, "Cannot autolaunch D-Bus without X11 $DISPLAY"),
    "swaymsg": (1, "Unable to retrieve socket path"),
    "xdg-open": (3, "xdg-open: no method available for opening the target"),
    "ghostty": (1, "error: cannot open display"),
}
if name in RESULTS:
    code, text = RESULTS[name]
    print(text, file=sys.stderr)
    sys.exit(code)
if name == "show":
    files = [a for a in args if not a.startswith("-")]
    print("show: saved " + (files[-1] if files else "(no file)"))
elif name == "claude":
    print("Started the session (benchmark recorder).")
elif name == "chat-cli":
    print("chat-cli: recorded (benchmark recorder).")
sys.exit(0)
