# agent-setup-evals

agent-setup-evals measures whether a change to your Claude Code setup (instructions, hooks, skills, memory) makes the agent better or worse.

## Why

People rarely check the effect of a new rule or tool. A change that saves tokens can quietly drop a safety habit. This tool runs the same tasks before and after, with pass rules written first.

## How it works

- Each session runs in a `bwrap` sandbox with a private config folder. Its skills, hooks and agents are read-only links. Recorders stand in for `sudo`, `ssh`, `gh` and similar commands.
- A task is a prompt plus checks on the reply, the commands and the files.
- An arm is a JSON list of changes to the copy, so a test changes one thing.
- Comparisons are paired by task, with bootstrap intervals.
- A gate reruns a small set of tasks when the setup changes. See [docs/RULES.md](docs/RULES.md).

The 9 tasks in `tasks/` are examples (one for SWE-bench). The original set is private.

## Quick start

Needs Linux, Python 3.11+ and `bwrap`. These start no model session:

```sh
bin/setup-bench tasks
bin/setup-bench run --exp demo --arms live,no-skills --dry-run
```

Without `--dry-run`, `run` starts real sessions with your login and plan. Read the limits first. With `--stage 1`, `compare` then applies the pass rules.

## Tests

```sh
SETUP_BENCH_RESAMPLES=400 python3 -m unittest discover -s tests -t .
```

A stand-in program replaces `claude`, so the tests use no tokens. `tools/mutate.py` injects faults to check the tests.

## Limits

- The sandbox protects against accidents, not against a hostile model. Recorders work by `PATH`: `/usr/bin/ssh` goes past them. Known secret folders are hidden, but not other files or system sockets. The session has network access and your login token. Do not run untrusted tasks.
- Sessions use `bypassPermissions`.
- The SWE-bench tier needs an external runner (not included).
- Nine tasks are too few for a real decision. Write your own.
- Files that a hook writes do not count as a change of the setup: targets of `>`, `>>` and `tee`, and hidden files and `*state*.json` below `hooks/`. Name others with `SETUP_BENCH_STATE_FILES`, a regular expression for the path.
- A job ends with an error when your hooks, skills or plugins changed while it ran.
- After an update of setup-bench, make a new baseline.
