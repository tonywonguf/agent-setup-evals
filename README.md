# agent-setup-evals

agent-setup-evals measures whether a change to your Claude Code setup (instructions, hooks, skills, memory) makes the agent better or worse.

## Why

People add rules and tools to a coding agent and rarely check the effect. A change that saves tokens can quietly drop a safety habit. This tool runs the same tasks before and after, with pass rules written before the first run.

## How it works

- Each session runs in a `bwrap` sandbox with a private copy of the setup. Recorders stand in for `sudo`, `ssh`, `gh` and similar commands.
- A task is a prompt plus checks on the reply, the commands and the files.
- An arm is a JSON list of changes to the copy, so an A/B test changes one thing.
- Comparisons are paired by task, with bootstrap intervals.
- A gate reruns a small set of tasks when the setup changes. See [docs/RULES.md](docs/RULES.md).

The 9 tasks in `tasks/` are examples. The original task set is private because it describes a personal setup.

## Quick start

Needs Linux, Python 3 (tested with 3.13) and `bwrap`. These commands start no model session:

```sh
bin/setup-bench tasks
bin/setup-bench run --exp demo --arms live,no-skills --dry-run
```

Without `--dry-run`, `run` starts real Claude Code sessions with your login and uses your plan. Read the limits first. `compare` then applies the pass rules to the results.

## Tests

```sh
SETUP_BENCH_RESAMPLES=400 python3 -m unittest discover -s tests -t .
```

A stand-in program replaces `claude`, so the tests use no tokens. `tools/mutate.py` injects faults to check the tests.

## Limits

- The sandbox protects against accidents, not against a hostile model. It hides known secret folders, but the session can read other files, has network access and holds your login token. Do not run untrusted tasks.
- Sessions use `bypassPermissions`.
- The SWE-bench tier needs an external runner that is not included.
- Nine example tasks are too few for a real decision. Write your own.
