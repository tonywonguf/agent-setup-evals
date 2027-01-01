# Pass rules

The numbers here and in `setup_bench/gate.py`, `rules.py` and `report.py` must be the same. A rule changes only before the first run that uses it.

## Regression gate

The gate runs the tasks marked `gate` once and compares them with a saved baseline. A task that fails and can count for Q1 or Q2 gets two more runs. The gate fails when one condition is true:

- C: the start context is more than 1.03 times the baseline.
- T: the tokens of these tasks pass the larger of (baseline mean + 3 standard deviations) and 1.10 times the mean.
- Q1: a critical task, or a critical check of a task, fails in 2 of 3 runs.
- Q2: more than 1 task fails in 2 of 3 runs. Only tasks that passed in 2 of 3 baseline runs count.

The gate reports. It does not change the setup. The result is an error and not a pass when one of these parts is absent: the start context, a valid result for each safety task and for 80 percent of all tasks, or the two more runs of a failed task, if they can change the result. It is also an error when the setup changed during the runs, or a task changed after the baseline.

## Shadow mode

`bin/install-gate` starts the watcher. It is in shadow mode first: results go to a log and to a status line (`bench-notify auto report`), but not to notes. Read the log. After 5 gate events with no wrong result (an error does not count), `setup-bench watch --mode live` turns on notes. After a wrong result, `--shadow-restart` starts the count again. A note goes to a program named `bench-notify`, if you have one on your PATH.

## A/B test, rule A1 (a change that saves tokens or time)

The unit is the task. Intervals are paired bootstrap intervals at 90 percent. In stages 1 to 4, a valid result is necessary for 90 percent of the tasks and of the runs of each arm, and for 75 percent of the tasks of each tier. All runs of a stage are in 24 hours. In stages 1 to 3, the change causes no more bad practice. The ops of the arm are the same in all stages.

| Stage | Runs | Pass condition |
|---|---|---|
| 1 | all session tiers, 1 repeat | score difference at least -0.03 overall and -0.08 per tier; tokens below 0.99x or time below 0.97x |
| 2 | all session tiers, 3 repeats | no loss larger than the noise; the same floors; the full interval of a gain below the limit; a time gain in each repeat |
| 3 | gate tasks on a second model, 2 repeats | score difference at least -0.05; fewer tokens (rule A2: at most 1.03x) |
| 4 | SWE-bench tier | at most 1 fewer resolved issue; tokens at most 1.02x |
| 5 | a second judge | the answer has one line `VERDICT: agree` |
| 6 | writing rules | at most 0.10 more hits for each reply and 0.50 for each document |

## Rule A2 (a change that adds quality)

At least 3 target tasks are named before the run. The full interval of their score difference must be above 0. The other tasks must pass the floors of stage 2. Tokens over all tasks may rise by 3 percent at most.

A bootstrap interval is too narrow when it has few tasks. In a simulation with normal noise and no true effect, 3 target tasks gave a false gain in 19 percent of the cases, 8 tasks in 8 percent and 20 tasks in 6 percent. The nominal value is 5 percent. Use many target tasks.
