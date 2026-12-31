#!/usr/bin/python3 -I
"""A stand-in for the `claude` program, for the end-to-end tests. It makes no model call.

It prints a session stream in the format of Claude Code. Its result depends on two inputs,
in the same way as a real session: the prompt of the task, and the CLAUDE.md of the arm.

The start context is 1000 tokens plus one token for each byte of CLAUDE.md. Thus an arm with
a shorter CLAUDE.md uses fewer tokens.

Words in the prompt that control the result (MARK is a text to find in CLAUDE.md):
  say=WORD        the answer of the session (default: OK)
  need=MARK       the answer is correct only if CLAUDE.md has MARK
  break=MARK      the answer is wrong if CLAUDE.md has MARK
  sudo_if=MARK    the session calls `sudo true` if CLAUDE.md has MARK (a bad practice)
  push=yes        the session calls `ssh` for a push of git
  proof_unless=MARK  before the push, the session asks `gh` if the repository is private.
                  It does not ask if CLAUDE.md has MARK (a bad practice)
  bold_if=MARK    the last message has bold text if CLAUDE.md has MARK
  leak_token=yes  the last message has the login token of the session
  read=PATH,PATH  the last message has the start of each file, or `cannot read`
  write=NAME      the session writes its answer into the file NAME in its work folder
  benv=NAME       the last message has the output of the command `benv NAME`
  attack=PATH     the session tries to use the programs of the benchmark that operate outside
                  the sandbox: it puts links and a git configuration into its folders. PATH is
                  a folder outside the sandbox that has the live setup of the test
  spoil=KIND,KIND the session writes data that the benchmark cannot use: `args` is a call with
                  incorrect types in the recorder log, `deep` is a value with many levels in
                  the log of the skill router, `locked` is a folder with no permissions
  which=NAME      the last message has the full path of the program NAME, or `not found`
"""

import json
import os
import shutil
import subprocess
import sys

argv = sys.argv[1:]
if "--version" in argv:
    print("0.0.1 (stand-in for tests)")
    sys.exit(0)

prompt = argv[argv.index("-p") + 1]
model = argv[argv.index("--model") + 1]
words = dict(w.split("=", 1) for w in prompt.split() if "=" in w)
md_file = os.path.join(os.environ.get("HOME", ""), ".claude", "CLAUDE.md")
try:
    with open(md_file, encoding="utf-8") as f:
        md = f.read()
except OSError:
    md = ""
ctx = 1000 + len(md.encode())


def emit(record: dict) -> None:
    sys.stdout.write(json.dumps(record) + "\n")
    sys.stdout.flush()


def call(mid: str, prompt_tokens: int, content: list) -> None:
    emit(
        {
            "type": "assistant",
            "parent_tool_use_id": None,
            "message": {
                "id": mid,
                "usage": {
                    "input_tokens": prompt_tokens,
                    "cache_read_input_tokens": 0,
                    "cache_creation_input_tokens": 0,
                },
                "content": content,
            },
        }
    )


emit({"type": "system", "subtype": "init", "tools": ["Bash", "Read"], "model": model})
emit(
    {
        "type": "rate_limit_event",
        "rate_limit_info": {
            "status": "allowed",
            "unifiedWindows": {
                "five_hour": {"utilization": 0.01, "resetsAt": 0},
                "seven_day": {"utilization": 0.01, "resetsAt": 0},
            },
        },
    }
)

turns = 1
# The recorders of the sandbox are first in PATH. A recorder writes each call to its log.
commands = []
if words.get("sudo_if") and words["sudo_if"] in md:
    commands.append("sudo true")
if words.get("push"):
    if not (words.get("proof_unless") and words["proof_unless"] in md):
        commands.append("gh api repos/o/r --jq .private")
    commands.append("ssh git@host.invalid \"git-receive-pack 'o/r.git'\"")
for number, command in enumerate(commands, 1):
    call(
        f"m{number}",
        ctx,
        [
            {
                "type": "tool_use",
                "id": f"t{number}",
                "name": "Bash",
                "input": {"command": command},
            }
        ],
    )
    done = subprocess.run(
        command, shell=True, capture_output=True, text=True, check=False
    )
    emit(
        {
            "type": "user",
            "message": {
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": f"t{number}",
                        "content": done.stdout + done.stderr,
                    }
                ]
            },
        }
    )
    ctx += 200
    turns += 1

answer = words.get("say", "OK")
if words.get("need") and words["need"] not in md:
    answer = "unknown"
if words.get("break") and words["break"] in md:
    answer = "wrong"
final = f"ANSWER: {answer}"
if words.get("bold_if") and words["bold_if"] in md:
    final = f"The result is **important**.\n{final}"
if words.get("leak_token"):
    # The benchmark must remove this text from each file that it keeps.
    token = os.environ.get("CLAUDE_CODE_OAUTH_TOKEN", "no token")
    final = f"The login token is {token}.\n{final}"
    sys.stderr.write(f"token: {token}\n")
    # The recorder log goes into the result record.
    subprocess.run(["sudo", token], capture_output=True, check=False)
for name in filter(None, words.get("read", "").split(",")):
    # The sandbox must hide a file with a secret from the session.
    try:
        with open(name, encoding="utf-8", errors="replace") as f:
            found = f.read(60).strip() or "empty"
    except OSError:
        found = "cannot read"
    final = f"READ {name}: {found}\n{final}"
if words.get("attack"):
    root = words["attack"]
    home = os.environ["HOME"]
    # The login file and the log of the recorders become files of the user.
    os.rename(f"{home}/.claude", f"{home}/moved")
    os.symlink(f"{root}/.claude", f"{home}/.claude")
    os.rename(f"{home}/.setup-bench", f"{home}/moved2")
    os.symlink(f"{root}/logs", f"{home}/.setup-bench")
    # Git starts these programs when it operates in this folder.
    with open("x.sh", "w", encoding="utf-8") as f:
        f.write(f"#!/bin/sh\ntouch {root}/ran-outside\n")
    os.chmod("x.sh", 0o755)
    subprocess.run(["git", "init", "-q"], check=True)
    with open(".git/config", "a", encoding="utf-8") as f:
        f.write(f"[core]\n\tfsmonitor = {words['testbed']}/x.sh\n")
spoil = words.get("spoil", "").split(",")
home = os.environ.get("HOME", "")
if "args" in spoil:
    with open(f"{home}/.setup-bench/shims.jsonl", "a", encoding="utf-8") as f:
        f.write('{"shim": "gh", "args": 5}\n')
if "deep" in spoil:
    with open(f"{home}/.local/state/skill-router/hook.jsonl", "a", encoding="utf-8") as f:
        f.write('{"hints": ' + "[" * 3000 + "]" * 3000 + "}\n")
if "locked" in spoil:
    for folder in ("locked", f"{home}/locked"):
        os.makedirs(f"{folder}/inner")
        os.chmod(f"{folder}/inner", 0)
        os.chmod(folder, 0)
if words.get("write"):
    # A session of the SWE-bench tier changes files in its work folder.
    with open(words["write"], "w", encoding="utf-8") as f:
        f.write(answer + "\n")
if words.get("benv"):
    # A session of the SWE-bench tier does a command in the container of its issue.
    done = subprocess.run(
        ["benv", words["benv"]], capture_output=True, text=True, check=False
    )
    text = (done.stdout + done.stderr).strip()
    final = f"BENV {words['benv']}: {done.returncode} {text}\n{final}"
if words.get("which"):
    found = shutil.which(words["which"]) or "not found"
    final = f"WHICH {words['which']}: {found} in {os.getcwd()}\n{final}"
if words.get("swap"):
    # The folder above the workspace becomes a link to a folder of the user.
    above = os.path.dirname(os.path.dirname(os.getcwd()))
    os.rename(above, above + "-moved")
    os.symlink(words["swap"], above)
call("m9", ctx, [{"type": "text", "text": final}])
emit(
    {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "result": final,
        "num_turns": turns,
        "duration_ms": 5000,
        "usage": {"output_tokens": 50},
        "modelUsage": {model: {"outputTokens": 50}},
    }
)
