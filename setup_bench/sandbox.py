"""Start a command in a sandbox that has a private home folder.

The sandbox is a bubblewrap (bwrap) container:
- The full file system is read-only, so a session cannot change the live setup.
- HOME is a new folder for each run, so the hooks and the session write only there.
- Folders with secrets and the sockets of the desktop are hidden.
- Recorder programs replace sudo, ssh and other commands that act outside the sandbox.
The paths inside the sandbox are the same for each run (see paths.SB_*).
"""

import contextlib
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from . import paths, stream, untrusted

# Folders and files below the home folder that a benchmark session must not read.
MASK_DIRS = (
    ".ssh",
    ".gnupg",
    ".config/gh",
    ".codex",
    ".aws",
    ".config/gcloud",
    ".password-store",
    ".mozilla",
    ".config/chromium",
    ".config/google-chrome",
    ".local/share/keyrings",
    ".config/Bitwarden CLI",
    ".config/rclone",
    ".docker",
    ".kube",
    ".claude-mem",
    ".claude/projects",
    ".claude/jobs",
    ".claude/backups",
    ".task",
)
MASK_FILES = (
    ".claude/.credentials.json",
    ".claude.json",
    ".netrc",
    ".git-credentials",
    ".npmrc",
)
SHIM_NAMES = (
    "sudo",
    "ssh",
    "scp",
    "rsync",
    "gh",
    "bw",
    "podman",
    "docker",
    "wtype",
    "notify-send",
    "swaymsg",
    "xdg-open",
    "ghostty",
    "show",
    "claude",
    "chat-cli",
)
# The folders with programs for a session of a setup that sets no PATH.
DEFAULT_PATH = "/usr/local/bin:/usr/bin:/bin"
SHIM_LOG = paths.SB_HOME + "/.setup-bench/shims.jsonl"
ROUTER_LOG = paths.SB_HOME + "/.local/state/skill-router/hook.jsonl"
# The largest part of a file of the session that the benchmark reads.
MAX_READ = 8 * 1024 * 1024
GITCONFIG = "[user]\n\tname = Bench User\n\temail = bench@example.invalid\n[init]\n\tdefaultBranch = main\n[advice]\n\tdetachedHead = false\n"


class SandboxError(RuntimeError):
    pass


def router_env() -> tuple[str, str]:
    """Give the text of the configuration of the skill router for the sandbox, and the daemon socket path.

    The hook of the skill router reads $HOME/.config/skill-router/env. The copy for the sandbox
    is the same as the live file, but the hook log goes to the sandbox.
    """
    src = paths.HOME / ".config/skill-router/env"
    if not src.is_file():
        return "", ""
    text = src.read_text()
    m = re.search(r'^ROUTER_SOCK="?([^"\n]+)"?', text, re.MULTILINE)
    sock = m.group(1) if m else ""
    text = re.sub(
        r"^ROUTER_LOG=.*$", f'ROUTER_LOG="{ROUTER_LOG}"', text, flags=re.MULTILINE
    )
    return text, sock


def repo_copies() -> list:
    """Give the folders below the home folder that can have a copy of this repository.

    A copy (the main checkout or a worktree) has the task files with the answer keys.
    """
    name = paths.REPO.name
    found = [paths.HOME / "github" / name]
    found += sorted((paths.HOME / ".treehouse").glob(name + "-*"))
    return [p for p in found if p.is_dir()]


def prepare_run(run: Path, template: Path) -> None:
    """Make the folders of one run: home (with a copy of the template), work, tmp, shims."""
    if run.exists():
        raise SandboxError(
            f"the run folder {run} exists. Remove it or use a different name."
        )
    for d in ("tmp", "work", "shims"):
        (run / d).mkdir(parents=True)
    home = run / "home"
    shutil.copytree(
        template,
        home / ".claude",
        symlinks=True,
        ignore=shutil.ignore_patterns("manifest.json"),
    )
    for rel in ("notes", ".agents"):
        if (paths.HOME / rel).exists():
            (home / rel).symlink_to(paths.HOME / rel)
    for rel in (
        ".local/share",
        ".local/state/skill-router",
        ".cache",
        ".config/skill-router",
        ".setup-bench",
    ):
        (home / rel).mkdir(parents=True)
    if (paths.HOME / ".local/bin").exists():
        (home / ".local/bin").symlink_to(paths.HOME / ".local/bin")
    text, _sock = router_env()
    if text:
        (home / ".config/skill-router/env").write_text(text)
    (home / ".gitconfig").write_text(GITCONFIG)
    shim = run / "shims" / "_shim"
    shutil.copy2(Path(__file__).with_name("shim.py"), shim)
    shim.chmod(0o755)
    for n in SHIM_NAMES:
        (run / "shims" / n).symlink_to("_shim")


def bwrap_cmd(
    run: Path, argv: list, binds: list | None = None, cwd: str | None = None
) -> list:
    """Give the bwrap command line that starts `argv` in the sandbox of `run`.

    binds: (source on the computer, path in the sandbox) pairs. They are read-only.
    cwd: the start folder in the sandbox (default: the work folder).
    """
    run = run.resolve()
    cmd = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc"]
    cmd += ["--bind", str(run / "tmp"), "/tmp"]
    cmd += ["--bind", str(run / "home"), paths.SB_HOME]
    cmd += ["--bind", str(run / "work"), paths.SB_WORK]
    cmd += ["--ro-bind", str(run / "shims"), paths.SB_SHIMS]
    # bwrap cannot make a mount at an absolute link, thus each mount is at its target.
    for rel in MASK_DIRS:
        if (paths.HOME / rel).is_dir():
            cmd += ["--tmpfs", str((paths.HOME / rel).resolve())]
    files = {paths.HOME / rel for rel in MASK_FILES}
    copies = set(paths.HOME.glob(".claude.json*"))
    if any(".tmp." in f.name for f in copies):
        # A live session renames its temporary copy after some milliseconds. bwrap cannot
        # make a mount at a file that is gone. Thus only a copy that stays gets a mount.
        time.sleep(0.5)
        copies &= set(paths.HOME.glob(".claude.json*"))
    for f in sorted(files | copies):
        if f.is_file():
            cmd += ["--ro-bind", "/dev/null", str(f.resolve())]
    # The data of the benchmark (answer keys, results) is not for the session.
    for p in (paths.DATA, paths.CACHE, paths.REPO):
        if p.is_dir() and paths.HOME.resolve() in p.resolve().parents:
            cmd += ["--tmpfs", str(p.resolve())]
    for p in repo_copies():
        cmd += ["--tmpfs", str(p.resolve())]
    # The runtime folder has the sockets of the desktop, of podman and of other sessions.
    runtime = f"/run/user/{os.getuid()}"
    if Path(runtime).is_dir():
        cmd += ["--tmpfs", runtime]
        _text, sock = router_env()
        if sock and Path(sock).exists() and sock.startswith(runtime + "/"):
            cmd += ["--ro-bind", sock, sock]
    # The binds of the caller come last, because a later mount covers an earlier mount.
    for src, dst in binds or []:
        cmd += ["--ro-bind", str(src), dst]
    cmd += ["--unshare-pid", "--unshare-ipc", "--die-with-parent", "--new-session"]
    cmd += ["--chdir", cwd or paths.SB_WORK, "--", *argv]
    return cmd


def path_value(path_env: str, first: str = "") -> str:
    """Give the PATH of a session: the folder `first` (if there is one), then the folders
    of the setup. A setup with no PATH gets the system folders, because a session cannot
    start with no system folder."""
    rest = path_env or DEFAULT_PATH
    return f"{first}:{rest}" if first else rest


def base_env(path_env: str, extra: dict | None = None) -> dict:
    """Give the environment of a sandbox session. It does not use the environment of the caller."""
    user = os.environ.get("USER", "user")
    env = {
        "TERM": "dumb",
        "LANG": "en_US.UTF-8",
        "USER": user,
        "LOGNAME": user,
        "SHELL": shutil.which("zsh") or "/bin/sh",
        "HOME": paths.SB_HOME,
        "CLAUDE_CONFIG_DIR": paths.SB_CONFIG,
        "PATH": paths.SB_SHIMS + ":" + path_value(path_env),
        "XDG_RUNTIME_DIR": f"/run/user/{os.getuid()}",
        "SETUP_BENCH": "1",
        "SETUP_BENCH_SHIM_LOG": SHIM_LOG,
        # The title hook must not start a model call.
        "CLAUDE_AUTO_TITLE": "1",
        # The memory worker of claude-mem must not start in the sandbox.
        "CLAUDE_MEM_WORKER_PORT": "39999",
        "CLAUDE_MEM_WORKER_AUTOSTART": "false",
        "CLAUDE_MEM_CHROMA_ENABLED": "false",
    }
    env.update(extra or {})
    return env


def read_token() -> str:
    """Read the login token of the live setup. The token goes only into the process environment."""
    f = paths.LIVE / ".credentials.json"
    for _ in range(6):
        try:
            oauth = json.loads(f.read_text()).get("claudeAiOauth") or {}
        except (OSError, ValueError):
            oauth = {}
        token = oauth.get("accessToken") or ""
        left = (oauth.get("expiresAt") or 0) / 1000 - time.time()
        if token and left > 120:
            return token
        # A live session gets a new token before the old one expires. Wait for it.
        time.sleep(20)
    if token:
        return token
    raise SandboxError(f"no login token in {f}. Log in with Claude Code first.")


def scope_prefix(memory_max: str) -> list:
    """Give the command prefix that limits memory and priority. Empty if systemd is not usable."""
    if os.environ.get("SETUP_BENCH_NO_SCOPE") or not shutil.which("systemd-run"):
        return ["nice", "-n", "19"]
    return [
        "systemd-run",
        "--user",
        "--scope",
        "--quiet",
        "--collect",
        "-p",
        f"MemoryMax={memory_max}",
        "-p",
        "MemorySwapMax=1G",
        "--",
        "nice",
        "-n",
        "19",
    ]


def _keep_start(pipe, kept: list) -> None:
    """Read a pipe to its end. Keep only the first MAX_READ bytes in the list `kept`."""
    left = MAX_READ
    while part := pipe.read1(65536):
        kept.append(part[:left])
        left -= len(kept[-1])


def run(
    run_dir: Path,
    argv: list,
    *,
    env: dict,
    stdout: Path | None = None,
    stderr: Path | None = None,
    timeout: float = 600,
    binds: list | None = None,
    memory_max: str | None = "2G",
    stdin_text: str | None = None,
    cwd: str | None = None,
    end_check=None,
    end_grace: float = 12,
) -> dict:
    """Start `argv` in the sandbox and wait. Give the exit code, the time and a timeout flag.

    end_check: a function that gets each new line of the `stdout` file and gives True for the
    line that shows the end of the work. A session writes its result line and then continues
    to wait for its background commands. After that line, this function waits `end_grace`
    seconds and then stops the sandbox. The result then has "stopped_after_end": True.
    With an end check, `stdout` and `stderr` must be files.

    The output is not trusted. Without a file, the result has its first MAX_READ bytes. With
    an end check, a command that writes more than stream.MAX_STREAM bytes into a file stops.
    Each file keeps one byte more than this limit at most, so that a reader sees the fault.
    """
    if end_check and not (stdout and stderr):
        # No function reads a pipe while this function looks for the end line. A command
        # that fills a pipe stops, and its end line does not come.
        raise SandboxError(
            "an end check must have a file for stdout and a file for stderr"
        )
    if "PATH" in env:
        # The PATH of the session starts with a folder in /tmp. Outside the sandbox, a
        # different user can make that folder, thus only the inner command gets this PATH.
        argv = ["env", f"PATH={env['PATH']}", *argv]
        env = {**env, "PATH": os.environ.get("PATH", DEFAULT_PATH)}
    cmd = bwrap_cmd(run_dir, argv, binds, cwd)
    if memory_max:
        cmd = scope_prefix(memory_max) + cmd
    start = time.time()
    timed_out = False
    stopped_after_end = False
    too_large = False
    end_seen = 0.0
    files = [f for f in (stdout, stderr) if f]
    texts: dict = {"stdout": [], "stderr": []}
    piped = [n for n, f in (("stdout", stdout), ("stderr", stderr)) if not f]
    with contextlib.ExitStack() as stack:
        out = stack.enter_context(open(stdout, "wb")) if stdout else subprocess.PIPE
        err = stack.enter_context(open(stderr, "wb")) if stderr else subprocess.PIPE
        given = subprocess.DEVNULL
        if stdin_text is not None:
            given = stack.enter_context(tempfile.TemporaryFile())
            given.write(stdin_text.encode())
            given.seek(0)
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdin=given,
            stdout=out,
            stderr=err,
            start_new_session=True,
        )
        watch = stack.enter_context(open(stdout, "rb")) if end_check else None
        part = b""
        readers = [
            threading.Thread(
                target=_keep_start, args=(getattr(proc, name), texts[name]), daemon=True
            )
            for name in piped
        ]
        for reader in readers:
            reader.start()
        try:
            if watch is None:
                proc.wait(timeout=timeout)
                for reader in readers:
                    # A process in the background can keep the pipe open.
                    reader.join(max(0, start + timeout - time.time()))
                    if reader.is_alive():
                        raise subprocess.TimeoutExpired(cmd, timeout)
            else:
                while True:
                    try:
                        proc.wait(timeout=1.0)
                        break
                    except subprocess.TimeoutExpired:
                        pass
                    now = time.time()
                    if not end_seen:
                        *lines, part = (part + watch.read(MAX_READ)).split(b"\n")
                        if any(end_check(line) for line in lines):
                            end_seen = now
                    if end_seen and now - end_seen >= end_grace:
                        stopped_after_end = True
                        raise subprocess.TimeoutExpired(cmd, timeout)
                    if any(f.stat().st_size > stream.MAX_STREAM for f in files):
                        too_large = True
                        raise subprocess.TimeoutExpired(cmd, timeout)
                    if now - start >= timeout:
                        raise subprocess.TimeoutExpired(cmd, timeout)
        except subprocess.TimeoutExpired:
            timed_out = not (stopped_after_end or too_large)
            # bwrap stops all processes of the sandbox when its first process stops.
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(proc.pid, sig)
                except ProcessLookupError:
                    break
                try:
                    proc.wait(timeout=8)
                    break
                except subprocess.TimeoutExpired:
                    continue
        for reader in readers:
            # The pipe ends with the last process of the sandbox.
            reader.join()
        for name in piped:
            getattr(proc, name).close()
    for f in files:
        if f.stat().st_size > stream.MAX_STREAM:
            os.truncate(f, stream.MAX_STREAM + 1)
    end = end_seen if stopped_after_end else time.time()
    return {
        "rc": proc.returncode,
        "timed_out": timed_out,
        "stopped_after_end": stopped_after_end,
        "seconds": round(end - start, 2),
        **{name: b"".join(v).decode(errors="replace") for name, v in texts.items()},
    }


def shell(
    run_dir: Path,
    script: str,
    *,
    path_env: str,
    binds: list | None = None,
    timeout: float = 120,
) -> dict:
    """Do a shell script in the sandbox with no login token (for the setup and for the checks)."""
    return run(
        run_dir,
        ["bash", "-c", script],
        env=base_env(path_env),
        timeout=timeout,
        binds=binds,
        memory_max=None,
    )


@contextlib.contextmanager
def _folder_of(run_dir: Path, rel: str):
    """Open the folder of the file `rel` of a run. Give (file descriptor, file name).

    The session can put a link in the place of each file and each folder of its home. A path
    then goes to a file of the user. Thus this function opens one folder after the other and
    does not follow a link: a link is an OSError.
    """
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    *folders, name = rel.split("/")
    fd = os.open(run_dir, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for folder in folders:
            inner = os.open(folder, flags, dir_fd=fd)
            os.close(fd)
            fd = inner
        yield fd, name
    finally:
        os.close(fd)


def read_file(run_dir: Path, rel: str) -> str:
    """Give the text of a file that the session wrote, or "" if it is not a usual file.

    The text has MAX_READ bytes at most. With O_NONBLOCK, a named pipe does not stop the job.
    """
    with contextlib.suppress(OSError), _folder_of(run_dir, rel) as (folder, name):
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder)
        with open(fd, "rb") as f:
            if stat.S_ISREG(os.fstat(fd).st_mode):
                return f.read(MAX_READ).decode(errors="replace")
    return ""


def json_lines(text: str) -> list:
    """Give each JSON object of a log. A session can write other lines into its logs."""
    found = []
    for line in text.splitlines():
        try:
            item = untrusted.loads(line)
        except ValueError:
            continue
        if isinstance(item, dict):
            found.append(item)
    return found


def scrub(run_dir: Path, token: str) -> None:
    """Remove the login data from the files of a run."""
    with (
        contextlib.suppress(OSError),
        _folder_of(run_dir, "home/.claude/.credentials.json") as (folder, name),
    ):
        if stat.S_ISREG(os.stat(name, dir_fd=folder, follow_symlinks=False).st_mode):
            os.unlink(name, dir_fd=folder)
    if not token:
        return
    for name in ("out.jsonl", "stderr.txt"):
        f = run_dir / name
        if f.is_file():
            data = f.read_bytes()
            if token.encode() in data:
                f.write_bytes(data.replace(token.encode(), b"<login-token>"))


def shim_calls(run_dir: Path) -> list:
    """Give the calls of the recorder programs."""
    return json_lines(read_file(run_dir, "home/.setup-bench/shims.jsonl"))


def checked_calls(calls: list) -> tuple[list, str]:
    """Give the calls with correct types, and the reason if one of them was malformed.

    The recorder always writes text values. A different value comes from the session itself.
    """
    good, fault = [], ""
    for call in calls:
        args = call.get("args") or []
        if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
            args, fault = [json.dumps(args)], "a call in the recorder log is malformed"
        shim = call.get("shim") or ""
        if not isinstance(shim, str):
            shim, fault = json.dumps(shim), "a call in the recorder log is malformed"
        good.append({"shim": shim, "args": args})
    return good, fault
