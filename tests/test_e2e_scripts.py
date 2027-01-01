"""End-to-end tests of the shell scripts `bin/install-gate` and `bin/codex-jail`.

Each test starts the real script, as a user does. Stand-ins take the place of `systemctl`,
of the `setup-bench` command and of the Codex program. No test changes the systemd units of
the user, and no test starts the real Codex.
"""

import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SYSTEM_PATH = "/usr/local/bin:/usr/bin:/bin"
SERVICE = "setup-bench-watch.service"
TIMER = "setup-bench-watch.timer"

# A stand-in for a program. It writes its name and its arguments into the file $CALLS.
# It fails if one of its arguments is the word in the given environment variable.
STAND_IN = """#!/bin/sh
echo "{name} $*" >> "$CALLS"
for word in "$@"; do
  if [ "$word" = "${{{fails}:-}}" ]; then exit {code}; fi
done
"""

# A stand-in for the Codex program. It writes what it can see into the answer file.
CODEX_JS = """const fs = require("fs");
const args = process.argv.slice(2);
const probes = JSON.parse(fs.readFileSync("probes.json", "utf8"));
function look(path) {
  try {
    if (fs.statSync(path).isDirectory()) return fs.readdirSync(path).sort();
    return fs.readFileSync(path, "utf8");
  } catch (e) {
    return "ERROR " + e.code;
  }
}
function write(path) {
  try {
    fs.writeFileSync(path, "written in the jail\\n");
    return "ok";
  } catch (e) {
    return "ERROR " + e.code;
  }
}
const report = {
  args: args,
  cwd: process.cwd(),
  env: process.env,
  prompt: fs.readFileSync(0, "utf8"),
  seen: Object.fromEntries(probes.read.map((p) => [p, look(p)])),
  written: Object.fromEntries(probes.write.map((p) => [p, write(p)])),
};
fs.writeFileSync(args[args.indexOf("-o") + 1], JSON.stringify(report));
process.exitCode = probes.exit;
"""

USE = "Use: bin/codex-jail WORK_DIR < prompt.txt\n"
UNDONE = (
    "The timer is off and the links are removed. "
    "The results in ~/.local/share/setup-bench stay.\n"
)
FAILED = "The install failed. The script stops the timer and removes the links.\n"


def temp_dir(case: unittest.TestCase, prefix: str, base: str | None = None) -> Path:
    path = Path(tempfile.mkdtemp(prefix=prefix, dir=base)).resolve()
    case.addCleanup(shutil.rmtree, path, ignore_errors=True)
    return path


def program(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)
    return path


class InstallGate(unittest.TestCase):
    """bin/install-gate: the links, the timer and the undo."""

    def setUp(self):
        self.dir = temp_dir(self, "sb-install-")
        if "/.treehouse/" in f"{self.dir}/" or "/.claude/worktrees/" in f"{self.dir}/":
            self.skipTest("the temporary folder is in a temporary worktree")
        self.home = self.dir / "home"
        self.home.mkdir()
        self.calls = self.dir / "calls.txt"
        self.tools = self.dir / "tools"
        program(
            self.tools / "systemctl",
            STAND_IN.format(name="systemctl", fails="SYSTEMCTL_FAILS", code=1),
        )
        # The timer finds these two programs in the folder for the programs of the user.
        for name in ("claude", "bwrap"):
            program(self.home / ".local/bin" / name, "#!/bin/sh\n")
        self.repo = self.copy_repo(self.dir / "main" / "setup-bench")
        units = self.home / ".config/systemd/user"
        self.places = {
            "setup-bench": self.home / ".local/bin/setup-bench",
            SERVICE: units / SERVICE,
            TIMER: units / TIMER,
        }

    def copy_repo(self, dst: Path) -> Path:
        """Make a repository folder with the real install script and the real unit files."""
        (dst / "bin").mkdir(parents=True)
        shutil.copy(REPO / "bin/install-gate", dst / "bin/install-gate")
        program(
            dst / "bin/setup-bench",
            STAND_IN.format(name="setup-bench", fails="SETUP_BENCH_FAILS", code=3),
        )
        shutil.copytree(REPO / "systemd", dst / "systemd")
        return dst

    def baseline(self) -> Path:
        path = self.home / ".local/share/setup-bench/baseline.json"
        path.parent.mkdir(parents=True)
        path.write_text("{}\n")
        return path

    def script(self, *args, repo=None, start=None, **env):
        return subprocess.run(
            [str(start or (repo or self.repo) / "bin/install-gate"), *args],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
            env={
                "HOME": str(self.home),
                "PATH": f"{self.tools}:{SYSTEM_PATH}",
                "CALLS": str(self.calls),
                **env,
            },
        )

    def called(self) -> list:
        return self.calls.read_text().splitlines() if self.calls.exists() else []

    def links(self) -> dict:
        return {
            name: os.readlink(path)
            for name, path in self.places.items()
            if path.is_symlink()
        }

    def targets(self, repo=None) -> dict:
        repo = repo or self.repo
        return {
            "setup-bench": f"{repo}/bin/setup-bench",
            SERVICE: f"{repo}/systemd/{SERVICE}",
            TIMER: f"{repo}/systemd/{TIMER}",
        }

    def test_no_install_if_the_timer_cannot_find_claude(self):
        self.baseline()
        (self.home / ".local/bin/claude").rename(self.tools / "claude")
        # The computer of the test can have `claude` in /usr/bin.
        unit = self.repo / "systemd" / SERVICE
        text = re.sub(r"(?<=PATH=%h/\.local/bin):.*", "", unit.read_text())
        unit.write_text(text)
        done = self.script()
        self.assertEqual((done.returncode, done.stdout), (2, ""))
        self.assertIn("The timer cannot find 'claude'", done.stderr)
        self.assertIn(f"{self.home}/.local/bin", done.stderr)
        self.assertEqual((self.links(), self.called()), ({}, []))

    def test_install_makes_the_links_and_starts_the_timer(self):
        self.baseline()
        done = self.script()
        self.assertEqual((done.returncode, done.stderr), (0, ""))
        self.assertEqual(self.links(), self.targets())
        self.assertEqual(
            self.called(),
            [
                "systemctl --user daemon-reload",
                f"systemctl --user enable --now {TIMER}",
                "setup-bench watch",
            ],
        )
        self.assertEqual(
            done.stdout.splitlines(),
            [
                "Installed. The timer looks for a change of the Claude setup each 5 minutes.",
                f"Undo: {self.repo}/bin/install-gate --undo",
            ],
        )

    def test_the_script_finds_the_repository_through_a_link(self):
        self.baseline()
        link = self.dir / "install"
        link.symlink_to(self.repo / "bin/install-gate")
        done = self.script(start=link)
        self.assertEqual((done.returncode, done.stderr), (0, ""))
        self.assertEqual(self.links(), self.targets())

    def test_no_install_with_no_baseline(self):
        done = self.script()
        self.assertEqual(done.returncode, 2)
        self.assertEqual(
            done.stderr,
            f"No baseline. Do '{self.repo}/bin/setup-bench baseline' first.\n",
        )
        self.assertEqual((done.stdout, self.links(), self.called()), ("", {}, []))
        self.assertFalse((self.home / ".config").exists())

    def test_no_install_from_a_temporary_worktree(self):
        self.baseline()
        for sub in (".treehouse/pool/1/setup-bench", ".claude/worktrees/gate"):
            with self.subTest(sub=sub):
                repo = self.copy_repo(self.dir / "copy" / sub)
                done = self.script(repo=repo)
                self.assertEqual(done.returncode, 2)
                self.assertEqual(
                    done.stderr,
                    f"Do not install from a temporary worktree ({repo}). "
                    "Use the main copy of the repository.\n",
                )
                self.assertEqual(
                    (done.stdout, self.links(), self.called()), ("", {}, [])
                )

    def test_an_unknown_option_installs_nothing(self):
        self.baseline()
        for option in ("--help", "--uninstall"):
            done = self.script(option)
            self.assertEqual(done.returncode, 2)
            self.assertIn("bin/install-gate --undo", done.stderr)
        self.assertEqual((self.links(), self.called()), ({}, []))

    def test_a_second_install_gives_the_same_links(self):
        self.baseline()
        self.script()
        done = self.script()
        self.assertEqual((done.returncode, done.stderr), (0, ""))
        self.assertEqual(self.links(), self.targets())

    def test_an_install_replaces_an_old_link(self):
        self.baseline()
        old = self.dir / "old"
        old.mkdir()
        for path in self.places.values():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.symlink_to(old)
        done = self.script()
        self.assertEqual((done.returncode, done.stderr), (0, ""))
        self.assertEqual(self.links(), self.targets())
        # The old link pointed to a folder. That folder gets no new link.
        self.assertEqual(list(old.iterdir()), [])

    def test_an_install_keeps_a_file_that_is_not_a_link(self):
        self.baseline()
        own = self.places["setup-bench"]
        own.write_text("my script\n")
        done = self.script()
        self.assertEqual(done.returncode, 2)
        self.assertIn(f"{own} is not a link", done.stderr)
        self.assertEqual(own.read_text(), "my script\n")
        self.assertEqual((self.links(), self.called()), ({}, []))

    def test_a_failed_first_call_of_the_watcher_removes_the_install(self):
        self.baseline()
        done = self.script(SETUP_BENCH_FAILS="watch")
        self.assertEqual((done.returncode, done.stdout, done.stderr), (1, "", FAILED))
        self.assertEqual(self.links(), {})
        self.assertEqual(
            self.called(),
            [
                "systemctl --user daemon-reload",
                f"systemctl --user enable --now {TIMER}",
                "setup-bench watch",
                f"systemctl --user disable --now {TIMER}",
                "systemctl --user daemon-reload",
            ],
        )

    def test_a_timer_that_does_not_start_removes_the_install(self):
        self.baseline()
        done = self.script(SYSTEMCTL_FAILS="enable")
        self.assertEqual((done.returncode, done.stdout, done.stderr), (1, "", FAILED))
        self.assertEqual(self.links(), {})
        # The watcher does not start when the timer is not on.
        self.assertNotIn("setup-bench watch", self.called())
        self.assertEqual(
            self.called()[-2:],
            [
                f"systemctl --user disable --now {TIMER}",
                "systemctl --user daemon-reload",
            ],
        )

    def test_undo_stops_the_timer_and_removes_the_links(self):
        baseline = self.baseline()
        self.script()
        self.calls.unlink()
        done = self.script("--undo")
        self.assertEqual((done.returncode, done.stdout, done.stderr), (0, UNDONE, ""))
        self.assertEqual(self.links(), {})
        self.assertEqual(
            self.called(),
            [
                f"systemctl --user disable --now {TIMER}",
                "systemctl --user daemon-reload",
            ],
        )
        # The undo removes only the links. The results and the repository stay.
        self.assertTrue(baseline.exists())
        for target in self.targets().values():
            self.assertTrue(Path(target).is_file(), target)

    def test_undo_removes_the_links_when_the_timer_does_not_stop(self):
        self.baseline()
        self.script()
        done = self.script("--undo", SYSTEMCTL_FAILS="disable")
        self.assertEqual((done.returncode, done.stdout, done.stderr), (0, UNDONE, ""))
        self.assertEqual(self.links(), {})

    def test_undo_keeps_a_file_that_is_not_a_link(self):
        for path in self.places.values():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("a file of the user\n")
        done = self.script("--undo")
        self.assertEqual((done.returncode, done.stdout, done.stderr), (0, UNDONE, ""))
        for path in self.places.values():
            self.assertEqual(path.read_text(), "a file of the user\n")

    def test_undo_with_no_install_gives_no_error(self):
        done = self.script("--undo")
        self.assertEqual((done.returncode, done.stdout, done.stderr), (0, UNDONE, ""))


@unittest.skipUnless(
    shutil.which("bwrap") and shutil.which("node", path=SYSTEM_PATH),
    "the computer has no bwrap program or no node program in a system folder",
)
class CodexJail(unittest.TestCase):
    """bin/codex-jail: what the Codex program gets, and what it cannot read."""

    def setUp(self):
        self.dir = temp_dir(self, "sb-jail-")
        self.home = self.dir / "home"
        (self.home / ".codex").mkdir(parents=True)
        (self.home / ".codex/auth.json").write_text("the configuration of Codex\n")
        (self.home / "private.txt").write_text("a private file of the user\n")
        self.work = self.dir / "work"
        self.work.mkdir()
        self.pkg = self.dir / "lib/codex"
        program(self.pkg / "bin/codex.js", CODEX_JS)
        self.tools = self.dir / "tools"
        self.tools.mkdir()
        (self.tools / "codex").symlink_to(self.pkg / "bin/codex.js")

    def jail(self, *args, prompt="the prompt\n", path=None, cwd=None, **env):
        return subprocess.run(
            [str(REPO / "bin/codex-jail"), *args],
            input=prompt,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
            cwd=cwd,
            env={
                "HOME": str(self.home),
                "PATH": path or f"{self.tools}:{SYSTEM_PATH}",
                **env,
            },
        )

    def report(self, read=(), write=(), **kw) -> dict:
        """Start the jail with the stand-in. Give what the stand-in saw."""
        probes = {"read": [str(p) for p in read], "write": [str(p) for p in write]}
        (self.work / "probes.json").write_text(json.dumps(probes))
        done = self.jail(str(self.work), **kw)
        self.assertEqual((done.returncode, done.stderr), (0, ""))
        return json.loads((self.work / "codex-answer.md").read_text())

    def test_codex_gets_the_prompt_and_the_fixed_arguments(self):
        report = self.report(prompt="Is rule A1 correct?\n")
        self.assertEqual(report["prompt"], "Is rule A1 correct?\n")
        self.assertEqual(report["cwd"], "/home/judge/work")
        self.assertEqual(
            report["args"],
            [
                "exec",
                "--skip-git-repo-check",
                "--sandbox",
                "danger-full-access",
                "-o",
                "/home/judge/work/codex-answer.md",
                "-",
            ],
        )

    def test_codex_gets_no_environment_variable_of_the_caller(self):
        report = self.report(
            CLAUDE_CODE_MESSAGING_TOKEN="a-token-of-the-caller",
            SOME_API_KEY="a-key-of-the-caller",
        )
        self.assertEqual(
            report["env"],
            {"HOME": "/home/judge", "PATH": SYSTEM_PATH, "PWD": "/home/judge/work"},
        )

    def test_the_jail_has_only_the_system_folders_and_the_folders_of_codex(self):
        seen = self.report(read=["/", "/home", "/home/judge"])["seen"]
        root = set(seen["/"])
        system = {"bin", "etc", "lib", "lib32", "lib64", "libx32", "sbin", "usr"}
        self.assertLessEqual(root, {"dev", "home", "proc", "run", "tmp"} | system)
        self.assertLessEqual({"dev", "etc", "home", "proc", "tmp", "usr"}, root)
        self.assertEqual(seen["/home"], ["judge"])
        self.assertEqual(seen["/home/judge"], [".codex", "codex-pkg", "work"])

    def test_codex_cannot_read_the_files_of_the_user(self):
        hidden = [self.home / "private.txt", REPO / "README.md"]
        for base in ("/tmp", "/var/tmp"):
            if os.access(base, os.W_OK):
                probe = temp_dir(self, "sb-jail-probe-", base) / "private.txt"
                probe.write_text("a private file of the user\n")
                hidden.append(probe)
        for path in hidden:
            # Each of these files is there for a program with no jail.
            self.assertTrue(path.is_file(), path)
        folders = [
            "/var",
            "/var/tmp",
            "/opt",
            "/srv",
            "/mnt",
            f"/run/user/{os.getuid()}",
        ]
        seen = self.report(read=[*hidden, *folders, "/tmp"])["seen"]
        self.assertEqual(seen.pop("/tmp"), [])
        self.assertEqual(
            seen, dict.fromkeys(map(str, [*hidden, *folders]), "ERROR ENOENT")
        )

    def test_codex_cannot_see_the_processes_of_the_computer(self):
        seen = self.report(read=["/proc", "/proc/1/cmdline"])["seen"]
        # The jail has its own process numbers. Number 1 is the jail program.
        self.assertLessEqual(len([name for name in seen["/proc"] if name.isdigit()]), 3)
        self.assertEqual(seen["/proc/1/cmdline"].split("\0")[0], "bwrap")

    def test_codex_can_read_its_configuration_and_the_name_servers(self):
        resolv = Path("/etc/resolv.conf")
        read = ["/home/judge/.codex/auth.json", "/run"]
        if resolv.is_file():
            read.append(resolv)
        seen = self.report(read=read)["seen"]
        self.assertEqual(
            seen["/home/judge/.codex/auth.json"], "the configuration of Codex\n"
        )
        real = str(resolv.resolve())
        if resolv.is_file():
            self.assertEqual(seen[str(resolv)], resolv.read_text())
        # The folder /run has only the file of the name servers, if that file is there.
        in_run = resolv.is_file() and real.startswith("/run/")
        self.assertEqual(
            seen["/run"], [Path(real).parts[2]] if in_run else "ERROR ENOENT"
        )

    def test_codex_can_write_only_to_the_work_folder_and_to_its_configuration(self):
        written = self.report(
            write=[
                "/home/judge/work/note.txt",
                "/home/judge/.codex/note.txt",
                "/home/judge/codex-pkg/note.txt",
                "/usr/note.txt",
                "/etc/note.txt",
            ]
        )["written"]
        self.assertEqual(
            written,
            {
                "/home/judge/work/note.txt": "ok",
                "/home/judge/.codex/note.txt": "ok",
                "/home/judge/codex-pkg/note.txt": "ERROR EROFS",
                "/usr/note.txt": "ERROR EROFS",
                "/etc/note.txt": "ERROR EROFS",
            },
        )
        self.assertEqual((self.work / "note.txt").read_text(), "written in the jail\n")
        self.assertTrue((self.home / ".codex/note.txt").is_file())
        self.assertFalse((self.pkg / "note.txt").exists())

    def test_the_exit_code_of_codex_comes_back(self):
        (self.work / "probes.json").write_text('{"read": [], "write": [], "exit": 7}')
        done = self.jail(str(self.work))
        self.assertEqual((done.returncode, done.stderr), (7, ""))

    def test_the_work_folder_can_be_a_relative_path(self):
        (self.work / "probes.json").write_text('{"read": [], "write": []}')
        done = self.jail("work", cwd=self.dir)
        self.assertEqual((done.returncode, done.stderr), (0, ""))
        self.assertTrue((self.work / "codex-answer.md").is_file())

    def test_a_wrong_call_shows_the_use_and_starts_no_jail(self):
        (self.work / "probes.json").write_text('{"read": [], "write": []}')
        file = self.dir / "file.txt"
        file.write_text("not a folder\n")
        calls = ((), (self.work, self.work), (self.dir / "no-such-folder",), (file,))
        for args in calls:
            with self.subTest(args=args):
                done = self.jail(*map(str, args))
                self.assertEqual(
                    (done.returncode, done.stdout, done.stderr), (2, "", USE)
                )
                self.assertFalse((self.work / "codex-answer.md").exists())

    @unittest.skipIf(
        shutil.which("codex", path=SYSTEM_PATH), "a system folder has a codex program"
    )
    def test_no_codex_program_gives_a_clear_message(self):
        done = self.jail(str(self.work), path=SYSTEM_PATH)
        self.assertEqual(
            (done.returncode, done.stdout, done.stderr),
            (2, "", "The codex program is not in the PATH.\n"),
        )
