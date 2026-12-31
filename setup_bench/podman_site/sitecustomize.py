"""Give each container of the SWE-bench grader an explicit oom_score_adj value.

Python loads this file at the start of the grader process, because setup_bench/swe.py puts
its folder in PYTHONPATH of that process only.

The cause (found on 2026-12-12 with podman 6.2.0 and crun 1.31): a container that the
Podman API makes with no oom_score_adj value cannot do an exec. crun tries to write a lower
value into /proc/self/oom_score_adj, and a user without root access cannot do that:
"crun: write to `/proc/self/oom_score_adj`: Permission denied". The grader of SWE-bench
applies the patch with an exec, thus each grading failed with "Patch Apply Failed".
With the value of the current process, the exec works.
"""


def own_oom_score_adj(path: str = "/proc/self/oom_score_adj") -> int | None:
    """Give the oom_score_adj value of this process, or None if the file cannot be read."""
    try:
        with open(path) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


def patch_create(collection_cls, value: int | None) -> bool:
    """Make create() of the container collection add oom_score_adj if the caller gave none."""
    if value is None or getattr(collection_cls.create, "_oom_fix", False):
        return False
    original = collection_cls.create

    def create(self, *args, **kwargs):
        kwargs.setdefault("oom_score_adj", value)
        return original(self, *args, **kwargs)

    create._oom_fix = True
    collection_cls.create = create
    return True


def _install() -> None:
    try:
        from docker.models.containers import ContainerCollection
    except ImportError:
        return
    patch_create(ContainerCollection, own_oom_score_adj())


_install()
