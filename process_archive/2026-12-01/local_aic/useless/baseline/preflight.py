"""Guard against the 2 GiB no-GPU container that kills model construction."""

from pathlib import Path


def validate_memory_limit(limit_bytes):
    if limit_bytes is not None and limit_bytes <= 2 * 2**30:
        raise RuntimeError(
            f"container RAM limit is {limit_bytes / 2**30:.1f} GiB; "
            "this killed InternImage-L model construction. Start a GPU instance "
            "with a larger container RAM limit before training."
        )


def require_host_memory():
    path = Path("/sys/fs/cgroup/memory.max")
    if path.exists():
        value = path.read_text(encoding="ascii").strip()
        validate_memory_limit(None if value == "max" else int(value))
