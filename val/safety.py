"""Output-path resolution and per-run locking; output locations are unrestricted."""

import os
import sys
from contextlib import contextmanager
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
HOME = Path(__file__).resolve().parent


def inside(path, root=None):
    """Allow any run directory; optionally keep a saved artifact within its run."""
    path = Path(path).expanduser().resolve()
    if root is not None:
        try:
            path.relative_to(Path(root).resolve())
        except ValueError:
            raise ValueError("Saved artifact escapes its run directory: " + str(path))
    return path


def configure_runtime():
    """Avoid bytecode writes; do not block output paths, caches or downloads."""
    sys.dont_write_bytecode = True


@contextmanager
def exclusive_run(output):
    """Do not let two evaluation processes overwrite the same records."""
    output = inside(output)
    output.mkdir(parents=True, exist_ok=True)
    lock = output / ".running"
    try:
        descriptor = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as error:
        raise RuntimeError("Run already locked: {}. Inspect before removing a stale lock.".format(lock)) from error
    try:
        os.write(descriptor, str(os.getpid()).encode("ascii"))
        os.close(descriptor)
        yield
    finally:
        lock.unlink()
