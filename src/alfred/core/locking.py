"""Reentrant, cross-process exclusive file lock."""
from __future__ import annotations

import fcntl
import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

_POLL_INTERVAL = 0.05


class _PathState:
    """Per-path lock state, shared by every path_flock() call in this process."""

    def __init__(self) -> None:
        self.rlock = threading.RLock()
        # Nesting depth of the thread holding rlock; only touched under rlock.
        self.depth = 0


_registry_guard = threading.Lock()
_flock_state: dict[str, _PathState] = {}


def _state_for_path(path: Path) -> _PathState:
    key = str(path.resolve())
    with _registry_guard:
        return _flock_state.setdefault(key, _PathState())


def _acquire_flock(fd: int, lock_path: Path, deadline: float | None) -> None:
    if deadline is None:
        fcntl.flock(fd, fcntl.LOCK_EX)
        return
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"timed out waiting for lock {lock_path}") from None
            time.sleep(min(_POLL_INTERVAL, remaining))


@contextmanager
def path_flock(lock_path: str | Path, timeout: float | None = None) -> Iterator[None]:
    """Hold an exclusive flock on lock_path, creating the file if needed.

    Excludes other processes and other threads. Raises TimeoutError if the
    lock is not acquired within `timeout` seconds; None waits forever.

    flock(2) locks belong to the open-file-description, not the thread, so a
    nested call that opened a second fd would block forever on the lock its
    own thread already holds. Instead, a per-path RLock admits one thread at a
    time, and a depth counter lets nested calls skip the flock: it is taken by
    the outermost call and released when that call exits.
    """
    lock_path = Path(lock_path)
    deadline = None if timeout is None else time.monotonic() + timeout
    state = _state_for_path(lock_path)
    if not state.rlock.acquire(timeout=-1 if timeout is None else max(0, timeout)):
        raise TimeoutError(f"timed out waiting for lock {lock_path}")
    try:
        if state.depth > 0:
            # Holding rlock with depth > 0 means this thread owns the flock.
            state.depth += 1
            try:
                yield
            finally:
                state.depth -= 1
            return

        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
        try:
            _acquire_flock(fd, lock_path, deadline)
            state.depth = 1
            try:
                yield
            finally:
                state.depth = 0
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)
    finally:
        state.rlock.release()
