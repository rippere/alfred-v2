"""path_flock contract tests (written by verify)."""
import inspect
import subprocess
import sys
import threading
import time

import pytest

from alfred.core.locking import path_flock
from alfred.store import graph

PROBE = "import fcntl,os,sys\nfd=os.open(sys.argv[1],os.O_CREAT|os.O_RDWR,0o644)\ntry:\n    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)\nexcept BlockingIOError:\n    sys.exit(3)\n"


def probe(p):
    r = subprocess.run([sys.executable, "-c", PROBE, str(p)], capture_output=True, text=True, timeout=60)
    assert r.returncode in (0, 3), r.stderr
    return "BLOCKED" if r.returncode == 3 else "FREE"


def in_thread(fn, timeout=60):
    out = {}

    def run():
        try:
            out["value"] = fn()
        except BaseException as e:
            out["error"] = e

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout)
    assert not t.is_alive(), "hung (deadlock?)"
    if "error" in out:
        raise out["error"]
    return out.get("value")


def test_exclusive_across_processes(tmp_path):
    lock = tmp_path / "x.lock"

    def body():
        with path_flock(lock):
            assert lock.exists()
            assert probe(lock) == "BLOCKED"
        assert probe(lock) == "FREE"

    in_thread(body)


def test_reentrant_same_thread_released_at_outermost(tmp_path):
    lock = tmp_path / "x.lock"
    (tmp_path / "d").mkdir()
    alt = tmp_path / "d" / ".." / "x.lock"

    def body():
        seen = []
        with path_flock(lock):
            with path_flock(str(alt)):
                with path_flock(lock, timeout=1):
                    seen.append(probe(lock))
                seen.append(probe(lock))
            seen.append(probe(lock))
        seen.append(probe(lock))
        return seen

    assert in_thread(body) == ["BLOCKED", "BLOCKED", "BLOCKED", "FREE"]


def test_released_on_exception(tmp_path):
    lock = tmp_path / "x.lock"

    def body():
        with pytest.raises(RuntimeError):
            with path_flock(lock):
                with path_flock(lock):
                    raise RuntimeError("boom")
        return probe(lock)

    assert in_thread(body) == "FREE"


def test_other_thread_blocks_until_release(tmp_path):
    lock = tmp_path / "x.lock"
    order = []
    held, release = threading.Event(), threading.Event()

    def first():
        with path_flock(lock):
            order.append("first-enter")
            held.set()
            release.wait(10)
            order.append("first-exit")

    def second():
        with path_flock(lock):
            order.append("second-enter")

    t1 = threading.Thread(target=first, daemon=True)
    t2 = threading.Thread(target=second, daemon=True)
    t1.start()
    assert held.wait(10)
    t2.start()
    t2.join(1)
    assert t2.is_alive(), "second thread entered while first held the lock"
    release.set()
    t1.join(10)
    t2.join(10)
    assert order == ["first-enter", "first-exit", "second-enter"]


def test_timeout_raises_timeouterror(tmp_path):
    lock = tmp_path / "x.lock"
    held, release = threading.Event(), threading.Event()

    def holder():
        with path_flock(lock):
            held.set()
            release.wait(30)

    t = threading.Thread(target=holder, daemon=True)
    t.start()
    assert held.wait(10)

    def contend():
        start = time.monotonic()
        with pytest.raises(TimeoutError):
            with path_flock(lock, timeout=0.3):
                pass
        return time.monotonic() - start

    try:
        elapsed = in_thread(contend, timeout=15)
    finally:
        release.set()
        t.join(10)
    assert 0.2 <= elapsed < 10

    def after():
        with path_flock(lock, timeout=5):
            return probe(lock)

    assert in_thread(after) == "BLOCKED"


def test_graphstore_transaction_uses_path_flock(tmp_path):
    src = inspect.getsource(graph.GraphStore.transaction)
    assert "path_flock(" in src
    assert "fcntl.flock" not in src
    lock = tmp_path / "graph.pkl.lock"
    store = graph.GraphStore(tmp_path / "graph.pkl")

    def body():
        seen = []
        with store.transaction() as s:
            assert s is store
            seen.append(probe(lock))
            with path_flock(lock, timeout=1):
                seen.append(probe(lock))
        seen.append(probe(lock))
        return seen

    assert in_thread(body) == ["BLOCKED", "BLOCKED", "FREE"]
