"""The ingest lock that `tracedb put` takes itself, so a writer never depends on remembering a wrapper.

Configuration is the environment only (this repository holds no machine path):
- TRACEDB_INGEST_LOCK: the lock file. Unset or empty: put takes NO lock (the behaviour before this module).
- TRACEDB_INGEST_LOCK_WAIT: seconds to wait for it (default 900). On timeout put exits with RC_LOCK_TIMEOUT.

Re-entrancy without a marker: when an ANCESTOR of this process already holds the lock (the usual wrapper form
`flock -w 900 "$TRACEDB_INGEST_LOCK" timeout 1800 tracedb put ...`), put proceeds without taking it. A holder counts as
an ancestor only if all of these are true:
- its PID is in /proc/locks as a granted (not waiting) FLOCK on the lock file's device and inode;
- that PID is in this process's live parent chain;
- that PID has an open fd on the same inode right now.
So a locker that exited (its PID dead, or reused by an unrelated process that happens to be an ancestor) is never taken
for an ancestor. If we inherited the orphaned lock ourselves, fail closed immediately.
"""
from __future__ import annotations

import errno
import fcntl
import os
import signal
import threading
import time

RC_LOCK_TIMEOUT = 75          # EX_TEMPFAIL: the ingest lock was not free within TRACEDB_INGEST_LOCK_WAIT


class LockTimeout(Exception):
    pass


def _ppid(pid: int) -> int | None:
    try:
        with open(f"/proc/{pid}/stat") as f:
            s = f.read()
        return int(s[s.rindex(")") + 2:].split()[1])      # field 4; the comm field may contain spaces / parens
    except (OSError, ValueError, IndexError):
        return None


def ancestors(pid: int | None = None) -> list[int]:
    out, p = [], _ppid(pid or os.getpid())
    while p and p > 1 and p not in out:
        out.append(p)
        p = _ppid(p)
    return out


def _key(st: os.stat_result) -> tuple[int, int, int]:
    return os.major(st.st_dev), os.minor(st.st_dev), st.st_ino


def holders(path: str) -> list[int]:
    """PIDs with a GRANTED flock on path's device + inode, from /proc/locks (lines with '->' are waiters)."""
    try:
        want = _key(os.stat(path))
        with open("/proc/locks") as table:
            lines = table.read().splitlines()
    except OSError:
        return []
    out = []
    for ln in lines:
        f = ln.split()
        if len(f) < 6 or "->" in f[:2] or f[1] != "FLOCK":
            continue
        try:
            maj, mnr, ino = f[5].split(":")
            if (int(maj, 16), int(mnr, 16), int(ino)) == want:
                out.append(int(f[4]))
        except ValueError:
            continue
    return out


def _has_fd_on(pid: int, st: os.stat_result) -> bool:
    d = f"/proc/{pid}/fd"
    try:
        for fd in os.listdir(d):
            try:
                s = os.stat(os.path.join(d, fd))
            except OSError:
                continue
            if (s.st_dev, s.st_ino) == (st.st_dev, st.st_ino):
                return True
    except OSError:
        return False
    return False


def held_by_ancestor(path: str, pid: int | None = None) -> bool:
    try:
        st = os.stat(path)
    except OSError:
        return False
    anc = set(ancestors(pid))
    return any(h in anc and _has_fd_on(h, st) for h in holders(path))


def _inherited_writer(path: str) -> int | None:
    """A granted exclusive flock on an inherited description blocks its own recipient.
    Opening a second description and waiting on it would stall the entire queue.
    A missing procfs hint must never grant access.
    """
    try:
        target = os.stat(path)
        names = os.listdir("/proc/self/fd")
    except OSError:
        return None
    for name in names:
        try:
            if not os.path.samestat(target, os.fstat(int(name))):
                continue
            with open(f"/proc/self/fdinfo/{name}", "rb") as info:
                for line in info:
                    fields = line.split()
                    if (len(fields) >= 6 and fields[0] == b"lock:"
                            and fields[2:5] == [b"FLOCK", b"ADVISORY", b"WRITE"]
                            and fields[5].isdigit()):
                        return int(fields[5])
        except OSError:
            continue
    return None


class _Expired(Exception):
    pass


def _blocking_wait(fd: int, wait_s: float, path: str) -> bool:
    """Wait in the kernel's queue for the lock (a blocking flock under a one-shot SIGALRM), so put takes its turn among
    `flock -w` wrappers. A 0.2 s LOCK_NB poll loses every hand-off to a blocked waiter and could starve while any
    wrapper waits. -> True when the lock is held. Raises LockTimeout when wait_s ran out. False when a blocking wait
    is not possible here (not the main thread, or SIGALRM / ITIMER_REAL is already in use): the caller polls."""
    if threading.current_thread() is not threading.main_thread() or wait_s <= 0:
        return False
    # None = a handler set outside Python: in use, and signal.signal(SIGALRM, None) could not restore it
    if signal.getitimer(signal.ITIMER_REAL)[0] or signal.getsignal(signal.SIGALRM) is not signal.SIG_DFL:
        return False

    def expire(_sig, _frm):
        raise _Expired()
    prev = signal.signal(signal.SIGALRM, expire)
    try:
        signal.setitimer(signal.ITIMER_REAL, wait_s)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
        return True
    except _Expired:
        os.close(fd)
        raise LockTimeout(f"ingest lock {path} not free after {wait_s:.0f} s") from None
    finally:
        signal.signal(signal.SIGALRM, prev)


def acquire(path: str | None = None, wait_s: float | None = None):
    """-> an open fd holding the lock (close it to release), or None when no lock is configured or an ancestor holds it.
    Raises LockTimeout after wait_s or immediately for an inherited orphaned lock."""
    path = path if path is not None else (os.environ.get("TRACEDB_INGEST_LOCK") or "")
    if not path:
        return None
    if held_by_ancestor(path):
        return None
    writer = _inherited_writer(path)
    if writer is not None:
        if not os.path.exists(f"/proc/{writer}"):
            raise LockTimeout(f"ingest lock {path} inherited from an exited writer")
        # A transient table miss must not queue this process behind its parent.
        # Only the full parent, inode and holder check can authorize re-entry.
        if held_by_ancestor(path):
            return None
        raise LockTimeout(f"ingest lock {path} has an unverified inherited writer")
    wait_s = float(wait_s if wait_s is not None else os.environ.get("TRACEDB_INGEST_LOCK_WAIT", "900"))
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o664)
    if _blocking_wait(fd, wait_s, path):
        return fd
    t0 = time.monotonic()
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except OSError as e:
            if e.errno not in (errno.EWOULDBLOCK, errno.EAGAIN):
                os.close(fd)
                raise
        if time.monotonic() - t0 >= wait_s:
            os.close(fd)
            raise LockTimeout(f"ingest lock {path} not free after {wait_s:.0f} s")
        time.sleep(0.2)
