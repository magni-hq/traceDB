"""tracedb put takes the ingest lock itself (TRACEDB_INGEST_LOCK); re-entrant for an ANCESTOR holder; a timeout -> rc 75.
Real processes and real flock(2) on a temp lock file; a local directory store, so no network."""
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import pytest
from test_redact import terms  # noqa: F401  (synthetic terms for the temporary main store)

ROOT = Path(__file__).resolve().parents[1]
PUT = [sys.executable, "-c", "import sys; from tracedb.cli import main; sys.exit(main(sys.argv[1:]))"]
PKG = PUT[2].split("from ")[1].split(".")[0]   # the package name, read from PUT (keeps it in one line of this file)
HOLD_PY = ("import fcntl, os, sys, time; fd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT); fcntl.flock(fd, fcntl.LOCK_EX); "
           "print('held', flush=True); time.sleep(float(sys.argv[2]))")


@pytest.mark.usefixtures("terms")
class IngestLock(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp(prefix="tdb-lock."))
        self.addCleanup(shutil.rmtree, self.d, True)
        self.lock = str(self.d / "ingest.lock")
        (self.d / "src").mkdir()
        (self.d / "src" / "a.txt").write_text("x\n")
        self.env = {**os.environ, "PYTHONPATH": str(ROOT), "TRACEDB_STORE": str(self.d / "store")}
        self.env.pop("TRACEDB_INGEST_LOCK", None)
        self.kids = []
        self.addCleanup(self._reap)

    def _reap(self):
        for p in self.kids:
            if p.poll() is None:
                p.kill()
                p.wait()
            if p.stdout is not None:
                p.stdout.close()

    def holder(self, seconds):
        p = subprocess.Popen([sys.executable, "-c", HOLD_PY, self.lock, str(seconds)], stdout=subprocess.PIPE, text=True)
        self.kids.append(p)
        self.assertEqual(p.stdout.readline().strip(), "held")
        return p

    def put(self, env_extra=None, argv_prefix=(), timeout=60):
        env = {**self.env, **(env_extra or {})}
        t0 = time.monotonic()
        r = subprocess.run([*argv_prefix, *PUT, "put", str(self.d / "src"), "--prefix", "t/"], env=env, capture_output=True,
                           text=True, timeout=timeout)
        return r, time.monotonic() - t0

    def test_1_unset_means_no_lock(self):
        self.holder(30)
        r, dt = self.put()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout)["added"], 1)
        self.assertLess(dt, 15)

    def test_1b_unset_takes_no_lock_at_all(self):                 # no default path anywhere: acquire() is a no-op
        code = ("import os, sys, json; sys.path.insert(0, sys.argv[1]); os.environ.pop('TRACEDB_INGEST_LOCK', None); "
                "from tracedb import ingest_lock as IL; print(json.dumps(IL.acquire()))")
        home = self.d / "home"; home.mkdir()
        r = subprocess.run([sys.executable, "-c", code, str(ROOT)], env={**self.env, "HOME": str(home)}, capture_output=True,
                           text=True, timeout=30)
        self.assertEqual(r.stdout.strip(), "null", r.stderr)
        self.assertEqual(list(home.rglob("*")), [])                # nothing created under HOME either

    def test_2_two_concurrent_holders_serialize(self):
        code = ("import os, sys, time, json; sys.path.insert(0, sys.argv[2]); from tracedb import ingest_lock as IL; "
                "fd = IL.acquire(sys.argv[1], 30); t0 = time.time(); time.sleep(1.0); t1 = time.time(); os.close(fd); "
                "print(json.dumps([t0, t1]))")
        ps = [subprocess.Popen([sys.executable, "-c", code, self.lock, str(ROOT)], stdout=subprocess.PIPE, text=True)
              for _ in range(2)]
        self.kids += ps
        iv = sorted(json.loads(p.communicate(timeout=60)[0]) for p in ps)
        self.assertGreaterEqual(iv[1][0], iv[0][1] - 0.01, iv)    # the second starts after the first released

    def test_3_the_literal_wrapper_form_does_not_wait(self):  # flock -w 900 L timeout 1800 tracedb put
        r, dt = self.put({"TRACEDB_INGEST_LOCK": self.lock, "TRACEDB_INGEST_LOCK_WAIT": "5"},
                         argv_prefix=("flock", "-w", "900", self.lock, "timeout", "1800"))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertLess(dt, 5)

    def test_4_a_non_ancestor_holder_makes_put_wait(self):
        self.holder(2.5)
        r, dt = self.put({"TRACEDB_INGEST_LOCK": self.lock, "TRACEDB_INGEST_LOCK_WAIT": "30"})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertGreaterEqual(dt, 2.0)

    def test_5_a_timeout_is_the_named_rc(self):
        self.holder(30)
        r, dt = self.put({"TRACEDB_INGEST_LOCK": self.lock, "TRACEDB_INGEST_LOCK_WAIT": "1"})
        self.assertEqual(r.returncode, 75, r.stdout + r.stderr)
        self.assertEqual(json.loads(r.stdout)["error"], "ingest lock timeout")

    def test_6_a_locker_that_exited_is_no_ancestor(self):  # the PID in /proc/locks is gone
        code = ("import fcntl, os, sys, time; fd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT); fcntl.flock(fd, fcntl.LOCK_EX); "
                "pid = os.fork()\nif pid == 0:\n    os.setsid(); n = os.open(os.devnull, os.O_RDWR); os.dup2(n, 1); os.dup2(n, 2); "
                "time.sleep(30); os._exit(0)\nprint(pid, flush=True)")
        p = subprocess.run([sys.executable, "-c", code, self.lock], capture_output=True, text=True, timeout=10)
        keeper = int(p.stdout.strip())                             # the locker exited; its child keeps the fd (and the lock)
        try:
            r, dt = self.put({"TRACEDB_INGEST_LOCK": self.lock, "TRACEDB_INGEST_LOCK_WAIT": "1"})
            self.assertEqual(r.returncode, 75, r.stdout + r.stderr)
        finally:
            os.kill(keeper, 9)

    def test_7_an_ancestor_listed_as_holder_but_without_the_fd_is_not_trusted(self):   # the 'reused PID' case
        # this test process locks, hands the fd to a forked keeper, closes its own: /proc/locks still names THIS pid (an
        # ancestor of the put) as the holder, but it holds no fd on the file -> put must wait, not skip
        fd = os.open(self.lock, os.O_RDWR | os.O_CREAT)
        fcntl.flock(fd, fcntl.LOCK_EX)
        keeper = os.fork()
        if keeper == 0:
            os.setsid()
            time.sleep(30)
            os._exit(0)
        os.close(fd)
        try:
            r, dt = self.put({"TRACEDB_INGEST_LOCK": self.lock, "TRACEDB_INGEST_LOCK_WAIT": "1"})
            self.assertEqual(r.returncode, 75, r.stdout + r.stderr)
        finally:
            os.kill(keeper, 9)
            os.waitpid(keeper, 0)

    def test_9_an_ancestor_flock_on_another_file_is_not_the_ingest_lock(self):
        # this test process (an ancestor of the put) holds a flock on a DIFFERENT file and an open, UNLOCKED fd on the
        # ingest file, while a non-ancestor holds the ingest lock: put must wait (the device + inode match is what counts)
        other = os.open(str(self.d / "other.lock"), os.O_RDWR | os.O_CREAT)
        fcntl.flock(other, fcntl.LOCK_EX)
        self.holder(30)
        plain = os.open(self.lock, os.O_RDWR)
        try:
            r, dt = self.put({"TRACEDB_INGEST_LOCK": self.lock, "TRACEDB_INGEST_LOCK_WAIT": "1"})
            self.assertEqual(r.returncode, 75, r.stdout + r.stderr)
        finally:
            os.close(plain)
            os.close(other)

    def test_10_put_queued_first_is_not_starved_by_a_later_flock_waiter(self):
        """A LOCK_NB poll loses every hand-off to a blocked `flock -w` waiter; acquire() must wait in the kernel queue."""
        h = self.holder(1.5)
        code = (f"import os, sys, time; from {PKG} import ingest_lock as IL; "
                "print('waiting', flush=True); fd = IL.acquire(sys.argv[1], 30); print(time.time(), flush=True); "
                "time.sleep(1.0); os.close(fd)")
        a = subprocess.Popen([sys.executable, "-c", code, self.lock], env=self.env, stdout=subprocess.PIPE, text=True)
        self.kids.append(a)
        self.assertEqual(a.stdout.readline().strip(), "waiting")
        time.sleep(0.5)                                            # acquire() is queued before the wrapper arrives
        b = subprocess.Popen(["flock", "-w", "30", self.lock, sys.executable, "-c",
                              "import time; print(time.time(), flush=True); time.sleep(1.0)"], stdout=subprocess.PIPE, text=True)
        self.kids.append(b)
        ta, tb = float(a.stdout.readline()), float(b.stdout.readline())
        h.wait(timeout=30)
        self.assertLess(ta, tb, "the later flock waiter took the lock first")

    def test_11_blocking_wait_still_times_out_and_leaves_no_alarm(self):
        code = (f"import json, signal, sys; from {PKG} import ingest_lock as IL; "
                "r = 'held'\ntry:\n    IL.acquire(sys.argv[1], 1)\nexcept IL.LockTimeout:\n    r = 'timeout'\n"
                "print(json.dumps([r, signal.getitimer(signal.ITIMER_REAL)[0], signal.getsignal(signal.SIGALRM) == signal.SIG_DFL]))")
        self.holder(30)
        r = subprocess.run([sys.executable, "-c", code, self.lock], env=self.env, capture_output=True, text=True, timeout=30)
        self.assertEqual(json.loads(r.stdout), ["timeout", 0.0, True], r.stderr)

    def test_12_a_handler_set_outside_python_means_poll_not_block(self):
        code = (f"import json, os, signal, sys; from {PKG} import ingest_lock as IL; "
                "signal.getsignal = lambda s: None\n"                 # what getsignal reports for a C-level handler
                "fd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT)\n"
                "print(json.dumps(IL._blocking_wait(fd, 1, sys.argv[1])))")
        r = subprocess.run([sys.executable, "-c", code, self.lock], env=self.env, capture_output=True, text=True, timeout=30)
        self.assertEqual(json.loads(r.stdout), False, r.stderr)

    def test_inherited_writer_requires_granted_exclusive_flock(self):
        import importlib
        import io
        from unittest.mock import patch
        locks = importlib.import_module(PKG + ".ingest_lock")
        Path(self.lock).touch()
        target = os.stat(self.lock)
        unrelated = os.stat(self.d)
        record = b"lock: 1: FLOCK ADVISORY WRITE 123"
        with patch.object(os, "listdir", return_value=["5", "6", "7"]):
            for line, expected in [
                (record, 123), (record[:-3] + b"0", 0), (record + b"0", 1230), (record[:-4], None),
                (record[:-3] + b"?", None), (b"", None),
                (record.replace(b"lock:", b"note:"), None),
                (record.replace(b"WRITE", b"READ"), None),
                (record.replace(b"FLOCK", b"POSIX"), None),
                (record.replace(b"ADVISORY", b"OTHER"), None),
                (record.replace(b"1:", b"1: ->"), None),
            ]:
                with self.subTest(line=line), \
                        patch.object(os, "fstat", side_effect=[OSError(), unrelated, target]) as stat, \
                        patch("builtins.open", return_value=io.BytesIO(b"pos: 0\n" + line)) as info:
                    self.assertEqual(locks._inherited_writer(self.lock), expected)
                    self.assertEqual(stat.call_count, 3)
                    info.assert_called_once_with("/proc/self/fdinfo/7", "rb")
        with patch.object(os, "listdir", side_effect=OSError()):
            self.assertEqual(locks._inherited_writer(self.lock), None)

    def test_orphan_rejected_before_open_or_wait(self):
        import importlib
        from unittest.mock import patch
        locks = importlib.import_module(PKG + ".ingest_lock")
        with patch.object(locks, "held_by_ancestor", return_value=False), \
                patch.object(locks, "_inherited_writer", return_value=0), \
                patch.object(os, "open", side_effect=AssertionError("opened a second descriptor")), \
                patch.object(locks, "_blocking_wait", side_effect=AssertionError("entered wait")):
            for delay in (0, 3, None):
                with self.subTest(delay=delay), self.assertRaisesRegex(locks.LockTimeout, "inherited"):
                    locks.acquire(self.lock, wait_s=delay)

    def test_inherited_dead_writer_fails_closed(self):
        import importlib
        locks = importlib.import_module(PKG + ".ingest_lock")
        if not sys.platform.startswith("linux"):
            self.skipTest("requires Linux fdinfo")
        with open(self.lock, "w") as shared, open(self.lock, "r") as other:
            fd = shared.fileno()
            code = "import sys, fcntl; fcntl.flock(int(sys.argv[1]), fcntl.LOCK_EX)"
            subprocess.run([sys.executable, "-c", code, str(fd)], pass_fds=[fd], check=True)
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=1) as worker:
                for delay in (0, 3):
                    with self.assertRaisesRegex(locks.LockTimeout, "inherited from an exited writer"):
                        locks.acquire(self.lock, wait_s=delay)
                    with self.assertRaisesRegex(locks.LockTimeout, "inherited from an exited writer"):
                        worker.submit(locks.acquire, self.lock, wait_s=delay).result(timeout=15)
            with self.assertRaises(BlockingIOError):
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            other_path = self.lock + ".other"
            os.close(locks.acquire(other_path, wait_s=0))
            self.assertTrue(Path(other_path).exists())
            fcntl.flock(shared, fcntl.LOCK_UN)
            acquired = locks.acquire(self.lock, wait_s=0)
            try:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            finally:
                os.close(acquired)

    def test_8_no_machine_path_in_the_module(self):  # this repository holds no machine path
        src = (ROOT / "tracedb" / "ingest_lock.py").read_text()
        self.assertIsNone(re.search(r"[\"'](?:/home/|/Users/|/root/|~/)", src))     # no absolute / home path literal


class LiveInheritance(unittest.TestCase):
    def test_verified_retry_or_closed_without_a_second_open(self):
        import importlib
        from unittest.mock import patch
        locks = importlib.import_module(PKG + ".ingest_lock")
        with tempfile.NamedTemporaryFile() as file:
            fcntl.flock(file, fcntl.LOCK_EX)
            with patch.object(os, "open", side_effect=AssertionError("second open")), \
                    patch.object(locks, "held_by_ancestor", side_effect=[False, False]) as check:
                with self.assertRaisesRegex(locks.LockTimeout, "unverified inherited"):
                    locks.acquire(file.name, wait_s=0)
                self.assertEqual(check.call_count, 2)

    def test_parent_disappears_from_first_table_read(self):
        code = """
import sys
from unittest.mock import patch
import importlib
lock = importlib.import_module(sys.argv[2] + ".ingest_lock")
path = sys.argv[1]
original = lock.holders
with patch.object(lock, 'holders', side_effect=[[], original(path)]) as lookups:
    if lock.acquire(path, wait_s=0) is not None or lookups.call_count != 2:
        sys.exit(2)
"""
        with tempfile.NamedTemporaryFile() as file:
            fcntl.flock(file, fcntl.LOCK_EX)
            subprocess.run([sys.executable, "-B", "-c", code, file.name, PKG], check=True,
                           cwd=ROOT, pass_fds=[file.fileno()], timeout=20)


if __name__ == "__main__":
    unittest.main()
