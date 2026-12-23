"""The initial catalog rebuild must not occupy the shared ingest lock."""
import os
import shutil
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from tools import publish_ops as pub
from tracedb import LocalBackend, Store


class PublishSync(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)

    def test_compaction_after_refresh(self):
        backend = LocalBackend(str(self.home / "bucket"))
        w, r = [Store(backend, cache_dir=str(self.home / name), name="t") for name in ("w", "r")]
        w.put([("one", b"1", None)])
        pub.sync_catalog(r, False)
        self.assertEqual(r.count(), 1)
        w.put([("two", b"2", None)])
        pub.sync_catalog(r, True)
        self.assertEqual(r.count(), 2)
        w.put([("three", b"3", None)])
        merged = w.compact()["segment"]
        record = backend.get(f"segments/{merged}.from")
        backend.delete(f"segments/{merged}.from")
        with self.assertRaisesRegex(SystemExit, "retry"):  # only the merge can be read: too long for this caller
            pub.sync_catalog(r, True)
        self.assertEqual(r.count(), 2)
        backend.put_if_absent(f"segments/{merged}.from", record)
        pub.sync_catalog(r, True)
        self.assertEqual(r.count(), 3)
        pub.sync_catalog(r, False)
        pub.sync_catalog(r, True)
        self.assertEqual(r.count(), 3)

    def test_busy(self):
        st = Mock()
        st.sync_incremental.return_value = {"behind": 1}
        with self.assertRaises(SystemExit):
            pub.sync_catalog(st, True)
        st.sync_incremental.assert_called_once_with(lock_wait=5)
        st.sync.assert_not_called()

    def test_cli(self):
        with patch.object(pub, "STORE", "fixture"), patch.object(pub, "DSTS", ["local"]), \
                patch.object(pub, "publish_root") as publish, patch("tracedb.store.open_store") as op:
            with patch.object(sys, "argv", ["tool", "--sync-only"]):
                pub.main()
            op.assert_called_once_with("fixture")
            op.return_value.sync.assert_called_once_with()
            publish.assert_not_called()
            for opts, inc in [([], False), (["--incremental"], True)]:
                with patch.object(sys, "argv", ["tool", "--root", "memory", *opts]):
                    pub.main()
                publish.assert_called_once_with("memory", False, inc)
                publish.reset_mock()

    def test_shell_lock_and_failed_digest(self):
        h = self.home
        for d in (".config/tracedb", "tracedb-work/venv/bin", "pb-intel", "tracedb-work/ops/topic"):
            (h / d).mkdir(parents=True)
        (h / ".config/tracedb/env").touch()
        (h / "tracedb-work/ops/topic/README.md").write_text("example")
        def script(name, text):
            path = h / "tracedb-work/venv/bin" / name
            path.write_text("#!/bin/bash\n" + text)
            path.chmod(0o700)
        for name in ("timeout", "flock"):
            binary = shutil.which(name, path=os.defpath)
            script(name, f'echo "{name} $1 $2 $3" >> "$HOME/budgets"\nexec "{binary}" "$@"')
        script("tracedb", "echo '[]'")
        script("python", r"""
if [[ $1 == -c ]]; then exec "$INTERPRETER" "$@"; fi
if flock -n "$HOME/pb-intel/.ingest.lock" true; then state=free; else state=held; fi
echo "$state ${*:2}" >> "$HOME/events"
[[ $2 != "$FAIL" ]]
""")
        shell = Path(pub.__file__).with_name("publish_changed.sh")
        digest = h / ".local/state/ops-publish/ops.digest"
        events = h / "events"
        for fail in ("--sync-only", "--root", "none"):
            events.write_text("")
            budgets = h / "budgets"
            budgets.write_text("")
            env = dict(HOME=str(h), PATH=str(h / "tracedb-work/venv/bin") + ":" + os.defpath, INTERPRETER=sys.executable, FAIL=fail)
            run = subprocess.run(["bash", str(shell)], env=env, capture_output=True, text=True)
            self.assertEqual(run.returncode, int(fail != "none"), run.stderr)
            expected = ["free --sync-only"]
            if fail != "--sync-only":
                expected.append("held --root ops --incremental")
            self.assertEqual(events.read_text().splitlines(), expected)
            limits = [line for line in budgets.read_text().splitlines()
                      if line.startswith(("timeout -k", "flock -w"))]
            wanted = ["timeout -k 30 900"]
            if fail != "--sync-only":
                wanted.extend([f"flock -w 3500 {h}/pb-intel/.ingest.lock", "timeout -k 30 900"])
            self.assertEqual(limits, wanted)
            self.assertEqual(digest.exists(), fail == "none")

    def test_busy_before_conflict_check_or_write(self):
        (self.home / "example.md").write_text("page")
        sources = {"example": (self.home, "*.md", "")}
        with patch.dict(sys.modules, {"ontolagni.build": Mock(), "ontolagni.publish": Mock()}), \
                patch.dict(pub.SOURCES, sources), patch.object(pub, "store_form") as form, \
                patch("tracedb.store.open_store") as op:
            st = op.return_value
            st.sync_incremental.return_value = {"behind": 2}
            with self.assertRaisesRegex(SystemExit, "catalog busy"):
                pub.publish_root("example", False, True)
            form.assert_not_called()
            st.put.assert_not_called()
            st.sync.assert_not_called()
            st.sync_incremental.assert_called_once_with(lock_wait=5)

    def test_direct_refresh_and_overlay_read_failures_propagate(self):
        (self.home / "example.md").write_text("page")
        sources = {"example": (self.home, "*.md", "")}
        with patch.dict(sys.modules, {"ontolagni.build": Mock(), "ontolagni.publish": Mock()}), \
                patch.dict(pub.SOURCES, sources), patch("tracedb.store.open_store") as op:
            st = op.return_value
            st.sync.side_effect = OSError("offline")
            with self.assertRaisesRegex(OSError, "offline"):
                pub.publish_root("example", False)
            st.sync.assert_called_once_with()
            st.sync_incremental.assert_not_called()
            st.put.assert_not_called()

            # After a successful refresh, the overlay must read the listed
            # pages and stop publication if any of those reads fails.
            st.sync.side_effect = None
            st.ls.return_value = [{"path": "example/one/README.md", "sha": "abc", "size": 4}]
            def offline(pages):
                self.assertEqual(list(pages), st.ls.return_value)
                raise OSError("page unavailable")

            st.read_files.side_effect = offline
            with patch.object(pub, "STATE", self.home), patch.object(pub, "store_form"), \
                    patch.object(pub, "guard", return_value=([], {}, self.home / "state", [])), \
                    patch.object(pub, "gate", return_value=([], [])), \
                    self.assertRaisesRegex(OSError, "page unavailable"):
                pub.publish_root("example", False)
            st.read_files.assert_called_once()
            st.put.assert_not_called()


class PageBatches(unittest.TestCase):
    def test_same_descriptions_and_budget_boundaries(self):
        with TemporaryDirectory() as home:
            st = Store(LocalBackend(home + "/bucket"), cache_dir=home + "/cache", name="test")
            st.put([(f"ops/{i}/README.md", body, None)
                    for i, body in enumerate([b"abc", b"d", b"", b"ef\xff", b"g", b"ij"])])
            entries = st.ls("ops/")
            expected = {e["path"].rsplit("/", 1)[0]:
                        dict(pub.describe_page(st.read(e["path"]).decode(errors="replace")), readme=e["path"])
                        for e in entries}
            original = {e["path"]: st.read(e["path"]) for e in entries}
            for budget, batches in [(4, 3), (-1, 1), (10, 1)]:
                with self.subTest(budget=budget), patch.object(st, "read_many", wraps=st.read_many) as read:
                    self.assertEqual(dict(st.read_files(entries, max_bytes=budget)), original)
                    self.assertEqual(read.call_count, batches)
            entries.insert(1, {"path": "ops/ignored"})
            self.assertEqual(pub.page_descriptions(st, entries), expected)
            self.assertEqual(pub.page_descriptions(st, []), {})

    def test_batch_plan_zero_exact_and_oversized(self):
        # Spy on the plan before read_many enforces the per-request limit.
        for limit, sizes, expected in [(0, [0, 1], [["0"], ["1"]]),
                                       (4, [3, 2, 2], [["0"], ["1", "2"]]),
                                       (1, [2], [["0"]])]:
            with self.subTest(limit=limit):
                store = Mock()
                store.read_many.return_value = {}
                entries = [{"path": str(i), "size": n} for i, n in enumerate(sizes)]
                list(Store.read_files(store, entries, max_bytes=limit))
                self.assertEqual([c.args for c in store.read_many.call_args_list],
                                 [(batch, limit) for batch in expected])

    def test_default_budget_splits_batches_and_only_readme_pages_count(self):
        # No max_bytes: page_descriptions must batch under the store's default budget, and a
        # file that only ends in README.md (no slash before it) is not a page.
        store_mod = sys.modules[Store.__module__]
        with TemporaryDirectory() as home:
            st = Store(LocalBackend(home + "/bucket"), cache_dir=home + "/cache", name="test")
            st.put([(f"ops/{i}/README.md", b"abcd", None) for i in range(5)] + [("ops/9/OLDREADME.md", b"zz", None)])
            with patch.object(store_mod, "DEFAULT_BUDGET", 8), \
                    patch.object(st, "read_many", wraps=st.read_many) as read:
                desc = pub.page_descriptions(st, st.ls("ops/"))
            self.assertEqual(sorted(desc), [f"ops/{i}" for i in range(5)])
            self.assertEqual([len(c.args[0]) for c in read.call_args_list], [2, 2, 1])
