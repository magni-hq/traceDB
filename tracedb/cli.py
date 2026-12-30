"""tracedb CLI. Store from --store or $TRACEDB_STORE (dir or s3://bucket/prefix)."""
import argparse, contextlib, json, os, sys, tempfile, time


def __getattr__(name):  # `from tracedb.cli import open_store` (tools/ingest.py in older checkouts) without the eager import
    if name in ("open_store", "BudgetExceeded", "NotFound"):
        from . import store
        return getattr(store, name)
    raise AttributeError(name)


def _get_bytes(st, a):
    if a.head:
        return st.head(a.path, a.head)
    if a.tail:
        return st.tail(a.path, a.tail)
    return st.read(a.path, a.start, a.end, a.max_bytes)


def _bad_name(n: str):
    """why a get-many name cannot be a file under --dest, else None: no absolute path, no '', '.' or '..' segment."""
    if not n or "\0" in n or n.startswith("/"):
        return "not a relative name"
    try:
        n.encode("utf-8")
    except UnicodeEncodeError:  # a lone surrogate: bytes that were not UTF-8 on the way in
        return "not valid UTF-8"
    if any(seg in ("", ".", "..") for seg in n.split("/")):
        return "empty, '.' or '..' segment"
    return None


def _get_many(st, a) -> int:
    """Copy many entries under one --prefix to files under --dest in one process: one catalog sync and one read pool for
    the whole list. A `get` per file paid a process start each (0.4-0.6 s CPU; a 1,700-file mirror spent minutes on
    starts alone). --max-bytes is the per-file budget `get` applies. Prints one JSON line per name, in input order:
    {"name", "bytes"} when written (atomically: temp file + rename), {"name", "error"} when not. rc 0 only when every
    name was written, else 1; a bad block or failed read fails only its own name."""
    from types import SimpleNamespace
    from .store import DEFAULT_BUDGET
    names = list(a.names)
    try:
        if "\0" in a.prefix or "\0" in a.dest:
            raise ValueError("NUL in --prefix or --dest")
        a.prefix.encode("utf-8")
        if a.from_file:
            # bytes, so a line that is not UTF-8 fails only its own name (a lone surrogate, refused by _bad_name)
            src = getattr(sys.stdin, "buffer", sys.stdin) if a.from_file == "-" else open(a.from_file, "rb")
            try:
                names += [(l.decode("utf-8", "surrogateescape") if isinstance(l, bytes) else l).rstrip("\n")
                          for l in src if l.strip()]
            finally:
                if a.from_file != "-":
                    src.close()
        dest = os.path.realpath(a.dest)
        os.makedirs(dest, exist_ok=True)
    except (OSError, ValueError) as ex:  # UnicodeError is a ValueError
        print(f"get-many: {type(ex).__name__}: {ex}", file=sys.stderr)
        return 2
    names = list(dict.fromkeys(names))
    budget = DEFAULT_BUDGET if a.max_bytes is None else a.max_bytes
    sync = st.sync_if_stale()
    status, todo = {}, []
    for n in names:
        why = _bad_name(n)
        try:
            e = None if why else st.locate(a.prefix + n)
        except Exception as ex:
            why = f"{type(ex).__name__}: {ex}"
        if why:
            status[n] = {"name": n, "error": why}
        elif e is None:
            status[n] = {"name": n, "error": "not found"}
        elif budget >= 0 and e["size"] > budget:
            status[n] = {"name": n, "error": f"{e['size']} bytes over budget {budget}"}
        else:
            todo.append((n, e))

    def write(n, data):
        full = os.path.join(dest, n)
        parent = os.path.dirname(full)
        real = os.path.realpath(parent)
        if real != dest and not real.startswith(dest + os.sep):
            raise ValueError("resolves outside --dest")
        os.makedirs(parent, exist_ok=True)
        if os.path.realpath(parent) != real:
            raise ValueError("resolves outside --dest")
        # a short private temp name: a 255-byte basename plus a suffix would pass NAME_MAX
        fd, tmp = tempfile.mkstemp(prefix=".gm-", suffix=".tmp", dir=real)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
            os.replace(tmp, os.path.join(real, os.path.basename(full)))
        except BaseException:
            with contextlib.suppress(OSError):  # a failed cleanup must not hide why the write failed
                os.unlink(tmp)
            raise

    def one(n, e):  # alone: the busy facts marker as `get` reads it, and the retry that isolates a failed batch
        p = a.prefix + n
        if p == "facts/_manifest.json" and sync and sync.get("behind"):
            return _busy_marker(st, SimpleNamespace(path=p, head=None, tail=None, start=0, end=None, max_bytes=-1))
        return st.read(p, max_bytes=-1)

    chunk_cap = max(budget, 64 << 20)
    i = 0
    while i < len(todo):
        j, size = i, 0
        while j < len(todo) and (j == i or (j - i < 256 and size + todo[j][1]["size"] <= chunk_cap)):
            size += todo[j][1]["size"]; j += 1
        chunk, i = todo[i:j], j
        try:
            got = st.read_many([(e["path"], 0, None) for n, e in chunk if a.prefix + n != "facts/_manifest.json"],
                               max_bytes=-1)
            by = {k[0]: v for k, v in got.items()}
        except Exception:
            by = {}
        for n, e in chunk:
            try:
                d = by[e["path"]] if e["path"] in by else one(n, e)
                write(n, d)
                status[n] = {"name": n, "bytes": len(d)}
            except Exception as ex:
                status[n] = {"name": n, "error": f"{type(ex).__name__}: {ex}"}
    for n in names:
        print(json.dumps(status[n]))
    return 0 if all("bytes" in status[n] for n in names) else 1


def _busy_marker(st, a):
    """Use normal extent checks and byte budgets on a private one-row catalog."""
    from contextlib import closing
    from tempfile import TemporaryDirectory
    from .store import Store
    row = st.published_row(a.path)
    with TemporaryDirectory() as tmp, closing(Store(st.b, cache_dir=tmp, workers=2)) as reader:
        reader._apply([row])
        return _get_bytes(reader, a)


def sniff(full: str, meta: dict) -> dict:
    """Cheap, deterministic metadata at ingest: top-level keys of the first json/jsonl record."""
    import json as _j
    try:
        if full.endswith((".jsonl", ".json")) and os.path.getsize(full) < (64 << 20):
            with open(full, "rb") as f:
                line = f.readline(1 << 16) if full.endswith(".jsonl") else f.read(1 << 16)
            o = _j.loads(line)
            if isinstance(o, dict):
                return {**meta, "keys": list(o)[:24]}
    except Exception:
        pass
    return meta


def _ask_remote(host: str, a) -> int:
    """Run `ask` on TRACEDB_ASK_HOST, a box next to the store with the index prefetched. A machine on a slow link
    (a laptop: ~1 MB/s to S3) cannot keep 0.2-1 GB index generations current; there one ask took minutes."""
    import shlex, subprocess
    args = ["ask", *a.text, "--limit", str(a.limit)] + (["--no-page"] if a.no_page else []) + \
        (["--json"] if getattr(a, "json", False) else [])
    cmd = ("set -a; [ -f ~/.config/tracedb/env ] && . ~/.config/tracedb/env; set +a; "
           "T=$(command -v tracedb || echo ~/.local/bin/tracedb); exec \"$T\" " + shlex.join(args))
    return subprocess.call(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", host, cmd])


def _facts_remote(host: str, a) -> int:
    """`tracedb facts` on TRACEDB_ASK_HOST: the box next to the store keeps the Parquet cache warm."""
    import shlex, subprocess
    args = ["facts", *([a.sql] if a.sql else []), "--prefix", a.prefix, "--limit", str(a.limit)] + \
        (["--schema"] if a.schema else []) + (["--json"] if a.json else [])
    cmd = ("set -a; [ -f ~/.config/tracedb/env ] && . ~/.config/tracedb/env; set +a; "
           "T=$(command -v tracedb || echo ~/.local/bin/tracedb); exec \"$T\" " + shlex.join(args))
    return subprocess.call(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", host, cmd])


def _facts(st, a) -> int:
    from . import facts as F
    if a.warm:  # build the claims index ask reads (a timer runs this so ask never pays the cold build)
        t = time.time()
        root = F.Path(F.sync(st, a.prefix, ttl=0, warm=True)["root"])
        db = F.claims_db(root)
        print(json.dumps({"claims_db": str(db) if db else None, "seconds": round(time.time() - t, 2)}))
        return 0 if db else 2
    from .store import read_lock_wait
    if st.sync(lock_wait=read_lock_wait()).get("behind"):
        import fcntl
        root = F._root(a.prefix)
        root.mkdir(parents=True, exist_ok=True)
        with (root / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH)
            if F.recent_mirror(st, a.prefix, root):
                print("facts: catalog busy, using cached publication within 10 minutes", file=sys.stderr)
                return _facts_output(F, root, a)
        st.sync()
    return _facts_output(F, F.Path(F.sync(st, a.prefix)["root"]), a)


def _facts_output(F, root, a):
    if a.schema or not a.sql:
        o = F.schema(root)
        print(json.dumps(o, indent=1, default=str))
        return 0
    try:
        cols, rows = F.query(root, a.sql, a.limit)
    except Exception as e:                                    # duckdb.Error and friends: one line, not a traceback
        msg = str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__
        print(f"facts: {msg} (tables: {', '.join(F.tables(root)) or 'none'}; columns: --schema)", file=sys.stderr)
        return 2
    if a.json:
        print(json.dumps([dict(zip(cols, r)) for r in rows], default=str))
    else:
        print(F.render(cols, rows))
    return 0


def _ctx(a) -> int:
    """`tracedb ctx NAME`: one call for everything about a team/topic. The site supplies the provider (it knows its own
    team files): $TRACEDB_CTX_CMD, else `tracedb-ctx` on PATH, else $TRACEDB_ASK_HOST's `tracedb ctx` over ssh.
    With none of these it answers like `tracedb ask NAME`."""
    import shlex, shutil, subprocess
    args = [*a.name] + (["--json"] if a.json else [])
    if a.mode:
        args.insert(0, a.mode)
    prov = os.environ.get("TRACEDB_CTX_CMD") or shutil.which("tracedb-ctx")
    if prov:
        return subprocess.call([*shlex.split(prov), *args])
    if a.mode:
        # A different host can have different local posts. Search hits cannot attest status.
        print("ctx status requires a local provider", file=sys.stderr)
        return 2
    host = os.environ.get("TRACEDB_ASK_HOST")
    if host:
        cmd = ("set -a; [ -f ~/.config/tracedb/env ] && . ~/.config/tracedb/env; set +a; "
               "T=$(command -v tracedb || echo ~/.local/bin/tracedb); exec \"$T\" ctx " + shlex.join(args))
        rc = subprocess.call(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", host, cmd])
        if rc != 255:
            return rc
    return -1  # no provider: the caller answers as ask


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tracedb")
    ap.add_argument("--store", default=os.environ.get("TRACEDB_STORE"))
    ap.add_argument("--json", action="store_true")
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("put"); p.add_argument("root"); p.add_argument("--prefix", default="")
    p.add_argument("--meta", default="{}")
    p = sp.add_parser("sync")
    p = sp.add_parser("locate"); p.add_argument("path")
    p = sp.add_parser("ls"); p.add_argument("prefix", nargs="?", default=""); p.add_argument("--limit", type=int, default=100)
    p.add_argument("--glob")
    p = sp.add_parser("summary"); p.add_argument("prefix", nargs="?", default=""); p.add_argument("--depth", type=int, default=1)
    p = sp.add_parser("plan"); p.add_argument("paths", nargs="+")
    p = sp.add_parser("get"); p.add_argument("path"); p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int); p.add_argument("--max-bytes", type=int)
    p.add_argument("--head", type=int); p.add_argument("--tail", type=int)
    p = sp.add_parser("get-many", help="copy entries under --prefix to files under --dest in one process; one JSON line per name")
    p.add_argument("names", nargs="*", help="names under --prefix (also --from)"); p.add_argument("--prefix", default="")
    p.add_argument("--dest", required=True); p.add_argument("--max-bytes", type=int, help="per-file budget, as for get")
    p.add_argument("--from", dest="from_file", help="file with one name per line ('-' = stdin)")
    p = sp.add_parser("verify"); p.add_argument("--deep", action="store_true")
    sp.add_parser("compact")
    p = sp.add_parser("rm", help="delete entries (tombstone + compact); dry run unless --apply; prints counts only")
    p.add_argument("paths", nargs="*"); p.add_argument("--from", dest="from_file", help="file with one path per line")
    p.add_argument("--apply", action="store_true")
    p = sp.add_parser("gc"); p.add_argument("--apply", action="store_true"); p.add_argument("--grace", type=float, default=3600)
    p = sp.add_parser("export-catalog"); p.add_argument("--out", default="-")
    p = sp.add_parser("blob-put", help="upload a large local file as a content-addressed blob + pointer entry")
    p.add_argument("path"); p.add_argument("file"); p.add_argument("--meta", default="{}")
    p = sp.add_parser("blob-get", help="ranged, budgeted read of a blob (default stdout)")
    p.add_argument("path"); p.add_argument("--start", type=int, default=0); p.add_argument("--end", type=int)
    p.add_argument("--max-bytes", type=int); p.add_argument("--out")
    p = sp.add_parser("blob-info"); p.add_argument("path")
    p = sp.add_parser("search", help="full-text search over the store's FTS index (index/fts.sqlite)")
    p.add_argument("text", nargs="+"); p.add_argument("--prefix", default=""); p.add_argument("--limit", type=int, default=50, help="max hits (0 = 1000, the ceiling; above it stderr says capped)")
    p.add_argument("--per-file", type=int, default=3, help="max hits per file")
    p.add_argument("--paths", action="store_true", help="search file paths only")
    p.add_argument("--index", default="index/fts.sqlite", help="legacy single-file index key (used only if no v3 index exists)")
    p.add_argument("--index-store", help="store holding the v3 index (default: the data store)")
    p.add_argument("--no-snippets", action="store_true", help="skip re-reading hit bytes for snippets")
    p.add_argument("--cold", action="store_true", default=None,
                   help="also search the index's cold prefixes (archives; default off, or env TRACEDB_SEARCH_COLD=1)")
    p = sp.add_parser("ask-serve", help="keep a warm process answering `tracedb ask` over a unix socket")
    p.add_argument("--sock", help="socket path (default $TRACEDB_ASK_SOCK or ~/.cache/tracedb/ask.sock)")
    p.add_argument("--workers", type=int, default=None,
                   help="concurrent ask store slots (default 4)")
    p = sp.add_parser("ask", help="answer a question in one call: ontology + full text in parallel, best page inline")
    p.add_argument("text", nargs="+"); p.add_argument("--limit", type=int, default=8)
    p.add_argument("--no-page", action="store_true", help="do not print the best page inline")
    p.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    p.add_argument("--index-store", help="store holding the v3 index (default: the data store)")
    p = sp.add_parser("facts", help="SQL (DuckDB) over the store's facts/ Parquet tables; --schema lists tables + columns")
    p.add_argument("sql", nargs="?"); p.add_argument("--schema", action="store_true")
    p.add_argument("--prefix", default="facts/"); p.add_argument("--limit", type=int, default=1000)
    p.add_argument("--local", action="store_true", help="never route to $TRACEDB_ASK_HOST")
    p.add_argument("--warm", action="store_true", help="sync facts/ now and build the claims index `ask` reads; exit 2 "
                   "if it cannot be built (no pyarrow / FTS5)")
    p = sp.add_parser("ctx", help="everything about one team or topic in one call (site provider: $TRACEDB_CTX_CMD / tracedb-ctx)")
    p.add_argument("name", nargs="+"); p.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    modes = p.add_mutually_exclusive_group()
    for flag, label in (("--status", "lane"), ("--seat-status", "seat")):
        modes.add_argument(flag, dest="mode", action="store_const", const=flag,
                           help=f"exact {label} status from the local site provider")
    p = sp.add_parser("health", help="sync box heartbeat age (s3://<bucket>/health/heartbeat.json); exit 2 if stale")
    p.add_argument("--max-age-h", type=float, default=3.0)
    p = sp.add_parser("index", help="build/update the v3 sharded search index (reads text from the store, writes index/v3/*)")
    p.add_argument("action", choices=["build", "update", "merge", "prefetch", "stats"])
    p.add_argument("--prefix", action="append", default=None, help="limit coverage (repeatable); default whole store")
    p.add_argument("--dest-store", help="write the index here instead of into the data store")
    p.add_argument("--jobs", type=int, default=4); p.add_argument("--work")
    p.add_argument("--min-deltas", type=int, default=2, help="merge: do nothing below this many delta generations")
    p.add_argument("--small", type=int, default=0,
                   help="update: replace the tail in one publish. merge: while the deltas after the first hold <= this many files, fold only those (tiered)")
    p.add_argument("--cold", action="append", default=None,
                   help="build: path prefix to keep out of default search (repeatable; default: the current manifest's)")
    p.add_argument("--hot-gens", type=int, default=0, help="build: generations for the non-cold files (default --jobs)")
    a = ap.parse_args(argv)
    if a.cmd == "ask" and os.environ.get("TRACEDB_ASK_HOST") and not a.index_store:
        # before open_store: the local catalog's write lock (held while a slow-link sync runs) must not delay a remote ask
        rc = _ask_remote(os.environ["TRACEDB_ASK_HOST"], a)
        if rc != 255:  # 255 = ssh itself failed: answer locally instead
            return rc
    if a.cmd == "facts" and os.environ.get("TRACEDB_ASK_HOST") and not (a.local or a.warm):  # --warm warms this box
        rc = _facts_remote(os.environ["TRACEDB_ASK_HOST"], a)
        if rc != 255:
            return rc
    if a.cmd == "ctx":
        rc = _ctx(a)
        if rc >= 0:
            return rc
        a.cmd, a.text, a.limit, a.no_page, a.index_store = "ask", a.name, 8, False, None
    if not a.store:
        print("set --store or TRACEDB_STORE", file=sys.stderr); return 1
    if a.cmd == "ask" and not a.index_store:  # a warm `tracedb ask-serve` answers in a fraction of a cold start
        from .serve import ask_via_server
        txt = ask_via_server(a.store, " ".join(a.text), a.limit, not a.no_page, bool(a.json))
        if txt is not None:
            print(txt, flush=True)
            return 0
    if a.cmd == "ask-serve":
        from .serve import serve
        return serve(a.store, a.sock, workers=a.workers)
    from .store import open_store, BudgetExceeded, NotFound  # after the fast paths: boto3 + the store cost ~0.5 s
    if a.cmd == "health":
        from .health import check
        rc, o = check(a.store, a.max_age_h); print(json.dumps(o, indent=1)); return rc
    st = open_store(a.store)
    os.environ.setdefault("TRACEDB_SYNC_TTL", "0")
    out = lambda o: print(json.dumps(o) if a.json or not isinstance(o, str) else o)
    try:
        if a.cmd == "sync":
            out(st.sync(count=True))  # the only caller that shows entries
        elif a.cmd == "put":
            from . import ingest_lock as IL
            try:
                lk = IL.acquire()          # TRACEDB_INGEST_LOCK (unset: no lock); skipped when an ancestor holds it
            except IL.LockTimeout as e:
                out({"error": "ingest lock timeout", "detail": str(e), "rc": IL.RC_LOCK_TIMEOUT}); return IL.RC_LOCK_TIMEOUT
            try:
                st.sync()
                root = os.path.abspath(a.root)
                meta = json.loads(a.meta)
                def gen():
                    if os.path.isfile(root):
                        yield (a.prefix + os.path.basename(root), root, sniff(root, meta)); return
                    for dp, _, fs in os.walk(root):
                        for f in fs:
                            full = os.path.join(dp, f)
                            yield (a.prefix + os.path.relpath(full, root), full, sniff(full, meta))
                t = time.time(); r = st.put(gen()); r["secs"] = round(time.time() - t, 2); out(r)
            finally:
                if lk is not None:
                    os.close(lk)
        elif a.cmd == "locate":
            st.sync_if_stale(); out(st.locate(a.path) or {"error": "not found"})
        elif a.cmd == "ls":
            st.sync_if_stale(); out(st.ls(a.prefix, a.limit, a.glob))
        elif a.cmd == "summary":
            st.sync(); out(st.summary(a.prefix, a.depth))
        elif a.cmd == "plan":
            st.sync_if_stale(); out(st.plan(a.paths).as_dict())
        elif a.cmd == "get":
            sync = st.sync_if_stale()
            if a.path == "facts/_manifest.json" and sync and sync.get("behind"):
                d = _busy_marker(st, a)
            else:
                d = _get_bytes(st, a)
            sys.stdout.buffer.write(d)
        elif a.cmd == "get-many":
            return _get_many(st, a)
        elif a.cmd == "verify":
            r = st.verify(a.deep); out(r); return 0 if r["ok"] else 2
        elif a.cmd == "gc":
            out(st.gc(a.grace, dry_run=not a.apply))
        elif a.cmd == "compact":
            out(st.compact())
        elif a.cmd == "rm":
            paths = list(a.paths)
            if a.from_file:
                with open(a.from_file) as f:
                    paths += [l.rstrip("\n") for l in f if l.strip()]
            if a.apply:
                out(st.delete(paths))
            else:
                st.sync()
                n = sum(st.locate(p) is not None for p in set(paths))
                out({"dry_run": True, "would_delete": n, "missing": len(set(paths)) - n})
        elif a.cmd == "blob-put":
            from .blob import put_blob
            st.sync(); out(put_blob(st, a.path, a.file, json.loads(a.meta)))
        elif a.cmd in ("blob-get", "blob-info"):
            from .blob import get_blob, blob_info
            st.sync_if_stale()
            if a.cmd == "blob-info":
                out(blob_info(st, a.path) or {"error": "not a blob"})
            else:
                d = get_blob(st, a.path, a.start, a.end, a.max_bytes)
                (open(a.out, "wb") if a.out else sys.stdout.buffer).write(d)
        elif a.cmd == "facts":
            try:
                return _facts(st, a)
            except RuntimeError as e:  # duckdb missing
                print(e, file=sys.stderr); return 2
        elif a.cmd == "ask":
            from .ask import ask, render
            r = ask(st, " ".join(a.text), a.limit, not a.no_page, open_store(a.index_store) if a.index_store else None)
            try:
                print(json.dumps(r) if a.json else render(r), flush=True)
            except BrokenPipeError:  # `tracedb ask ... | head`
                os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
            return 0
        elif a.cmd == "search":
            from .search import SearchIndex
            from .index import IndexSet
            # search can be minutes stale (ontology-sync refreshes the catalog every 5 min): never pay a compaction here
            st.sync_if_stale(float(os.environ.get("TRACEDB_SEARCH_SYNC_TTL", 600)))
            ist = open_store(a.index_store) if a.index_store else st
            if ist is not st:
                ist.sync_if_stale()
            ix = IndexSet.open(ist, st)
            if ix is not None:
                from .ask import plain_query
                from .index import MAX_LIMIT
                hits = ix.search(plain_query(" ".join(a.text)), a.prefix, a.limit, a.paths, snippets=not a.no_snippets,
                                 per_file=a.per_file, cold=a.cold)
                skipped = ix.cold_skipped(a.prefix, a.cold if a.cold is not None else os.environ.get("TRACEDB_SEARCH_COLD") == "1")
                if skipped and len(hits) < (a.limit if a.limit > 0 else 1):
                    print(f"tracedb search: cold prefixes not searched: {' '.join(skipped)} (add --cold)", file=sys.stderr)
                if ix.skipped:  # [] must not read as "nothing matches" when the index is not downloaded
                    print(f"search: partial, {len(ix.skipped)} index generation(s) not downloaded here "
                          "(run `index prefetch`, or use `ask`)", file=sys.stderr)
                eff = MAX_LIMIT if a.limit <= 0 else min(a.limit, MAX_LIMIT)
                if eff == MAX_LIMIT and len(hits) >= MAX_LIMIT:  # never a silent cut: say the list may be partial
                    print(f"tracedb search: capped at {MAX_LIMIT} hits (asked {a.limit}); more may exist, "
                          "narrow with --prefix", file=sys.stderr)
                out(hits); return 0
            e = st.locate(a.index)
            if not e:
                print(f"no index at {a.index}; build with build_index.py", file=sys.stderr); return 4
            local = os.path.join(st.dir, f"fts-{e['sha'][:16]}.sqlite")
            if not os.path.exists(local):  # one-time download of the (single-file) index, cached by content hash
                st.read_to_file(a.index, local + ".tmp")  # bounded memory (read() of 4 GB held ~3 copies in RAM)
                os.replace(local + ".tmp", local)
            out(SearchIndex.open(local).search(" ".join(a.text), a.prefix, a.limit, a.paths))
        elif a.cmd == "index":
            from .index import build_index, update_index, merge_deltas, prefetch, IndexSet
            dest = open_store(a.dest_store) if a.dest_store else st
            pf = tuple(a.prefix or [""])
            if a.action == "build":
                out(build_index(st, dest, pf, a.jobs, a.work, a.cold, a.hot_gens))
            elif a.action == "update":
                out(update_index(st, dest, pf, a.jobs, a.work, small=a.small))
            elif a.action == "prefetch":
                out(prefetch(st, dest))
            elif a.action == "merge":
                out(merge_deltas(st, dest, min(a.jobs, 2), a.work, a.min_deltas, a.small))
            else:
                dest.sync(); ix = IndexSet.open(dest, st); out(ix.describe() if ix else {"error": "no v3 index"})
        elif a.cmd == "export-catalog":
            st.sync()
            f = sys.stdout if a.out == "-" else open(a.out, "w")
            for r in st.export_catalog():
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
    except BudgetExceeded as e:
        print(f"BUDGET: {e}", file=sys.stderr); print(json.dumps(e.plan.as_dict()), file=sys.stderr); return 3
    except NotFound as e:
        print(f"not found: {e}", file=sys.stderr); return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
