"""`tracedb facts "<sql>"`: DuckDB over the store's facts/ Parquet tables, cached locally by sha.

Layout read (any producer may write it): <prefix><table>/**/*.parquet, one view per top-level directory, plus an
optional <prefix>_manifest.json (shown by --schema). The cache holds only files whose sha changed since the last call,
so a warm query reads the catalog and no object bytes. Needs the optional `duckdb` package."""
import fcntl
import hashlib
import io
import json
import os
import re
import shutil
import sqlite3
import tempfile
import threading
import time
from contextlib import ExitStack, closing
from pathlib import Path

CACHE = Path(os.environ.get("TRACEDB_FACTS_CACHE", "~/.cache/tracedb/facts")).expanduser()
MAX_BYTES = 4 << 30  # one cold fill of every changed file; facts are tens of MB


def _root(prefix: str) -> Path:
    return CACHE / (re.sub(r"[^A-Za-z0-9_.-]+", "_", prefix.strip("/")) or "_")


def _catalog_files(st, prefix):
    return {e["path"][len(prefix):]: e["sha"] for e in st.ls(prefix, limit=1_000_000)
            if e["path"].endswith((".parquet", ".json"))}


def recent_mirror(st, prefix, root):
    """Called under the mirror lock. Only serve a completed, recent publication
    matching the held catalog. Never refresh a shared mirror from a lagging catalog."""
    from datetime import datetime, timezone
    try:
        state = root / ".shas.json"
        known = json.loads(state.read_bytes())
        raw = (root / "_manifest.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != known["_manifest.json"]:
            return False
        generated = datetime.fromisoformat(json.loads(raw)["generated"].replace("Z", "+00:00"))
        age = (datetime.now(timezone.utc) - generated).total_seconds()
        if not 0 <= age <= 600:
            return False
        if known != _catalog_files(st, prefix):
            return False
        files = {str(p.relative_to(root)) for table in tables(root)
                 for p in (root / table).rglob("*.parquet")}
        expected = {k for k in known if k.endswith(".parquet")}
        if files != expected:
            return False
        # A killed writer can replace a part before committing state. Even a
        # later no-op sync can then stamp the old inventory over mixed data.
        for key in expected:
            digest = hashlib.sha256()
            with (root / key).open("rb") as part:
                while block := part.read(shutil.COPY_BUFSIZE):
                    digest.update(block)
            if digest.hexdigest() != known[key]:
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def _recover_parts(root, have, pending):
    """Only rehash files exposed to interrupted writes, including new parts."""
    for key in pending:
        path = root / key
        if not path.is_file():
            have.pop(key, None)
            continue
        digest = hashlib.sha256()
        with path.open("rb") as part:
            for block in iter(lambda: part.read(io.DEFAULT_BUFFER_SIZE), b""):
                digest.update(block)
        have[key] = digest.hexdigest()


def sync(st, prefix: str = "facts/", ttl: float | None = None, wait: bool = True, *, warm=False) -> dict:
    """Mirror <prefix> Parquet + manifest into the cache: fetch changed shas, drop files the store no longer has.
    ttl: a mirror synced less than ttl seconds ago is read as is (no catalog listing). wait=False: if another process
    holds the lock, read the cache as is instead of queuing behind it (ask uses both options).
    warm: sync the catalog and build changed claims while ask can still read the current mirror."""
    root = _root(prefix)
    root.mkdir(parents=True, exist_ok=True)
    state_p = root / ".shas.json"
    state_tmp = root / ".shas.json.tmp"
    journal = root / ".pending"
    as_is = {"root": str(root), "files": None, "fetched": 0, "removed": 0}
    if ttl is not None and state_p.exists() and time.time() - state_p.stat().st_mtime < ttl and not journal.exists():
        return {**as_is, "skipped": "fresh"}
    with open(root / ".lock", "w") as lk, ExitStack() as stack:
        try:
            fcntl.flock(lk, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError:
            return {**as_is, "skipped": "locked"}
        if warm:
            # Reserve the refresh before catalog I/O. A question arriving as
            # the cache expires can then read the old mirror without rebuilding it.
            st.sync()
        have = json.loads(state_p.read_text()) if state_p.exists() else {}
        pending = set(json.loads(journal.read_text())) if journal.exists() else set()
        _recover_parts(root, have, pending)
        want = _catalog_files(st, prefix)
        need = [k for k, sha in want.items() if have.get(k) != sha or not (root / k).exists()]
        # The mirror stores the complete files. Caching their ranges again can
        # trigger a full eviction walk while the exclusive mirror lock is held.
        got = st.read_many([(prefix + k, 0, None) for k in need],
                           max_bytes=MAX_BYTES, populate=False) if need else {}
        gone = [k for k in have if k not in want]
        staged = None
        # A prior refresh can install every part but stop before the database
        # rename. Even an intervening ordinary sync cannot repair that index.
        db = root / ".claims.sqlite"
        rebuild = warm and db.is_file() and (
            any(k.startswith(CLAIM_INPUTS) for k in need + gone)
            or not _claims_current(db, _claims_key(want)))
        if need or rebuild:
            changes = {p[len(prefix):]: data for (p, _, _), data in got.items()}
            if set(changes) != set(need):
                raise ValueError("missing claims input" if rebuild else "missing mirror input")
            stage = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=root, prefix=".warm-")))
            for key in need:
                if any(part in ("", ".", "..") for part in key.split("/")):
                    raise ValueError("invalid mirror input")
                (root / key).parent.mkdir(parents=True, exist_ok=True)
                if not rebuild:
                    # Keep the committed mirror available during large writes.
                    dest = stage / key
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(changes[key])
        if rebuild:
            staged = _stage_claims(stage, root, want, changes)
            if staged is None:
                raise RuntimeError("claims index unavailable during warm")
            lock = stack.enter_context((root / ".claims.lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX)
        # Leave a marker until the atomic inventory commit, even if killed
        # after the first replacement or deletion. The next catalog may differ.
        pending.update(need, gone)
        if pending:
            state_tmp.write_text(json.dumps(sorted(pending)))
            os.replace(state_tmp, journal)
        for key in need:
            os.replace(stage / key, root / key)
        for k in gone:
            (root / k).unlink(missing_ok=True)
        state_tmp.write_text(json.dumps(want, sort_keys=True))
        os.replace(state_tmp, state_p)
        if staged is not None:
            os.replace(staged, db)
        journal.unlink(missing_ok=True)
    return {"root": str(root), "files": len(want), "fetched": len(need), "removed": len(gone)}


def tables(root: Path) -> list[str]:
    return sorted(d.name for d in root.iterdir() if d.is_dir() and not d.name.startswith(".")
                  and any(d.rglob("*.parquet")))


def _duckdb():
    try:
        import duckdb
        return duckdb
    except ImportError as e:  # optional dependency
        raise RuntimeError("tracedb facts needs duckdb: pip install duckdb") from e


def _duckdb_connect(duckdb, threads: int = 2):
    try:
        return duckdb.connect(config={"threads": threads, "async_threads": threads})
    except duckdb.InvalidInputException:
        return duckdb.connect(config={"threads": threads})


def connect(root: Path, *, measurements_only=False):
    duckdb = _duckdb()
    con = _duckdb_connect(duckdb, threads=2)
    for t in (["measurements"] if measurements_only else tables(root)):
        con.execute(f"CREATE VIEW \"{t}\" AS SELECT * FROM read_parquet('{root / t}/**/*.parquet', "
                    "hive_partitioning=false, union_by_name=true)")
    return con


def _connect_measurements_files(paths: list[str]):
    con = _duckdb_connect(_duckdb(), threads=2)
    flist = ", ".join("'" + p.replace("'", "''") + "'" for p in paths)
    con.execute(f"CREATE VIEW measurements AS SELECT * FROM read_parquet([{flist}], "
                "hive_partitioning=false, union_by_name=true)")
    return con


def schema(root: Path) -> dict:
    con = connect(root)
    out = {"tables": {}}
    for t in tables(root):
        cols = con.execute(f"DESCRIBE \"{t}\"").fetchall()
        n = con.execute(f"SELECT count(*) FROM \"{t}\"").fetchone()[0]
        out["tables"][t] = {"rows": n, "columns": {c[0]: c[1] for c in cols}}
    m = root / "_manifest.json"
    if m.exists():
        doc = json.loads(m.read_text())
        out["manifest"] = {k: doc[k] for k in ("schema", "generated", "built", "rows", "fill_pct", "all_core_pct")
                           if k in doc}
    return out


def query(root: Path, sql: str, limit: int = 1000) -> tuple[list[str], list[tuple]]:
    cur = connect(root).execute(sql)
    cols = [d[0] for d in cur.description or []]
    return cols, cur.fetchmany(limit) if limit > 0 else cur.fetchall()


def render(cols: list[str], rows: list[tuple]) -> str:
    def cell(v):
        return "" if v is None else str(v).replace("\t", " ").replace("\n", " ")
    return "\n".join(["\t".join(cols)] + ["\t".join(cell(v) for v in r) for r in rows])


# `tracedb ask` routing: a question with a number word gets a "numbers" section from facts/measurements. Filters come
# from the data (chip_id / model_family / metric values named in the question), never from a list in this file.
NUM_WORDS = {"ttft", "tpot", "itl", "throughput", "latency", "tok", "toks", "tps", "fast", "faster", "fastest",
             "slow", "slower", "speed", "speedup", "p50", "p90", "p95", "p99", "measured", "benchmark", "numbers",
             "cost", "usd", "how-fast", "perf", "performance"}
METRIC_WORDS = {"ttft": "ttft_ms", "tpot": "tpot_ms", "itl": "tpot_ms", "throughput": "out_tok_s", "tok": "out_tok_s",
                "toks": "out_tok_s", "tps": "out_tok_s", "speed": "out_tok_s", "fast": "out_tok_s",
                "fastest": "out_tok_s", "latency": "ttft_ms", "cost": "usd_per_mtok_out", "usd": "usd_per_mtok_out"}
GROUP = ("metric", "chip_id", "model_family", "engine", "n_gpu", "isl", "osl", "concurrency")
MODEL_KEY = "lower(regexp_replace(model, '^.*/', ''))"  # run_summaries.model_key: lowercase, org dropped


def words(q: str) -> list[str]:
    return re.findall(r"[a-z0-9][a-z0-9._-]*", q.lower())


def numbers(root: Path, question: str, limit: int = 12) -> dict | None:
    """Best-matching measurement groups for a numeric question, or None when the question is not numeric or names
    nothing the facts hold. Returns the SQL so the caller can refine it with `tracedb facts`."""
    root = Path(root)
    w = words(question)
    if not (set(w) & NUM_WORDS) or "measurements" not in tables(root):
        return None
    idx = _numbers_index(root)
    con = None
    try:
        if idx is not None:
            vocab = {c: set(idx[c]) for c in ("chip_id", "model_family", "metric")}
            if idx["has_model"] and any("-" in t for t in w):
                vocab["model_key"] = set(idx["model_key"])
            pick = _pick_filters(w, vocab)
            if pick is None:
                return None
            cand = set(range(len(idx["files"])))
            for c, vals in pick.items():
                if vals:
                    u = set()
                    postings = idx[c]
                    for v in vals:
                        u.update(postings[v])
                    cand &= u
            if not cand:
                return None
            cand_paths = [str(root / idx["files"][i]) for i in sorted(cand)]
            if all("\x00" not in p and os.path.isfile(p) for p in cand_paths):
                duckdb = _duckdb()
                try:
                    con = _connect_measurements_files(cand_paths)
                    need_cols = set(GROUP) | {"value", "ts"} | ({"model"} if pick.get("model_key") else set())
                    if not need_cols.issubset(con.table("measurements").columns):
                        if hasattr(con, "close"):
                            con.close()
                        con = None
                except (OSError, ValueError, duckdb.Error):
                    if con is not None and hasattr(con, "close"):
                        con.close()
                    con = None
            if con is None:
                with _NUMBERS_CACHE_LOCK:
                    _NUMBERS_INDEX_CACHE.pop(str(root.resolve()), None)
                con = connect(root, measurements_only=True)
        else:
            con = connect(root, measurements_only=True)
            # One scan for independent vocabularies. Only hyphenated terms can select a model key.
            fields = [("chip_id", "chip_id"), ("model_family", "model_family"), ("metric", "metric")]
            if any("-" in t for t in w) and "model" in con.table("measurements").columns:
                fields.append(("model_key", MODEL_KEY))
            expr = ", ".join(f"list(DISTINCT {sql_col})" for _, sql_col in fields)
            values = con.execute(f"SELECT {expr} FROM measurements").fetchone()
            vocab = {name: set(items or ()) - {None} for (name, _), items in zip(fields, values)}
            pick = _pick_filters(w, vocab)
            if pick is None:
                return None
        where = " AND ".join(["value IS NOT NULL"] + [
            f"{MODEL_KEY if c == 'model_key' else c} IN ({', '.join(chr(39) + v.replace(chr(39), chr(39) * 2) + chr(39) for v in vals)})"
            for c, vals in pick.items() if vals])
        g = ", ".join(GROUP + ((f"{MODEL_KEY} AS model_key",) if pick.get("model_key") else ()))
        sql = (f"SELECT {g}, count(*) AS n, round(median(value), 2) AS median, round(min(value), 2) AS min, "
               f"round(max(value), 2) AS max, max(ts) AS last FROM measurements WHERE {where} "
               f"GROUP BY ALL ORDER BY n DESC, last DESC LIMIT {int(limit)}")
        cur = con.execute(sql)
        cols = [d[0] for d in cur.description]
        rows = cur.fetchall()
        return {"filters": {c: v for c, v in pick.items() if v}, "sql": sql, "columns": cols, "rows": rows} if rows else None
    finally:
        if con is not None and hasattr(con, "close"):
            con.close()


_NUMBERS_INDEX_CACHE: dict[str, tuple[str, dict]] = {}
_NUMBERS_CACHE_LOCK = threading.Lock()


def _numbers_key(shas: dict) -> tuple[str, list[str]] | None:
    items = sorted((k, v) for k, v in shas.items()
                   if k.startswith("measurements/") and k.endswith(".parquet"))
    if not items:
        return None
    key = "v1:" + hashlib.sha256(json.dumps(items).encode()).hexdigest()
    return key, [k for k, _ in items]


def _read_numbers_index(idx_path: Path, key: str) -> dict | None:
    try:
        doc = json.loads(idx_path.read_text())
    except (OSError, ValueError, RecursionError):
        return None
    return doc if isinstance(doc, dict) and doc.get("key") == key else None


def _build_numbers_index(root: Path, idx_path: Path, key: str, rel_files: list[str]) -> dict | None:
    duckdb = _duckdb()
    try:
        lock_ctx = (root / ".numbers.lock").open("a")
    except (OSError, ValueError):
        return None
    with lock_ctx as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        doc = _read_numbers_index(idx_path, key)
        if doc is not None:
            return doc
        paths = [str(root / k) for k in rel_files]
        for p in paths:
            if "\x00" in p or not os.path.isfile(p):
                return None
        flist = ", ".join("'" + p.replace("'", "''") + "'" for p in paths)
        con = _duckdb_connect(duckdb, threads=2)
        try:
            con.execute(f"CREATE VIEW measurements AS SELECT * FROM read_parquet([{flist}], "
                        "filename=true, hive_partitioning=false, union_by_name=true)")
            has_model = "model" in con.table("measurements").columns
            cols = ["chip_id", "model_family", "metric"] + ([MODEL_KEY] if has_model else [])
            expr = ", ".join(f"list(DISTINCT {c})" for c in cols)
            rows = con.execute(f"SELECT filename, {expr} FROM measurements GROUP BY filename").fetchall()
        except (OSError, ValueError, duckdb.Error):
            return None
        finally:
            if hasattr(con, "close"):
                con.close()
        p2i = {p: i for i, p in enumerate(paths)}
        names = ["chip_id", "model_family", "metric"] + (["model_key"] if has_model else [])
        postings: dict[str, dict[str, list[int]]] = {c: {} for c in names}
        for row in rows:
            fi = p2i[row[0]]
            for name, vals in zip(names, row[1:]):
                bucket = postings[name]
                for v in vals or ():
                    if v is not None:
                        bucket.setdefault(v, []).append(fi)
        doc = {"key": key, "has_model": has_model, "files": rel_files, **postings}
        tmp = root / f".numbers.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            tmp.write_text(json.dumps(doc, separators=(",", ":")))
            os.replace(tmp, idx_path)
        except (OSError, ValueError):
            pass
        finally:
            try:
                tmp.unlink(missing_ok=True)
            except (OSError, ValueError):
                pass
        return doc


def _numbers_index(root: Path) -> dict | None:
    """Per-file vocabulary index for measurements/ keyed by .shas.json; None when unmirrored."""
    state = root / ".shas.json"
    try:
        if not state.is_file():
            return None
        shas = json.loads(state.read_text())
    except (OSError, ValueError, RecursionError):
        return None
    spec = _numbers_key(shas) if isinstance(shas, dict) else None
    if spec is None:
        return None
    key, rel_files = spec
    cache_id = str(root.resolve())
    with _NUMBERS_CACHE_LOCK:
        hit = _NUMBERS_INDEX_CACHE.get(cache_id)
        if hit and hit[0] == key:
            return hit[1]
    idx_path = root / ".numbers.json"
    doc = _read_numbers_index(idx_path, key)
    if doc is None:
        doc = _build_numbers_index(root, idx_path, key, rel_files)
    if doc is not None:
        with _NUMBERS_CACHE_LOCK:
            _NUMBERS_INDEX_CACHE[cache_id] = (key, doc)
    return doc


def _pick_filters(w: list[str], vocab: dict[str, set[str]]) -> dict[str, list[str]] | None:
    pick = {c: sorted({v for v in vocab[c] for t in w if t == v.lower() or v.lower().startswith(t + "-")})
            for c in ("chip_id", "model_family")}  # "a100" names a100-40gb and a100-80gb
    pick["metric"] = sorted(({v for v in vocab["metric"] if v.lower() in w} |  # metrics match exactly
                             {METRIC_WORDS[t] for t in w if t in METRIC_WORDS}) & vocab["metric"])
    if "model_key" in vocab:
        keys = vocab["model_key"]
        fam = {v.lower() for v in pick["model_family"]}  # a family word stays a family filter
        pick["model_key"] = sorted({k for k in keys for t in w if "-" in t and t not in fam
                                    and (t == k or k.startswith((t + "-", t + " ", t + "@")))})
    if not (pick["chip_id"] or pick["model_family"] or pick.get("model_key")):
        return None  # a number word alone ("how fast is the index") is not a facts question
    if not pick["metric"]:
        pick["metric"] = [m for m in ("out_tok_s", "ttft_ms") if m in vocab["metric"]]
    return pick


# `tracedb ask` claims leg: FTS5 over lever cards and measurement rows, for questions worded unlike any page. Built from
# the mirror with pyarrow (optional) into <root>/.claims.sqlite, rebuilt when the mirror's .shas.json changes. Terms that
# name a model / chip / family in the data are required (AND); the other words rank (OR, bm25).
CLAIM_COLS = ("model", "model_family", "chip_id", "n_gpu", "engine", "engine_version", "precision", "levers", "metric",
              "metric_raw", "value", "unit", "delta_pct", "src_path", "src_line", "blind")
_VER = re.compile(r"v?\d+(\.\d+)+[a-z0-9]*")  # "v0.34.0", "1.4.0rc6": versions, not names
_TRAIL = re.compile(r"[._-]+(?=\s|$)")  # "h100." and "x-" index as "h100" and "x", as the question's words do


def _tok(s: str) -> list[str]:
    return [t.strip("._-") for t in re.findall(r"[a-z0-9._-]+", s.lower()) if t.strip("._-")]


def _claim_rows(root: Path):
    import pyarrow.parquet as pq
    for p in sorted((root / "levers").rglob("*.parquet")) if (root / "levers").is_dir() else []:
        for r in pq.read_table(p, partitioning=None).to_pylist():
            text = " ".join(str(r[c]) for c in ("id", "name", "gain_observed", "applies_when") if r.get(c))
            yield text, "lever:" + str(r.get("status") or "?"), str(r.get("src_path") or ""), ()
    seen = set()
    for p in sorted((root / "measurements").rglob("*.parquet")) if (root / "measurements").is_dir() else []:
        have = set(pq.read_schema(p).names)
        for r in pq.read_table(p, columns=[c for c in CLAIM_COLS if c in have], partitioning=None).to_pylist():
            if r.get("blind") or r.get("value") is None:
                continue
            levers = " ".join(r.get("levers") or [])
            key = (r.get("model"), r.get("chip_id"), levers, r.get("metric_raw") or r.get("metric"), r.get("value"),
                   r.get("src_path"))
            if key in seen:
                continue
            seen.add(key)
            head = " ".join(str(r[c]) for c in ("model", "model_family", "chip_id") if r.get(c))
            gpu = f"{r['n_gpu']}x" if r.get("n_gpu") else ""
            run = " ".join(str(r[c]) for c in ("engine", "engine_version", "precision") if r.get(c))
            d = f" ({r['delta_pct']:+.1f}%)" if isinstance(r.get("delta_pct"), (int, float)) else ""
            text = (f"{head} {gpu} {run} {levers} {r.get('metric_raw') or r.get('metric') or ''} = "
                    f"{r['value']} {r.get('unit') or ''}{d}")
            src = f"{r.get('src_path') or ''}:{r['src_line']}" if r.get("src_line") is not None else str(r.get("src_path") or "")
            yield " ".join(text.split()), "measure", src, (r.get("model"), r.get("model_family"), r.get("chip_id"))
    runs = root / "run_summaries" / "runs.parquet"
    if runs.is_file():
        have = set(pq.read_schema(runs).names)
        for r in pq.read_table(runs, columns=[c for c in RUN_COLS if c in have], partitioning=None).to_pylist():
            text = _run_text(r)
            if text:
                yield text, "run", str(r.get("run") or ""), (r.get("model"), r.get("chip"), *_stems(r.get("model_key")))


RUN_COLS = ("run", "model", "model_key", "chip", "n_gpu", "engine", "engine_version", "status", "bottleneck", "metrics",
            "headline_metric", "headline_value", "headline_unit")
RUN_METRIC = re.compile(r"boot|compile|warm|load|start|ready")  # a run's lifecycle seconds; throughput is measurements'


def _stems(model_key) -> list[str]:
    parts = str(model_key or "").lower().split("-")
    return ["-".join(parts[:i]) for i in range(2, len(parts))]


def _run_text(r: dict) -> str:
    """One claim per run summary: model, chip, engine, status, bottleneck, lifecycle seconds and headline. The model key's
    "-" prefixes ("zeta-9b" of "zeta-9b-instruct-fp8") and parts ("fp8") go at the end (ask shows a claim's
    first 300 characters): the index keeps "-" inside tokens, so the question's shorter name matches only these."""
    try:
        m = json.loads(r.get("metrics") or "{}")
    except ValueError:
        m = {}
    life = [(k, v) for k, v in sorted(m.items()) if isinstance(v, dict) and isinstance(v.get("value"), (int, float))
            and RUN_METRIC.search(k.rsplit(".", 1)[-1])] if isinstance(m, dict) else []
    head = r.get("headline_value")
    if not life and head is None:
        return ""
    gpu = f"{r['n_gpu']}x" if r.get("n_gpu") else ""
    text = [str(r.get("model") or ""), str(r.get("chip") or ""), gpu,
            *(str(r[c]) for c in ("engine", "engine_version") if r.get(c)),
            f"status {r['status']}" if r.get("status") else "", f"bottleneck {r['bottleneck']}" if r.get("bottleneck") else ""]
    text += [f"{k} ({' '.join(re.split(r'[._]', k))}) = {v['value']} {v.get('unit') or ''};" for k, v in life]
    if head is not None:
        text.append(f"{r.get('headline_metric') or 'headline'} = {head} {r.get('headline_unit') or ''}")
    text += ["|", *_stems(r.get("model_key")), *str(r.get("model_key") or "").lower().split("-")]
    return " ".join(" ".join(text).split())


CLAIM_INPUTS = ("levers/", "measurements/", "run_summaries/runs.parquet")


def _stage_claims(stage, root, want, changes):
    """Share unchanged claims inputs. Stage all changed files before taking
    the reader lock so even a large unrelated table only needs a rename."""
    for key in want:
        if key not in changes and not key.startswith(CLAIM_INPUTS):
            continue
        if any(part in ("", ".", "..") for part in key.split("/")):
            raise ValueError("invalid claims input")
        dest = stage / key
        dest.parent.mkdir(parents=True, exist_ok=True)
        data = changes.get(key)
        if data is None:
            os.link(root / key, dest)
        else:
            dest.write_bytes(data)
    (stage / ".shas.json").write_text(json.dumps(want, sort_keys=True))
    return claims_db(stage)


def claims_db(root: Path) -> Path | None:
    """<root>/.claims.sqlite for the mirror as it is now (levers, measurements, run summaries); None without pyarrow or
    SQLite FTS5."""
    try:
        import pyarrow.parquet  # noqa: F401  (optional dependency)
    except ImportError:
        return None
    root = Path(root)
    # A timed-out question can leave a builder running. Share its result
    # across threads and processes by checking the current key under lock.
    with (root / ".claims.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _claims_db_locked(root)


def _claims_key(shas):
    inputs = sorted((k, v) for k, v in shas.items() if k.startswith(CLAIM_INPUTS))
    return "v3:" + hashlib.sha256(json.dumps(inputs).encode()).hexdigest()


def _claims_current(db, key):
    try:
        with closing(sqlite3.connect(db.absolute().as_uri() + "?mode=ro", uri=True)) as c:
            return c.execute("SELECT v FROM meta WHERE k = 'key'").fetchone() == (key,)
    except sqlite3.Error:
        return False


def _claims_db_locked(root: Path) -> Path | None:
    state = root / ".shas.json"
    shas = json.loads(state.read_text()) if state.exists() else {}  # only the tables read: the manifest churns
    key = _claims_key(shas)
    db = root / ".claims.sqlite"
    if _claims_current(db, key):
        return db
    for old in root.glob(".claims.*.tmp"):  # a build killed with its process (ask's leg is a daemon thread);
        try:                                  # a younger one is another process's build in flight
            if time.time() - old.stat().st_mtime > 600:
                old.unlink(missing_ok=True)
        except FileNotFoundError:
            pass
    tmp = root / f".claims.{os.getpid()}.{threading.get_ident()}.tmp"
    tmp.unlink(missing_ok=True)
    try:
        with closing(sqlite3.connect(tmp)) as c:
            c.execute("CREATE VIRTUAL TABLE claims USING fts5(text, kind UNINDEXED, src UNINDEXED, "
                      "tokenize=\"unicode61 tokenchars '._-'\")")
            c.execute("CREATE TABLE ent (term TEXT PRIMARY KEY) WITHOUT ROWID")
            c.execute("CREATE TABLE meta (k TEXT PRIMARY KEY, v TEXT)")
            ents = set()
            batch = []
            for text, kind, src, names in _claim_rows(root):
                batch.append((_TRAIL.sub("", text), kind, src))
                for n in names:  # a name's tokens that carry a digit, or a whole one-word name ("h100", "qwen")
                    toks = _tok(str(n or ""))
                    ents.update(t for t in toks if re.search(r"[a-z]", t) and not _VER.fullmatch(t) and (len(toks) == 1 and len(t) >= 3
                                                                       or len(t) >= 4 and re.search(r"\d", t)))
                if len(batch) >= 5000:
                    c.executemany("INSERT INTO claims VALUES (?, ?, ?)", batch); batch = []
            c.executemany("INSERT INTO claims VALUES (?, ?, ?)", batch)
            c.executemany("INSERT INTO ent VALUES (?)", [(t,) for t in ents])
            c.execute("INSERT INTO meta VALUES ('key', ?)", (key,))
            c.commit()
        os.replace(tmp, db)
    except sqlite3.OperationalError:  # this SQLite has no FTS5
        return None
    finally:  # a failed build leaves the old db in place and no tmp behind
        tmp.unlink(missing_ok=True)
    return db


def claims(root: Path, question: str, stop=frozenset(), limit: int = 8) -> dict | None:
    """Lever cards and measurement claims for a question naming a model / chip / family the facts hold; else None."""
    db = claims_db(root)
    if db is None:
        return None
    terms = list(dict.fromkeys(t for t in _tok(question) if t not in stop and t not in NUM_WORDS
                               and t not in ("vs", "versus") and re.search(r"[a-z]", t)))  # "3 vs 2" ranks nothing
    if not terms:
        return None
    with closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as c:
        ents = [t for t in terms if c.execute("SELECT 1 FROM ent WHERE term = ?", (t,)).fetchone()]
        if not ents:
            return None
        q = lambda ts, op: f" {op} ".join('"' + t.replace('"', '""') + '"' for t in ts)
        rest = [t for t in terms if t not in ents]
        both = lambda e, op: q(e, op) if not rest else f"({q(e, op)}) AND ({q(rest, 'OR')})"
        # every entity, then any entity; never a row naming none of them (that is the full-text index's job)
        match = list(dict.fromkeys([both(ents, "AND"), q(ents, "AND"), both(ents, "OR"), q(ents, "OR")]))
        rows, seen = [], set()
        for m in match:
            for text, kind, src in c.execute("SELECT text, kind, src FROM claims WHERE claims MATCH ? "
                                             "ORDER BY bm25(claims) LIMIT ?", (m, limit)):
                if (text, src) not in seen and len(rows) < limit:
                    seen.add((text, src)); rows.append({"kind": kind, "text": text, "src": src})
            if len(rows) >= limit:
                break
    return {"required": ents, "match": match[0], "rows": rows} if rows else None
