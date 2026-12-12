"""`tracedb facts "<sql>"`: DuckDB over the store's facts/ Parquet tables, cached locally by sha.

Layout read (any producer may write it): <prefix><table>/**/*.parquet, one view per top-level directory, plus an
optional <prefix>_manifest.json (shown by --schema). The cache holds only files whose sha changed since the last call,
so a warm query reads the catalog and no object bytes. Needs the optional `duckdb` package."""
import fcntl
import json
import os
import re
import time
from pathlib import Path

CACHE = Path(os.environ.get("TRACEDB_FACTS_CACHE", "~/.cache/tracedb/facts")).expanduser()
MAX_BYTES = 4 << 30  # one cold fill of every changed file; facts are tens of MB


def _root(prefix: str) -> Path:
    return CACHE / (re.sub(r"[^A-Za-z0-9_.-]+", "_", prefix.strip("/")) or "_")


def sync(st, prefix: str = "facts/", ttl: float | None = None, wait: bool = True) -> dict:
    """Mirror <prefix> Parquet + manifest into the cache: fetch changed shas, drop files the store no longer has.
    ttl: a mirror synced less than ttl seconds ago is read as is (no catalog listing). wait=False: if another process
    holds the lock, read the cache as is instead of queuing behind it (ask uses both; `tracedb facts` uses neither)."""
    root = _root(prefix)
    root.mkdir(parents=True, exist_ok=True)
    state_p = root / ".shas.json"
    as_is = {"root": str(root), "files": None, "fetched": 0, "removed": 0}
    if ttl is not None and state_p.exists() and time.time() - state_p.stat().st_mtime < ttl:
        return {**as_is, "skipped": "fresh"}
    with open(root / ".lock", "w") as lk:
        try:
            fcntl.flock(lk, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError:
            return {**as_is, "skipped": "locked"}
        have = json.loads(state_p.read_text()) if state_p.exists() else {}
        want = {e["path"][len(prefix):]: e["sha"] for e in st.ls(prefix, limit=1_000_000)
                if e["path"].endswith((".parquet", ".json"))}
        need = [k for k, sha in want.items() if have.get(k) != sha or not (root / k).exists()]
        got = st.read_many([(prefix + k, 0, None) for k in need], max_bytes=MAX_BYTES) if need else {}
        for (path, _, _), data in got.items():
            dst = root / path[len(prefix):]
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + ".tmp")
            tmp.write_bytes(data)
            os.replace(tmp, dst)
        gone = [k for k in have if k not in want]
        for k in gone:
            (root / k).unlink(missing_ok=True)
        state_p.write_text(json.dumps(want, sort_keys=True))
    return {"root": str(root), "files": len(want), "fetched": len(need), "removed": len(gone)}


def tables(root: Path) -> list[str]:
    return sorted(d.name for d in root.iterdir() if d.is_dir() and not d.name.startswith(".")
                  and any(d.rglob("*.parquet")))


def connect(root: Path):
    try:
        import duckdb
    except ImportError as e:  # optional dependency
        raise RuntimeError("tracedb facts needs duckdb: pip install duckdb") from e
    con = duckdb.connect()
    for t in tables(root):
        con.execute(f"CREATE VIEW \"{t}\" AS SELECT * FROM read_parquet('{root / t}/**/*.parquet', "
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
    w = words(question)
    if not (set(w) & NUM_WORDS) or "measurements" not in tables(root):
        return None
    con = connect(root)
    vocab = {c: {r[0] for r in con.execute(f"SELECT DISTINCT {c} FROM measurements WHERE {c} IS NOT NULL").fetchall()}
             for c in ("chip_id", "model_family", "metric")}
    pick = {c: sorted({v for v in vocab[c] for t in w if t == v.lower() or v.lower().startswith(t + "-")})
            for c in ("chip_id", "model_family")}  # "a100" names a100-40gb and a100-80gb
    pick["metric"] = sorted(({v for v in vocab["metric"] if v.lower() in w} |  # metrics match exactly
                             {METRIC_WORDS[t] for t in w if t in METRIC_WORDS}) & vocab["metric"])
    cols = {r[0] for r in con.execute("DESCRIBE measurements").fetchall()}
    if "model" in cols:  # a named model ("qwen3-8b") narrows past its family; same key as facts/run_summaries
        keys = {r[0] for r in con.execute(f"SELECT DISTINCT {MODEL_KEY} FROM measurements WHERE model IS NOT NULL").fetchall()}
        fam = {v.lower() for v in pick["model_family"]}  # a family word stays a family filter
        pick["model_key"] = sorted({k for k in keys for t in w if "-" in t and t not in fam
                                    and (t == k or k.startswith((t + "-", t + " ", t + "@")))})
    if not (pick["chip_id"] or pick["model_family"] or pick.get("model_key")):
        return None  # a number word alone ("how fast is the index") is not a facts question
    if not pick["metric"]:
        pick["metric"] = [m for m in ("out_tok_s", "ttft_ms") if m in vocab["metric"]]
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
