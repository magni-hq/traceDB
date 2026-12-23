"""ask's claims leg: lever cards and measurements in facts/ answer wording questions that name a model or chip."""
import io
import json
from pathlib import Path

import pytest

pq = pytest.importorskip("pyarrow.parquet")
pa = pytest.importorskip("pyarrow")


def _parquet(rows):
    buf = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows), buf)
    return buf.getvalue()


def _m(**kw):
    row = {"model": "acme/Zeta-9B", "model_family": "zeta", "chip_id": "q900", "n_gpu": 2, "engine": "eng",
           "engine_version": "1.2.0rc1", "precision": "fp8", "levers": ["spec-k3"], "metric": "out_tok_s",
           "metric_raw": None, "value": 100.0, "unit": "tok/s", "delta_pct": None, "src_path": "led/A.jsonl",
           "src_line": 1, "blind": False}
    row.update(kw)
    return row


@pytest.fixture
def store(tmp_path, monkeypatch):
    from tracedb import facts
    from tracedb.store import open_store
    monkeypatch.setattr(facts, "CACHE", tmp_path / "cache")
    monkeypatch.delenv("TRACEDB_ASK_HOST", raising=False)
    monkeypatch.delenv("TRACEDB_ASK_FACTS", raising=False)
    st = open_store(str(tmp_path / "store"))
    levers = [{"id": "zeta-q900-draft-depth", "name": "adaptive draft depth on Zeta-9B q900", "status": "candidate",
               "gain_observed": None, "applies_when": "spec decode", "src_path": "levers/zeta.json"},
              {"id": "other-cache", "name": "prefix cache warmup", "status": "kept", "gain_observed": "+3%",
               "applies_when": None, "src_path": "levers/other.json"}]
    meas = [_m(value=100.0, src_line=1),
            _m(value=100.0, src_line=1),                                         # duplicate row: one claim
            _m(value=140.0, src_line=2, levers=["spec-k2"], delta_pct=40.0),
            _m(value=999.0, src_line=3, blind=True),                             # blind: never shown
            _m(value=None, src_line=4),                                          # no value: never shown
            _m(model="acme/Omega-3B v0.34.0", model_family="omega", chip_id="r50", value=7.0, src_line=5, levers=[])]
    st.put([("facts/levers/part.parquet", _parquet(levers), {}),
            ("facts/measurements/part.parquet", _parquet(meas), {})])
    return st


def _root(st):
    from tracedb import facts
    return Path(facts.sync(st)["root"])


def test_claims_need_an_entity_and_keep_its_rows(store):
    from tracedb import facts
    root = _root(store)
    r = facts.claims(root, "zeta-9b q900 spec-k2 vs spec-k3 measured")
    assert r["required"] == ["zeta-9b", "q900"]
    texts = [x["text"] for x in r["rows"]]
    srcs = [x["src"] for x in r["rows"]]
    assert sorted(srcs) == ["led/A.jsonl:1", "led/A.jsonl:2", "levers/zeta.json"]  # no blind, no None, no Omega
    assert not any("999" in t for t in texts)
    assert any(t.endswith("= 140.0 tok/s (+40.0%)") for t in texts)
    assert facts.claims(root, "how does the prefix cache warmup work") is None     # names no model or chip
    assert facts.claims(root, "zeta v0.34.0")["required"] == ["zeta"]              # versions are not entities
    assert facts.claims(root, "v0.34.0 prefix cache") is None


def test_any_entity_when_no_row_names_all(store):
    from tracedb import facts
    r = facts.claims(_root(store), "omega-3b on q900")
    assert r["required"] == ["omega-3b", "q900"]
    assert {x["src"] for x in r["rows"]} >= {"led/A.jsonl:5", "led/A.jsonl:1"}


def test_rebuilds_when_the_mirror_changes(store):
    from tracedb import facts
    root = _root(store)
    db = facts.claims_db(root)
    import sqlite3
    from contextlib import closing
    with closing(sqlite3.connect(db)) as c:                                                # 2 levers + 3 distinct measurements
        assert c.execute("SELECT count(*) FROM claims").fetchone() == (5,)
    mtime = db.stat().st_mtime_ns
    assert facts.claims_db(root).stat().st_mtime_ns == mtime                     # same mirror: reused
    store.put([("facts/runs/part.parquet", _parquet([{"run": "r1"}]), {})])
    root = _root(store)
    assert facts.claims_db(root).stat().st_mtime_ns == mtime                     # other tables: reused
    store.put([("facts/measurements/part.parquet", _parquet([_m(model="acme/Kappa-1B", model_family="kappa",
                                                                 src_line=9)]), {})])
    root = _root(store)
    assert facts.claims(root, "zeta-9b") is None                                  # old rows are gone
    assert facts.claims(root, "kappa-1b throughput")["rows"][0]["src"] == "led/A.jsonl:9"
    assert not list(root.glob(".claims.*.tmp"))


def test_ask_renders_claims(store, monkeypatch):
    from tracedb import ask
    c = ask.facts_claims(store, "zeta-9b q900 draft depth")
    assert c["rows"][0]["src"] == "levers/zeta.json"
    out = ask.render({"question": "q", "query": "q", "hits": [], "timing": {}, "claims": c})
    assert "## claims (facts/ lever cards, measurements, run summaries naming zeta-9b, q900)" in out
    assert "[lever:candidate] zeta-q900-draft-depth" in out and "(levers/zeta.json)" in out
    monkeypatch.setenv("TRACEDB_ASK_FACTS", "0")
    assert ask.facts_claims(store, "zeta-9b q900") is None


def test_ask_has_claims_even_when_numbers_is_slow(store, monkeypatch):
    import threading
    from tracedb import ask, facts
    facts.claims_db(_root(store))                                                # warm, as the timer does
    monkeypatch.setenv("TRACEDB_ASK_FACTS_TIMEOUT", "1")
    release = threading.Event()
    monkeypatch.setattr(ask, "_load_onto", lambda: None)
    monkeypatch.setattr(ask, "also", lambda question: [])
    monkeypatch.setattr(ask, "_rank", lambda part, *_: ([], part))
    monkeypatch.setattr(ask, "facts_numbers", lambda st, q: release.wait(20) and None)
    try:
        r = ask.ask(store, "zeta-9b q900 draft depth")
    finally:
        release.set()
    assert r["numbers"] == {"error": "timeout"}
    assert r["claims"]["rows"][0]["src"] == "levers/zeta.json"
    assert "## claims" in ask.render(r)


# --- each test below pins one rule a mutant broke: build safety, ranking order, dedupe key, the ask join ---

@pytest.fixture
def mk(tmp_path, monkeypatch):
    """A store with these lever cards and measurement rows, and its synced facts root."""
    from tracedb import facts
    from tracedb.store import open_store
    monkeypatch.setattr(facts, "CACHE", tmp_path / "cache")
    monkeypatch.delenv("TRACEDB_ASK_HOST", raising=False)
    monkeypatch.delenv("TRACEDB_ASK_FACTS", raising=False)
    st = open_store(str(tmp_path / "store2"))

    def make(meas, levers=()):
        items = [("facts/measurements/part.parquet", _parquet(meas), {})]
        if levers:
            items.append(("facts/levers/part.parquet", _parquet(list(levers)), {}))
        st.put(items)
        return st, _root(st)
    return make


def _db_rows(db):
    import sqlite3
    from contextlib import closing
    with closing(sqlite3.connect(db)) as c:
        return c.execute("SELECT v FROM meta WHERE k = 'key'").fetchone()[0], c.execute(
            "SELECT count(*) FROM claims").fetchone()[0], {t for (t,) in c.execute("SELECT term FROM ent")}


def test_a_failed_build_keeps_the_old_db_and_leaves_no_tmp(store, monkeypatch):
    from tracedb import facts
    root = _root(store)
    db = facts.claims_db(root)
    before = _db_rows(db)
    store.put([("facts/measurements/part.parquet", _parquet([_m(model="acme/Kappa-1B", src_line=9)]), {})])
    root = _root(store)

    def broken(root):
        yield "kappa-1b row", "measure", "led/A.jsonl:9", ("acme/Kappa-1B",)
        raise RuntimeError("parquet read failed")
    monkeypatch.setattr(facts, "_claim_rows", broken)
    with pytest.raises(RuntimeError):
        facts.claims_db(root)
    assert _db_rows(db) == before and before[1] == 5                              # old key, old rows
    assert not list(root.glob(".claims.*.tmp"))


def test_only_stale_tmp_builds_are_removed(store):
    import os
    import time
    from tracedb import facts
    root = _root(store)
    fresh, stale = root / ".claims.999.1.tmp", root / ".claims.998.1.tmp"
    fresh.write_bytes(b"x"); stale.write_bytes(b"x")
    os.utime(stale, (time.time() - 700, time.time() - 700))
    assert facts.claims_db(root) is not None
    assert fresh.exists() and not stale.exists()                                  # another build in flight survives


def test_rows_naming_every_entity_come_first(mk):
    from tracedb import facts
    long_both = _m(src_line=1, levers=[f"lever-{i}" for i in range(200)], chip_id="q900")  # bm25 alone ranks it last
    short = [_m(src_line=10 + i, chip_id="r50", levers=[], value=float(i)) for i in range(6)]
    other = [_m(model="acme/Kappa-1B", model_family="kappa", chip_id="q900", src_line=20 + i, levers=[], value=float(i))
             for i in range(30)]                                                  # q900 too common to rank
    _, root = mk([long_both] + short + other)
    r = facts.claims(root, "zeta-9b q900", limit=1)
    assert r["required"] == ["zeta-9b", "q900"]
    assert [x["src"] for x in r["rows"]] == ["led/A.jsonl:1"]


def test_release_candidate_versions_are_not_entities(mk):
    from tracedb import facts
    _, root = mk([_m(model="acme/Zeta-9B v1.4.0rc6")])
    ents = _db_rows(facts.claims_db(root))[2]
    assert "zeta-9b" in ents and "v1.4.0rc6" not in ents and "1.4.0rc6" not in ents
    assert facts.claims(root, "v1.4.0rc6 throughput") is None
    assert facts.claims(root, "1.4.0rc6 throughput") is None


def test_only_true_duplicates_collapse(mk):
    from tracedb import facts
    _, root = mk([_m(value=1.0), _m(value=2.0), _m(value=1.0, src_path="led/B.jsonl"), _m(value=1.0)])
    srcs = sorted((x["src"], x["text"].split("= ")[1]) for x in facts.claims(root, "zeta-9b")["rows"])
    assert srcs == [("led/A.jsonl:1", "1.0 tok/s"), ("led/A.jsonl:1", "2.0 tok/s"), ("led/B.jsonl:1", "1.0 tok/s")]


def test_limit_and_other_words_rank_within_the_entity(mk):
    from tracedb import facts
    rows = [_m(src_line=i, value=float(i), levers=[]) for i in range(12)]
    rows.append(_m(src_line=99, value=5.5, levers=["prefill"]))  # metric words belong to the numbers leg
    _, root = mk(rows)
    r = facts.claims(root, "zeta-9b prefill", limit=8)
    assert len(r["rows"]) == 8
    assert r["rows"][0]["src"] == "led/A.jsonl:99"


def test_vs_and_bare_numbers_do_not_rank(mk):
    from tracedb import facts
    plain = _m(src_line=1, levers=[])
    noisy = _m(src_line=2, levers=[], value=3.0, metric_raw="ttft vs 900 base " + " ".join(f"w{i}" for i in range(20)))
    _, root = mk([plain, noisy, _m(model="acme/Omega-3B", model_family="omega", chip_id="r50", src_line=3, levers=[])])
    want = facts.claims(root, "zeta-9b omega-3b", limit=1)["rows"]
    assert len(want) == 1 and want[0]["src"] != "led/A.jsonl:2"                  # the long row ranks last on entities
    assert facts.claims(root, "Zeta-9B vs Omega-3B 900", limit=1)["rows"] == want
    assert facts.claims(root, "Zeta-9B versus Omega-3B", limit=1)["rows"] == want


def test_ask_waits_for_claims_up_to_the_timeout(store, monkeypatch):
    import threading
    import time
    from tracedb import ask
    rows = {"required": ["zeta-9b"], "match": '"zeta-9b"', "rows": [{"kind": "measure", "text": "t", "src": "s"}]}
    # split_parts runs before search. Release the claims worker at the end
    # of ranking so a slow local ontology cannot consume the test delay.
    waiting = threading.Event()

    def ranked(part, *_):
        waiting.set()
        return [], part

    monkeypatch.setattr(ask, "_load_onto", lambda: None)
    monkeypatch.setattr(ask, "also", lambda question: [])
    monkeypatch.setattr(ask, "_rank", ranked)
    monkeypatch.setattr(ask, "facts_numbers", lambda st, q: None)
    monkeypatch.setattr(ask, "facts_claims", lambda st, q: (waiting.wait(10), time.sleep(0.5), rows)[2])
    monkeypatch.setenv("TRACEDB_ASK_FACTS_TIMEOUT", "3")
    assert ask.ask(store, "zeta-9b q900")["claims"] == rows
    waiting.clear()
    monkeypatch.setenv("TRACEDB_ASK_FACTS_TIMEOUT", "0.1")
    assert "claims" not in ask.ask(store, "zeta-9b q900")


def test_cli_warm_builds_the_claims_db_here(store, tmp_path, monkeypatch, capfd):
    import subprocess
    from tracedb.cli import main
    monkeypatch.setenv("TRACEDB_ASK_HOST", "elsewhere")
    monkeypatch.setattr(subprocess, "call", lambda *a, **k: pytest.fail("--warm must not route to the ask host"))
    assert main(["--store", str(tmp_path / "store"), "facts", "--warm"]) == 0
    out = json.loads(capfd.readouterr().out)
    assert out["claims_db"].endswith(".claims.sqlite") and Path(out["claims_db"]).exists()


def test_a_tmp_removed_by_another_build_after_glob_is_skipped(store, monkeypatch):
    from tracedb import facts
    root = _root(store)
    gone = root / ".claims.997.1.tmp"
    gone.touch()
    stat = Path.stat
    removed = []

    def remove_before_stat(path, *args, **kwargs):
        if path == gone and not removed:
            path.unlink()
            removed.append(path)
        return stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", remove_before_stat)
    assert facts.claims_db(root) is not None
    assert removed == [gone]
    assert facts.claims(root, "zeta-9b q900")["rows"]


def test_a_leftover_tmp_with_our_own_name_is_replaced(store):
    import os
    import sqlite3
    import threading
    from tracedb import facts
    root = _root(store)
    own = root / f".claims.{os.getpid()}.{threading.get_ident()}.tmp"
    c = sqlite3.connect(own); c.execute("CREATE TABLE claims (x)"); c.commit(); c.close()
    assert facts.claims_db(root) is not None        # a fresh leftover with our pid/tid must not disable claims


def test_no_fts5_means_no_claims_db_and_no_tmp(store, monkeypatch):
    import sqlite3
    from tracedb import facts
    root = _root(store)
    real = sqlite3.connect
    class C:
        def __init__(s, *a, **k): s.c = real(*a, **k)
        def execute(s, sql, *a):
            if "fts5" in sql: raise sqlite3.OperationalError("no such module: fts5")
            return s.c.execute(sql, *a)
        def __getattr__(s, n): return getattr(s.c, n)
    monkeypatch.setattr(facts.sqlite3, "connect", C)
    assert facts.claims_db(root) is None
    assert not list(root.glob(".claims.*.tmp"))


@pytest.fixture
def facts_module():
    from tracedb import facts
    return facts


@pytest.fixture
def cli_main():
    from tracedb.cli import main
    return main


def test_cli_warm_exits_2_when_no_db_can_be_built(store, tmp_path, monkeypatch, facts_module, cli_main):
    facts, main = facts_module, cli_main
    monkeypatch.setattr(facts, "claims_db", lambda root: None)
    assert main(["--store", str(tmp_path / "store"), "facts", "--warm"]) == 2


# --- run summaries (facts/run_summaries/runs.parquet): a run's lifecycle seconds answer "how long does X take to boot" ---

def _run(**kw):
    row = {"run": "traces/lab/runs/r1", "model": "acme/Zeta-9B-Instruct-FP8-dyn", "model_key": "zeta-9b-instruct-fp8-dyn",
           "chip": "q900", "n_gpu": 2, "engine": "eng", "engine_version": "1.2.0", "status": "ok",
           "bottleneck": "none_found", "metrics": json.dumps({"log.compile_s": {"unit": "s", "value": 19.0},
                                                              "W1.median_ttft_ms": {"unit": "ms", "value": 50.0}}),
           "headline_metric": "log.gen_throughput_max", "headline_value": 4915.2, "headline_unit": "tok/s"}
    row.update(kw)
    return row


def test_run_summaries_answer_lifecycle_questions(mk):
    from tracedb import facts
    st, root = mk([_m(model="acme/Omega-3B", model_family="omega", chip_id="r50", src_line=1)])
    st.put([("facts/run_summaries/runs.parquet", _parquet([
        _run(),
        _run(run="traces/lab/runs/r2", metrics=json.dumps({"x.boot_s": {"unit": "s", "value": 300.0}}),
             headline_metric=None, headline_value=None, headline_unit=None, bottleneck="boot_fail", status="fail"),
        _run(run="traces/lab/runs/r3", metrics="{}", headline_value=None),        # nothing to claim: no row
        _run(run="traces/lab/runs/r4", metrics="not json", headline_value=1.5)]), {})])
    root = _root(st)
    r = facts.claims(root, "zeta-9b fp8 q900 cold compile seconds")
    assert r["required"] == ["zeta-9b", "q900"]                    # a key stem is an entity; "fp8" ranks via the key parts
    assert [x["src"] for x in r["rows"]][0] == "traces/lab/runs/r1"               # the row naming "compile" ranks first
    assert {x["kind"] for x in r["rows"]} == {"run"}
    assert {x["src"] for x in r["rows"]} == {"traces/lab/runs/r1", "traces/lab/runs/r2", "traces/lab/runs/r4"}
    text = {x["src"]: x["text"] for x in r["rows"]}
    assert text["traces/lab/runs/r1"] == (
        "acme/Zeta-9B-Instruct-FP8-dyn q900 2x eng 1.2.0 status ok bottleneck none_found "
        "log.compile_s (log compile s) = 19.0 s; log.gen_throughput_max = 4915.2 tok/s "
        "| zeta-9b zeta-9b-instruct zeta-9b-instruct-fp8 zeta 9b instruct fp8 dyn")  # ttft is not lifecycle: left out
    assert "x.boot_s (x boot s) = 300.0 s;" in text["traces/lab/runs/r2"] and "bottleneck boot_fail" in text["traces/lab/runs/r2"]
    assert "log.gen_throughput_max = 1.5 tok/s |" in text["traces/lab/runs/r4"]   # bad metrics JSON: headline only
    assert facts.claims(root, "omega-3b r50")["rows"][0]["kind"] == "measure"     # measurements stay in the index


def test_a_new_runs_table_rebuilds_the_index(mk):
    from tracedb import facts
    st, root = mk([_m(src_line=1)])
    db = facts.claims_db(root)
    mtime = db.stat().st_mtime_ns
    st.put([("facts/run_summaries/_manifest.json", b"{}", {})])
    assert facts.claims_db(_root(st)).stat().st_mtime_ns == mtime                # the manifest alone: reused
    st.put([("facts/run_summaries/runs.parquet", _parquet([_run()]), {})])
    assert facts.claims(_root(st), "zeta-9b compile")["rows"][0]["src"] == "traces/lab/runs/r1"


_TAIL = "| zeta-9b zeta-9b-instruct zeta-9b-instruct-fp8 zeta 9b instruct fp8 dyn"
_HEAD = "acme/Zeta-9B-Instruct-FP8-dyn q900 2x eng 1.2.0 status ok bottleneck none_found"


@pytest.mark.parametrize("metrics, head, expected", [
    ({"warmup.median_ttft_ms": {"unit": "ms", "value": 9.0}}, {}, ""),   # lifecycle word only in the key's prefix
    ([1], {}, ""),                                                        # metrics JSON that is not an object
    ({"log.boot_s": 300.0}, {}, ""),                                      # a bare number, not {unit, value}
    ({"log.boot_s": {"unit": "s", "value": "n/a"}}, {}, ""),              # a value that is not a number
    ({"log.load_s": {"unit": "s", "value": 4.0}, "log.boot_s": {"unit": "s", "value": 7.0}}, {},
     f"{_HEAD} log.boot_s (log boot s) = 7.0 s; log.load_s (log load s) = 4.0 s; {_TAIL}"),   # sorted by key
    ({}, {"headline_metric": None, "headline_value": 2.0, "headline_unit": None}, f"{_HEAD} headline = 2.0 {_TAIL}"),
])
def test_run_text_claims_only_numeric_lifecycle_metrics(metrics, head, expected):
    from tracedb import facts
    row = _run(metrics=json.dumps(metrics), headline_value=None)
    row.update(head)
    assert facts._run_text(row) == expected


def test_a_runs_table_without_optional_columns_still_indexes(mk):
    from tracedb import facts
    st, root = mk([_m(model="acme/Omega-3B", model_family="omega", chip_id="r50", src_line=1)])
    row = {k: v for k, v in _run().items() if k not in ("bottleneck", "headline_metric", "headline_value", "headline_unit")}
    st.put([("facts/run_summaries/runs.parquet", _parquet([row]), {})])
    r = facts.claims(_root(st), "zeta-9b q900 compile")
    assert [x["text"] for x in r["rows"]] == [
        f"acme/Zeta-9B-Instruct-FP8-dyn q900 2x eng 1.2.0 status ok log.compile_s (log compile s) = 19.0 s; {_TAIL}"]


def test_stage_claims_live_reads_and_reuse(store, monkeypatch, facts_module):
    facts = facts_module
    root = _root(store)
    old = facts.claims(root, "zeta-9b")
    assert old
    before = _db_rows(root / ".claims.sqlite")
    store.put([("facts/measurements/part.parquet", _parquet([_m(model="Kappa-1B", model_family="kappa")]), {})])
    rows = facts._claim_rows
    calls = []

    def during(stage):
        calls.append(stage)
        assert stage != root
        assert facts.tables(root) == ["levers", "measurements"]
        assert facts.sync(store, wait=False)["skipped"] == "locked"
        assert facts.claims(root, "zeta-9b") == old
        assert (stage / "levers/part.parquet").samefile(root / "levers/part.parquet")
        assert not (stage / "measurements/part.parquet").samefile(root / "measurements/part.parquet")
        yield from rows(stage)

    monkeypatch.setattr(facts, "_claim_rows", during)
    assert facts.sync(store, warm=True)["fetched"] == 1
    assert len(calls) == 1 and not calls[0].exists()
    assert _db_rows(root / ".claims.sqlite") != before
    assert facts.claims(root, "kappa-1b")["rows"]
    assert facts.claims(root, "zeta-9b") is None
    assert facts.sync(store, warm=True)["fetched"] == 0
    assert len(calls) == 1


@pytest.mark.parametrize("stop", [".shas.json", ".claims.sqlite"])
@pytest.mark.parametrize("ordinary_retry", [False, True])
def test_interrupted_sync_warm_retry(store, monkeypatch, facts_module, stop, ordinary_retry):
    facts = facts_module
    root = _root(store)
    db = facts.claims_db(root)
    old = _db_rows(db)
    store.put([("facts/measurements/part.parquet", _parquet([_m(model="Kappa-1B", model_family="kappa")]), {})])
    replace = facts.os.replace

    def interrupt(src, dst):
        if dst == root / stop:
            raise InterruptedError
        replace(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(facts.os, "replace", interrupt)
        with pytest.raises(InterruptedError):
            facts.sync(store, warm=True)
    assert _db_rows(db) == old
    if ordinary_retry:
        assert facts.sync(store)["fetched"] == 0
    assert facts.sync(store, warm=True)["fetched"] == 0
    key, _, terms = _db_rows(db)
    assert key != old[0] and "kappa" in terms
    assert not (root / ".pending").exists()
    inode = db.stat().st_ino
    assert facts.claims_db(root).stat().st_ino == inode


def test_interrupted_sync_unreadable_claims_meta(store, facts_module):
    facts = facts_module
    root = _root(store)
    db = facts.claims_db(root)
    before = _db_rows(db)
    assert facts._claims_current(db, before[0])
    assert not facts._claims_current(db, "old")
    db.write_bytes(b"not a claims database")
    assert facts._claims_current(db, before[0]) is False
    assert facts.sync(store, warm=True)["fetched"] == 0
    assert _db_rows(db) == before


def test_interrupted_sync_staging_scope(store, facts_module):
    facts = facts_module
    root = _root(store)
    part = root / "measurements/part.parquet"
    db = root / ".claims.sqlite"
    part.unlink()
    assert facts.sync(store, warm=True)["fetched"] == 1
    assert not db.exists()
    facts.claims_db(root)
    inode = db.stat().st_ino
    assert facts.sync(store, warm=True)["fetched"] == 0
    assert db.stat().st_ino == inode
    part.unlink()
    assert facts.sync(store)["fetched"] == 1
    assert db.stat().st_ino == inode
    part.unlink()
    assert facts.sync(store, warm=True)["fetched"] == 1
    assert db.stat().st_ino != inode


def test_interrupted_sync_claims_key(facts_module):
    key = facts_module._claims_key
    assert key({"levers/a": "a"}) != key({})
    assert key({"other/b": "b"}) == key({})
    assert key({"measurements/b": "b", "levers/a": "a"}) == key({"levers/a": "a", "measurements/b": "b"})


def test_stage_claims_failure_keeps_prior_mirror(store, monkeypatch, facts_module):
    facts = facts_module
    root = _root(store)
    db = facts.claims_db(root)
    files = [root / ".shas.json", root / "measurements/part.parquet", db]
    before = [p.read_bytes() for p in files]
    store.put([("facts/measurements/part.parquet", _parquet([_m(value=2)]), {})])

    def fail(stage):
        raise RuntimeError("index build failed")

    monkeypatch.setattr(facts, "_claim_rows", fail)
    with pytest.raises(RuntimeError, match="index build failed"):
        facts.sync(store, warm=True)
    assert [p.read_bytes() for p in files] == before
    assert not list(root.glob(".warm-*"))


def test_stage_claims_removal_without_fetch(store, monkeypatch, facts_module):
    facts = facts_module
    root = _root(store)
    assert facts.claims(root, "zeta-9b")
    ls = store.ls
    monkeypatch.setattr(store, "ls", lambda *a, **k: [e for e in ls(*a, **k) if "/measurements/" not in e["path"]])
    monkeypatch.setattr(store, "read_many", lambda *a, **k: pytest.fail("removal needs no fetch"))
    result = facts.sync(store, warm=True)
    assert result["removed"] == 1 and result["fetched"] == 0
    assert not (root / "measurements/part.parquet").exists()
    monkeypatch.setattr(facts, "_claim_rows", lambda *_: pytest.fail("should reuse warmed db"))
    assert facts.claims(root, "zeta-9b") is None


def test_stage_claims_missing_read_or_index_does_not_publish(store, monkeypatch, facts_module):
    facts = facts_module
    root = _root(store)
    db = facts.claims_db(root)
    before = _db_rows(db)
    store.put([("facts/measurements/part.parquet", _parquet([_m(value=2)]), {})])
    with monkeypatch.context() as m:
        m.setattr(store, "read_many", lambda *a, **k: {})
        with pytest.raises(ValueError, match="missing claims input"):
            facts.sync(store, warm=True)
    with monkeypatch.context() as m:
        m.setattr(facts, "claims_db", lambda *_: None)
        with pytest.raises(RuntimeError, match="claims index unavailable"):
            facts.sync(store, warm=True)
    assert _db_rows(facts.claims_db(root)) == before


def test_stage_claims_cli_uses_only_relevant_inputs(store, tmp_path, monkeypatch, facts_module, cli_main):
    facts, main = facts_module, cli_main
    root = _root(store)
    db = facts.claims_db(root)
    cmd = ["--store", str(tmp_path / "store"), "facts", "--warm"]
    calls = []
    orig = facts._stage_claims

    def stage(*args):
        calls.append(args[0])
        return orig(*args)

    monkeypatch.setattr(facts, "_stage_claims", stage)
    store.put([("facts/_manifest.json", b"{}", {})])
    before = db.stat().st_ino
    assert main(cmd) == 0
    assert not calls and db.stat().st_ino == before
    store.put([("facts/measurements/part.parquet", _parquet([_m(value=17)]), {}),
               ("facts/_manifest.json", b'{"version": 2}', {})])
    assert main(cmd) == 0
    assert len(calls) == 1 and not calls[0].exists()
    assert db.stat().st_ino != before
    assert (root / "_manifest.json").read_bytes() == b'{"version": 2}'
    assert _db_rows(db)[1] == 3


def test_stage_claims_publish_lock_and_sorted_state(store, facts_module, monkeypatch):
    import fcntl

    facts = facts_module
    root = _root(store)
    db = facts.claims_db(root)
    store.put([("facts/measurements/part.parquet", _parquet([_m(value=7)]), {})])
    entries = sorted(store.ls("facts/"), key=lambda e: e["path"], reverse=True)
    monkeypatch.setattr(store, "ls", lambda *args, **kwargs: entries)
    replace = facts.os.replace
    seen = []

    def check(src, dst):
        if dst == db:
            with (root / ".claims.lock").open("a") as other, pytest.raises(BlockingIOError):
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for directory in (src.parent, root):
                state = json.loads((directory / ".shas.json").read_text())
                assert list(state) == sorted(state)
            seen.append(dst)
        replace(src, dst)

    monkeypatch.setattr(facts.os, "replace", check)
    facts.sync(store, warm=True)
    assert seen == [db]


def test_stage_claims_initial_and_default_sync(store, facts_module, monkeypatch):
    facts = facts_module
    monkeypatch.setattr(facts, "_stage_claims", lambda *args: pytest.fail("unexpected staging"))
    root = Path(facts.sync(store, warm=True)["root"])
    db = facts.claims_db(root)
    for key, data in [("levers", {"id": "new-card", "name": "new"}),
                      ("measurements", _m(value=21))]:
        old = db.stat().st_ino
        store.put([(f"facts/{key}/part.parquet", _parquet([data]), {})])
        facts.sync(store)
        assert db.stat().st_ino == old
        assert facts.claims_db(root).stat().st_ino != old


def test_stage_claims_nested_parts_and_invalid_path(tmp_path, facts_module, monkeypatch):
    stage = tmp_path / "stage"
    parts = {"measurements/a/b/one.parquet": b"one", "measurements/a/b/two.parquet": b"two"}
    monkeypatch.setattr(facts_module, "claims_db", lambda root: root)
    want = dict.fromkeys(["other.json", *parts], "sha")
    assert facts_module._stage_claims(stage, tmp_path, want, parts) == stage
    assert not (stage / "other.json").exists()
    for path, data in parts.items():
        assert (stage / path).read_bytes() == data
    bad = {"measurements/../bad.parquet": b"bad"}
    with pytest.raises(ValueError, match="invalid claims input"):
        facts_module._stage_claims(stage, tmp_path, {"measurements/../bad.parquet": "sha"}, bad)


def test_warm_catalog_sync_blocks_competing_refresh_but_not_cached_reads(store, facts_module, monkeypatch):
    import argparse
    import importlib
    cli = importlib.import_module(".cli", facts_module.__package__)
    root = Path(facts_module.sync(store)["root"])
    old = facts_module.claims_db(root).stat().st_ino
    store.put([("facts/measurements/part.parquet", _parquet([_m(value=21)]), {})])
    calls = []
    original = store.sync

    def during_sync(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append(facts_module.sync(store, ttl=0, wait=False).get("skipped"))
        assert facts_module.claims_db(root).stat().st_ino == old
        return result

    monkeypatch.setattr(store, "sync", during_sync)
    assert cli._facts(store, argparse.Namespace(warm=True, prefix="facts/")) == 0
    assert calls == ["locked"]
    assert (root / ".claims.sqlite").stat().st_ino != old
    assert facts_module.sync(store, ttl=0, wait=False)["fetched"] == 0


def test_warm_catalog_sync_failure_releases_lock(store, facts_module, monkeypatch):
    import argparse
    import importlib
    cli = importlib.import_module(".cli", facts_module.__package__)
    root = Path(facts_module.sync(store)["root"])
    prior = (root / ".shas.json").stat().st_ino

    def fail(*args, **kwargs):
        raise RuntimeError("catalog unavailable")

    monkeypatch.setattr(store, "sync", fail)
    with pytest.raises(RuntimeError, match="catalog unavailable"):
        cli._facts(store, argparse.Namespace(warm=True, prefix="facts/"))
    with pytest.raises(RuntimeError, match="catalog unavailable"):
        cli._facts(store, argparse.Namespace(warm=False, prefix="facts/", schema=True))
    assert (root / ".shas.json").stat().st_ino == prior
    assert facts_module.sync(store, ttl=0, wait=False)["fetched"] == 0


def test_stage_claims_default_sync_waits_for_publisher(store, facts_module, monkeypatch):
    import fcntl

    modes = []
    original = fcntl.flock

    def record(lock, mode):
        if Path(lock.name).name == ".lock":
            modes.append(mode)
        return original(lock, mode)

    monkeypatch.setattr(fcntl, "flock", record)
    facts_module.sync(store, warm=True)
    facts_module.sync(store, wait=False)
    assert modes == [fcntl.LOCK_EX, fcntl.LOCK_EX | fcntl.LOCK_NB]


def test_stage_claims_large_writes_outside_lock(store, facts_module, monkeypatch):
    import fcntl

    facts = facts_module
    root = _root(store)
    old = facts.claims(root, "zeta-9b")
    assert old
    part = "measurements/part.parquet"
    extra = "prof/session/requests.parquet"
    changes = {part: _parquet([_m(value=42)]), extra: b"large payload"}
    store.put([("facts/" + key, data, {}) for key, data in changes.items()])
    write = Path.write_bytes
    seen = []

    def check(path, data):
        if data in changes.values():
            with (root / ".claims.lock").open("a") as other:
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert facts.claims(root, "zeta-9b") == old
            assert not (root / extra).exists()
            seen.append(data)
        return write(path, data)

    monkeypatch.setattr(Path, "write_bytes", check)
    assert facts.sync(store, warm=True)["fetched"] == 2
    assert sorted(seen) == sorted(changes.values())
    for key, data in changes.items():
        assert (root / key).read_bytes() == data
    assert not list(root.glob(".warm-*"))


def test_stage_claims_unrelated_write_failure(store, facts_module, monkeypatch):
    root = _root(store)
    db = facts_module.claims_db(root)
    before = {p: p.read_bytes() for p in (root / ".shas.json", db, root / "measurements/part.parquet")}
    store.put([("facts/measurements/part.parquet", _parquet([_m(value=42)]), {}),
               ("facts/prof/requests.parquet", b"payload", {})])
    write = Path.write_bytes

    def fail(path, data):
        if data == b"payload":
            raise OSError("out of space")
        return write(path, data)

    monkeypatch.setattr(Path, "write_bytes", fail)
    with pytest.raises(OSError, match="out of space"):
        facts_module.sync(store, warm=True)
    assert all(p.read_bytes() == old for p, old in before.items())
    assert not (root / "prof/requests.parquet").exists()
    assert not list(root.glob(".warm-*"))


def test_stage_claims_reject_absolute_part(tmp_path, facts_module):
    part = str(tmp_path / "unexpected.json")
    with pytest.raises(ValueError, match="invalid claims input"):
        facts_module._stage_claims(tmp_path / "stage", tmp_path, {part: "sha"}, {part: b"{}"})
    assert not Path(part).exists()


@pytest.mark.parametrize("warm", [False, True])
def test_stage_before_pending(store, facts_module, monkeypatch, warm):
    import os

    part = "prof/session/requests.parquet"
    store.put([("facts/" + part, b"old", {})])
    root = _root(store)
    assert facts_module.claims_db(root)
    state = (root / ".shas.json").read_bytes()
    journal = root / ".pending"
    store.put([("facts/" + part, b"new", {})])
    write, replace = Path.write_bytes, os.replace
    events = []

    def check_write(path, data):
        if data == b"new":
            assert not journal.exists()
            assert (root / part).read_bytes() == b"old"
            events.append("write")
            if len(events) == 1:
                raise OSError("staging failed")
        return write(path, data)

    def check_replace(src, dst):
        if dst == root / part:
            assert part in json.loads(journal.read_text())
            events.append("publish")
        return replace(src, dst)

    monkeypatch.setattr(Path, "write_bytes", check_write)
    monkeypatch.setattr(os, "replace", check_replace)
    with pytest.raises(OSError, match="staging failed"):
        facts_module.sync(store, warm=warm)
    assert not journal.exists()
    assert (root / ".shas.json").read_bytes() == state
    assert facts_module.sync(store, warm=warm)["fetched"] == 1
    assert events == ["write", "write", "publish"]
    assert (root / part).read_bytes() == b"new"
    assert not journal.exists()


def test_stage_before_pending_incomplete_read(store, facts_module, monkeypatch):
    root = _root(store)
    state = (root / ".shas.json").read_bytes()
    store.put([("facts/prof/new.parquet", b"new", {})])
    monkeypatch.setattr(store, "read_many", lambda *args, **kwargs: {})
    with pytest.raises(ValueError, match="missing mirror input"):
        facts_module.sync(store)
    assert not (root / ".pending").exists()
    assert (root / ".shas.json").read_bytes() == state


def test_stage_literal_dots_in_filename(store, facts_module, monkeypatch):
    root = _root(store)
    key = "prof/a..b.parquet"
    monkeypatch.setattr(facts_module, "_catalog_files", lambda *_: {key: "sha"})
    monkeypatch.setattr(store, "read_many", lambda *a, **kw: {("facts/" + key, 0, None): b"test"})
    facts_module.sync(store)
    assert (root / key).read_bytes() == b"test"
    assert not (root / ".pending").exists()


@pytest.mark.parametrize("key", [
    "prof/../session/data.parquet", None, "", ".", "./", "prof/..", "prof/./x.parquet",
    "prof//x.parquet", "prof/x.parquet/", "prof/.", "./prof/x.parquet",
])
def test_stage_rejects_invalid_mirror_path(store, facts_module, monkeypatch, tmp_path, key):
    root = _root(store)
    if key is None:
        key = str(tmp_path / "outside.parquet")
    monkeypatch.setattr(facts_module, "_catalog_files", lambda *_: {key: "sha"})
    monkeypatch.setattr(store, "read_many", lambda *a, **kw: {("facts/" + key, 0, None): b"test"})
    with pytest.raises(ValueError, match="invalid mirror input"):
        facts_module.sync(store)
    assert not (root / ".pending").exists()


def test_stage_siblings_reuse_current_index(store, facts_module, monkeypatch):
    root = _root(store)
    assert facts_module.claims_db(root)
    monkeypatch.setattr(facts_module, "_stage_claims", lambda *a: pytest.fail("unexpected rebuild"))
    store.put([("facts/prof/session/" + name, name.encode(), {})
               for name in ("requests.parquet", "kernels.parquet")])
    assert facts_module.sync(store, warm=True)["fetched"] == 2
    for name in ("requests.parquet", "kernels.parquet"):
        assert (root / "prof/session" / name).read_bytes() == name.encode()


def test_stage_refuses_extra_read(store, facts_module, monkeypatch):
    root = _root(store)
    key = "prof/session/data.parquet"
    monkeypatch.setattr(facts_module, "_catalog_files", lambda *_: {key: "sha"})
    monkeypatch.setattr(store, "read_many", lambda *a, **kw: {("facts/" + key, 0, None): b"test",
                                                              ("facts/prof/session/extra.parquet", 0, None): b"x"})
    with pytest.raises(ValueError, match="missing mirror input"):
        facts_module.sync(store)
    assert not (root / ".pending").exists()
    assert not (root / "prof/session/extra.parquet").exists()


@pytest.mark.parametrize("key", ["", ".", "./", "prof/..", "prof/./x", "prof//x", "/prof/x"])
def test_stage_claims_reject_empty_part(tmp_path, facts_module, key):
    stage = tmp_path / "stage"
    with pytest.raises(ValueError, match="invalid claims input"):
        facts_module._stage_claims(stage, tmp_path, {key: "sha"}, {key: b"{}"})
    assert not stage.exists()


def test_warm_literal_dots_in_measurement_name(store, facts_module):
    root = _root(store)
    assert facts_module.claims_db(root)
    key = "measurements/a..b.parquet"
    data = _parquet([_m(model="Kappa-1B", model_family="kappa")])
    store.put([("facts/" + key, data, {})])
    assert facts_module.sync(store, warm=True)["fetched"] == 1
    assert (root / key).read_bytes() == data
    assert facts_module.claims_db(root)


def test_invalid_key_leaves_parent_absent(store, facts_module, monkeypatch, tmp_path):
    root = _root(store)
    parent = tmp_path / "unused"
    key = str(parent / "part.parquet")
    monkeypatch.setattr(facts_module, "_catalog_files", lambda *_: {key: "sha"})
    monkeypatch.setattr(store, "read_many", lambda *a, **kw: {("facts/" + key, 0, None): b"test"})
    with pytest.raises(ValueError, match="invalid mirror input"):
        facts_module.sync(store)
    assert not parent.exists()
    assert not (root / ".pending").exists()


def test_same_count_wrong_name_keeps_snapshot(store, facts_module, monkeypatch):
    root = _root(store)
    state = (root / ".shas.json").read_bytes()
    store.put([("facts/prof/session/expected.parquet", b"new", {})])
    monkeypatch.setattr(store, "read_many", lambda *a, **kw: {
        ("facts/prof/session/other.parquet", 0, None): b"new"})
    with pytest.raises(ValueError, match="missing mirror input"):
        facts_module.sync(store)
    assert (root / ".shas.json").read_bytes() == state
    assert not (root / ".pending").exists()
