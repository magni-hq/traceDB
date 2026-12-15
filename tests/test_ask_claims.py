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


@pytest.fixture
def ask_modules():
    from tracedb import ask, facts
    return ask, facts


def test_ask_has_claims_even_when_numbers_is_slow(store, monkeypatch, ask_modules):
    import time
    ask, facts = ask_modules
    facts.claims_db(_root(store))                                                # warm, as the timer does
    monkeypatch.setenv("TRACEDB_ASK_FACTS_TIMEOUT", "1")
    monkeypatch.setattr(ask, "facts_numbers", lambda st, q: time.sleep(20) or None)
    r = ask.ask(store, "zeta-9b q900 draft depth")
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
    monkeypatch.setattr(ask, "also", lambda q: None)  # an external command can outlast the simulated claims delay
    waiting = threading.Event()  # set when ask reaches its facts wait, so the leg's 0.5 s counts from there
    split = ask.split_parts  # runs on ask's own thread right before the wait
    monkeypatch.setattr(ask, "split_parts", lambda q: (split(q), waiting.set())[0])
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
    real = facts.Path.glob
    monkeypatch.setattr(facts.Path, "glob", lambda self, pat: iter([gone]) if pat == ".claims.*.tmp" else real(self, pat))
    assert facts.claims_db(root) is not None        # another process removed it after glob: build still runs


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


def test_cli_warm_exits_2_when_no_db_can_be_built(store, tmp_path, monkeypatch):
    from tracedb import facts
    from tracedb.cli import main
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


def test_measured_comparison(store, ask_modules):
    ask, facts = ask_modules
    import sqlite3
    from contextlib import closing
    store.put([("facts/measurements/direct.parquet", _parquet([
        _m(engine="quick", levers=["vs Slow"], src_line=11, value=91.0),
        _m(engine="quick", levers=["versus slow"], src_line=12, value=92.0),
        _m(engine="quick", levers=["vs third", "slow"], src_line=14, value=94.0),
        _m(engine="quick", levers=["slow"], src_line=13, value=93.0)]), {})])
    root = _root(store)
    query = "Quick vs Slow measured on the same hardware"
    r = facts.claims(root, query, limit=1)
    assert r["required"] == ["quick", "slow"]
    assert r["match"] == '"quick" AND "slow" AND ("vs" OR "versus")'
    assert r["rows"] == [r["comparison"]]
    first = r["comparison"]
    assert first["kind"] == "measure"
    assert first["src"] in {"led/A.jsonl:11", "led/A.jsonl:12"}
    assert "quick" in first["text"]
    rendered = ask.render(dict(question=query, query=query, claims=r, timing={}, hits=[]))
    assert "\n\n## Reported comparison\n" + first["text"] + "  (" + first["src"] + ")" in rendered
    with closing(sqlite3.connect(facts.claims_db(root))) as db:
        direct = facts.measured_comparison
        db.execute("INSERT INTO claims VALUES ('quick vs slow', 'lever', 'fake')")
        third = direct(db, "measured quick vs third.", 5)
        assert third == direct(db, "measured quick vs third", 5)
        assert [x["src"] for x in third["rows"]] == ["led/A.jsonl:14"]
        both = direct(db, "slow versus quick measured", 5)
        assert {x["src"] for x in both["rows"]} == {"led/A.jsonl:11", "led/A.jsonl:12"}
        assert both["comparison"] == both["rows"][0]
        assert direct(db, query, 0) is None
        assert direct(db, query, -1) is None
        for other in ["quick vs slow", "quick slow measured", "quick vs quick measured slow", "quick vs hardware measured slow", query + " other"]:
            assert direct(db, other, 5) is None
        assert direct(db, "measured quick  slow", 5) is None
        assert direct(db, "hardware vs slow measured quick", 5) is None
        db.execute("INSERT INTO claims VALUES ('9quick vs slow quick', 'measure', 'numeric')")
        assert direct(db, "9quick vs slow measured quick", 5) is None
    # Disabled searches must skip the database entirely.
    assert direct(db, query, 0) is None
    assert "Reported comparison" not in ask.render(dict(question=query, query=query, timing={}, hits=[]))


def test_measured_comparison_order_and_extra_terms(ask_modules):
    import sqlite3
    from contextlib import closing

    _, facts = ask_modules
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE VIRTUAL TABLE claims USING fts5(text, kind UNINDEXED, src UNINDEXED)")
        db.executemany("INSERT INTO claims VALUES (?, 'measure', ?)", [
            ("fast vs steady latency " + "detail " * 40, "z"),
            ("fast vs steady latency", "a"),
            ("fast vs steady", "b"),
            ("fast vs 9steady", "c"),
        ])
        direct = facts.measured_comparison
        result = direct(db, "Steady vs. Fast measured on the same model latency", 3)
        assert result["required"] == ["steady", "fast", "latency"]
        assert [row["src"] for row in result["rows"]] == ["a", "z"]
        assert result["comparison"]["src"] == "a"
        assert direct(db, "fast vs 9steady measured", 3) is None


def test_measured_comparison_binds_both_sides_before_limiting(ask_modules):
    import sqlite3
    from contextlib import closing
    _, facts = ask_modules
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE VIRTUAL TABLE claims USING fts5(text, kind UNINDEXED, src UNINDEXED)")
        db.executemany("INSERT INTO claims VALUES (?, 'measure', ?)", [
            ("rim vs other core", "wrong-right"),
            ("rim other vs core", "wrong-left"),
            ("rim vs core-v2 core", "suffix"),
            ("rim pre-rim vs core", "prefix"),
            ("chip core v2.1 bf16 vs. rim metric = 100", "reverse"),
            ("chip rim fp16 versus core metric = 100", "forward"),
        ])
        for q in ("measured rim vs. core.", "measured core versus rim?"):
            result = facts.measured_comparison(db, q, 2)
            assert {r["src"] for r in result["rows"]} == {"reverse", "forward"}
            assert facts.measured_comparison(db, q, 1)["rows"] == result["rows"][:1]


def test_comparison_excludes_self_pairs_and_numeric_prefixes_even_with_matching_rows(ask_modules):
    import sqlite3
    from contextlib import closing
    _, facts = ask_modules
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE VIRTUAL TABLE claims USING fts5(text, kind UNINDEXED, src UNINDEXED)")
        db.executemany("INSERT INTO claims VALUES (?, 'measure', 'sample')",
                       [("quick vs quick",), ("quick vs slow 9quick",), ("hardware vs slow",), ("quick vs hardware",)])
        for query in ("quick vs quick measured", "9quick vs slow measured quick", "hardware vs slow measured", "quick vs hardware measured"):
            assert facts.measured_comparison(db, query, 1) is None
