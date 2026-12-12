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
    assert "## claims" in out and "[lever:candidate] zeta-q900-draft-depth" in out and "(levers/zeta.json)" in out
    monkeypatch.setenv("TRACEDB_ASK_FACTS", "0")
    assert ask.facts_claims(store, "zeta-9b q900") is None


def test_ask_has_claims_even_when_numbers_is_slow(store, monkeypatch):
    import time
    from tracedb import ask, facts
    facts.claims_db(_root(store))                                                # warm, as the timer does
    monkeypatch.setenv("TRACEDB_ASK_FACTS_TIMEOUT", "1")
    monkeypatch.setattr(ask, "facts_numbers", lambda st, q: time.sleep(20) or None)
    r = ask.ask(store, "zeta-9b q900 draft depth")
    assert r["numbers"] == {"error": "timeout"}
    assert r["claims"]["rows"][0]["src"] == "levers/zeta.json"
    assert "## claims" in ask.render(r)
