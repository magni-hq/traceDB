"""`tracedb facts`: SQL over a store's facts/ Parquet, cached by sha, changes picked up, deletions dropped."""
import io
import json

import pytest

from tracedb.cli import main

pq = pytest.importorskip("pyarrow.parquet")
pa = pytest.importorskip("pyarrow")
pytest.importorskip("duckdb")


def _parquet(rows):
    buf = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows), buf)
    return buf.getvalue()


@pytest.fixture
def store(tmp_path, monkeypatch):
    from tracedb import facts
    from tracedb.store import open_store
    monkeypatch.setattr(facts, "CACHE", tmp_path / "cache")
    monkeypatch.delenv("TRACEDB_ASK_HOST", raising=False)
    root = str(tmp_path / "store")
    st = open_store(root)
    st.put([("facts/m/p=a/part.parquet", _parquet([{"k": "a", "v": 1.0}]), {}),
            ("facts/m/p=b/part.parquet", _parquet([{"k": "b", "v": 2.0}]), {}),
            ("facts/_manifest.json", json.dumps({"schema": "x/v1", "generated": "2026-01-01T00:00:00Z"}).encode(), {}),
            ("other/x.parquet", _parquet([{"z": 1}]), {})])
    return root, st


def test_query_schema_and_refresh(store, capfd):
    root, st = store
    assert main(["--store", root, "facts", "SELECT k, v FROM m ORDER BY k"]) == 0
    assert capfd.readouterr().out == "k\tv\na\t1.0\nb\t2.0\n"
    assert main(["--store", root, "facts", "--schema"]) == 0
    sch = json.loads(capfd.readouterr().out)
    assert list(sch["tables"]) == ["m"]                                # other/ is outside the prefix
    assert sch["tables"]["m"] == {"rows": 2, "columns": {"k": "VARCHAR", "v": "DOUBLE"}}
    assert sch["manifest"]["generated"] == "2026-01-01T00:00:00Z"
    st.put([("facts/m/p=a/part.parquet", _parquet([{"k": "a", "v": 9.0}]), {})])
    st.delete(["facts/m/p=b/part.parquet"])
    assert main(["--store", root, "--json", "facts", "SELECT k, v FROM m ORDER BY k"]) == 0
    assert json.loads(capfd.readouterr().out) == [{"k": "a", "v": 9.0}]


def test_sync_fetches_only_changed(store):
    from tracedb import facts
    _, st = store
    assert facts.sync(st)["fetched"] == 3
    assert facts.sync(st) | {"root": None} == {"root": None, "files": 3, "fetched": 0, "removed": 0}


def _measurements(store):
    root, st = store
    rows = [{"metric": "ttft_ms", "chip_id": "h100", "model_family": "qwen", "engine": "e", "n_gpu": 1, "isl": 1024,
             "osl": 128, "concurrency": 1, "value": v, "ts": "2026-01-01"} for v in (10.0, 20.0, 30.0)]
    rows += [{"metric": "out_tok_s", "chip_id": "a100-40gb", "model_family": "llama", "engine": "e", "n_gpu": 1,
              "isl": 1024, "osl": 128, "concurrency": 64, "value": 900.0, "ts": "2026-01-02"}]
    st.put([("facts/measurements/part.parquet", _parquet(rows), {})])
    return st


def test_ask_numbers_filters_from_the_data(store):
    from tracedb import ask
    st = _measurements(store)
    n = ask.facts_numbers(st, "what is the ttft of qwen on h100")
    assert n["filters"] == {"chip_id": ["h100"], "model_family": ["qwen"], "metric": ["ttft_ms"]}
    row = dict(zip(n["columns"], n["rows"][0]))
    assert (row["n"], row["median"], row["min"], row["max"]) == (3, 20.0, 10.0, 30.0)
    assert ask.facts_numbers(st, "throughput of a100")["filters"] == {"chip_id": ["a100-40gb"], "metric": ["out_tok_s"]}
    assert ask.facts_numbers(st, "how fast is the search index") is None     # names no chip or family
    assert ask.facts_numbers(st, "where is the qwen page") is None           # no number word
    assert "## numbers" in ask.render({"question": "q", "query": "q", "hits": [], "timing": {},
                                       "numbers": ask.facts_numbers(st, "qwen ttft")})
