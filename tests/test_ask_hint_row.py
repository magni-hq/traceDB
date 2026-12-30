import os
import stat
from tracedb import ask


class HintOnlyOnto:
    """ontolagni's answer when nothing matches: one advice row whose id is None."""
    nodes: dict = {}

    def find(self, q, limit=10):
        return [{"id": None, "kind": "hint", "note": "find matches node ids only", "next": {"search": "tracedb search"}}]

    def where(self, path):
        return []

    def df(self, word):
        return 0


def test_no_match_hint_row_is_not_a_candidate():
    ranked, _ = ask._rank("pelican turmeric senate", HintOnlyOnto(), None, 8, {})
    assert ranked == []


def test_dated_copies_of_one_plan_take_one_slot_the_newest():
    ranked = [{"id": "rsi/inbox/20261130-fill-plan-2026-11-30", "score": 0.9},
              {"id": "ops/block-page", "score": 0.8},
              {"id": "rsi/inbox/20261203-fill-plan-2026-12-03", "score": 0.7},
              {"id": "rsi/inbox/20261201-fill-plan-2026-12-01", "score": 0.6}]
    out = ask.collapse_series(ranked)
    assert [(c["id"], c["score"], c.get("older")) for c in out] == [
        ("rsi/inbox/20261203-fill-plan-2026-12-03", 0.9, 2), ("ops/block-page", 0.8, None)]


# ASK_ALSO_CMD


def _exe(tmp_path, body):
    p = tmp_path / "also.sh"
    p.write_text("#!/bin/sh\n" + body + "\n")
    p.chmod(p.stat().st_mode | stat.S_IXUSR)
    return str(p)


def test_also_gets_the_question_and_its_output_is_rendered(tmp_path, monkeypatch):
    monkeypatch.setenv("ASK_ALSO_CMD", _exe(tmp_path, 'echo "seen: $1"'))
    a = ask.also("blue kettle")
    assert a == {"cmd": "also.sh", "text": "seen: blue kettle"}
    out = ask.render({"question": "q", "query": "q", "hits": [], "timing": {"total": 0.1}, "also": a})
    assert "## also (also.sh)\nseen: blue kettle" in out


def test_unset_runs_nothing(monkeypatch, tmp_path):
    monkeypatch.setenv("ASK_ALSO_CMD", "")
    assert ask.also("x") is None


def test_a_failing_or_slow_command_is_reported_not_raised(tmp_path, monkeypatch):
    monkeypatch.setenv("ASK_ALSO_CMD", _exe(tmp_path, "echo partial; exit 3"))
    assert ask.also("x") == {"cmd": "also.sh", "error": "exit 3"}
    monkeypatch.setenv("ASK_ALSO_CMD", str(tmp_path / "missing"))
    assert ask.also("x")["error"] == "FileNotFoundError"
    monkeypatch.setattr(ask, "ALSO_TIMEOUT", 0.3)
    monkeypatch.setenv("ASK_ALSO_CMD", _exe(tmp_path, "sleep 5"))
    assert ask.also("x") == {"cmd": "also.sh", "error": "TimeoutExpired"}
    out = ask.render({"question": "q", "query": "q", "hits": [], "timing": {"total": 0.1}, "also": ask.also("x")})
    assert "## also (also.sh)\nunavailable: TimeoutExpired" in out


def test_output_is_capped(tmp_path, monkeypatch):
    monkeypatch.setenv("ASK_ALSO_CMD", _exe(tmp_path, "head -c 9000 /dev/zero | tr '\\\\0' x"))
    assert len(ask.also("x")["text"]) == ask.ALSO_BYTES


def test_the_command_never_reads_the_callers_stdin(tmp_path, monkeypatch):
    r, w = os.pipe()  # an open pipe nobody writes to: a command that read our stdin would block until the timeout
    monkeypatch.setattr(ask, "ALSO_TIMEOUT", 2.0)
    monkeypatch.setenv("ASK_ALSO_CMD", _exe(tmp_path, 'cat; echo "eof: $1"'))
    saved = os.dup(0)
    os.dup2(r, 0)
    try:
        assert ask.also("q") == {"cmd": "also.sh", "text": "eof: q"}
    finally:
        os.dup2(saved, 0)
        os.close(saved)
        os.close(r)
        os.close(w)


def test_rank_overlap_preserves_scores_and_timings(monkeypatch):
    from types import SimpleNamespace
    from threading import get_ident
    owner = get_ident()

    class Onto(HintOnlyOnto):
        def find(self, q, limit):
            assert (q, limit) == ("pelican", 10)
            return [{"id": "forest"}, {"id": None, "kind": "hint"}]

    class Index:
        def search(self, text, **options):
            assert text == "pelican"
            assert options == dict(limit=15, per_file=1, snippets=True, or_min=5)
            return [dict(path="forest/page", cmd="read", snippet="bird")]

    expected = ask._rank("pelican", Onto(), Index(), 5, {})
    assert expected[0][0]["via"] == ["ontology", "text"]
    assert len(expected[0]) == 1
    main = iter([7, 11, 10, 11.234])
    worker = iter([22, 25, 34, 36.3456])
    def clock():
        return next(main if get_ident() == owner else worker)
    timing = {}
    monkeypatch.setattr(ask, "time", SimpleNamespace(time=clock))
    with ask.ThreadPoolExecutor(1) as pool:
        assert ask._rank("pelican", Onto(), Index(), 5, timing, pool) == expected
        assert timing == {"find": 3.0, "search": 4.0}
        assert ask._rank("pelican", Onto(), Index(), 5, timing, pool) == expected
    assert timing == {"find": 5.35, "search": 5.23}


def test_rank_overlap_in_ask(monkeypatch):
    import importlib
    import threading
    from types import SimpleNamespace
    index = importlib.import_module(ask.__package__ + ".index")
    started, release = threading.Event(), threading.Event()
    class Onto(HintOnlyOnto):
        def find(self, q, limit):
            started.set()
            assert release.wait(5)
            return [{"id": "forest"}]

    class Index:
        skipped = set()
        def search(self, *args, **kwargs):
            assert started.wait(5)
            release.set()
            raise ValueError("unavailable")

    monkeypatch.setattr(index.IndexSet, "open", lambda *args: Index())
    monkeypatch.setattr(ask, "_load_onto", Onto)
    monkeypatch.setattr(ask, "also", lambda q: None)
    monkeypatch.setattr(ask, "facts_numbers", lambda *args: None)
    monkeypatch.setattr(ask, "facts_claims", lambda *args, **kwargs: None)
    result = ask.ask(SimpleNamespace(sync_if_stale=lambda ttl: None), "pelican", page=False, limit=5)
    assert result["query"] == "pelican"
    assert [hit["id"] for hit in result["hits"]] == ["forest"]
    assert result["timing"]["search_error"] == "ValueError('unavailable')"


def test_rank_overlap_missing_sources():
    class NoSubmit:
        def submit(self, fn):
            raise AssertionError("a lone lookup needs no extra worker")
    class Index:
        def search(self, *args, **kwargs):
            return [dict(path="forest/page", cmd="read", snippet="bird")]
    assert ask._rank("pelican", HintOnlyOnto(), None, 5, {}, NoSubmit()) == ([], "pelican")
    ranked, _ = ask._rank("pelican", None, Index(), 5, {}, NoSubmit())
    assert ranked[0]["via"] == ["text"]


def test_claims_single_builder(tmp_path, monkeypatch):
    import fcntl
    import importlib
    import sys
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from types import ModuleType
    import pytest

    facts = importlib.import_module(ask.__package__ + ".facts")
    # Use synthetic claim rows so this test also runs without Parquet support.
    arrow = ModuleType("pyarrow")
    arrow.parquet = ModuleType("pyarrow.parquet")
    monkeypatch.setitem(sys.modules, "pyarrow", arrow)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", arrow.parquet)
    started, release = Event(), Event()
    builds = []

    def rows(root):
        builds.append(root)
        started.set()
        assert release.wait(5)
        yield "example", "kind", "source", ["name"]

    monkeypatch.setattr(facts, "_claim_rows", rows)
    db = tmp_path / ".claims.sqlite"
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(facts.claims_db, str(tmp_path))
        try:
            assert started.wait(5)
            with (tmp_path / ".claims.lock").open() as lock, pytest.raises(BlockingIOError):
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            second = pool.submit(facts.claims_db, tmp_path)
        finally:
            release.set()
        assert first.result() == second.result() == db
    assert builds == [tmp_path]
    with (tmp_path / ".claims.lock").open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (tmp_path / ".shas.json").write_text('{"levers/test": "changed"}')
    assert facts.claims_db(tmp_path) == db
    assert builds == [tmp_path, tmp_path]


def test_named_topic_vote():
    class Pages(HintOnlyOnto):
        def find(self, q, limit=10):
            return [{"id": name} for name in ("ops/guide", "ops/Blue-Finch", "ops/blue",
                                               "other/blue-finch", "ops/blue-finch/notes")]

    def scores(query):
        hits, _ = ask._rank(query, Pages(), None, 5, {})
        return {h["id"]: h["score"] for h in hits}

    base = {"ops/guide": 0.13, "ops/Blue-Finch": 0.1182, "ops/blue": 0.1083,
            "other/blue-finch": 0.0769, "ops/blue-finch/notes": 0.0714}
    named = dict(base, **{"ops/Blue-Finch": 0.2482})
    for query in ("BLUE finch habitat", "blue finch"):
        actual = scores(query)
        assert actual == named
        assert next(iter(actual)) == "ops/Blue-Finch"
    for query in ("blue finches", "blue", "habitat blue finch", "finch blue", "guide"):
        assert scores(query) == base


def test_named_topic_full_title_and_anchor(monkeypatch):
    class Pages(HintOnlyOnto):
        def find(self, q, limit=10):
            return [{"id": "ops/guide"}, {"id": "ops/blue-finch-habitat"}, {"id": "ops/birds-of-prey"}]

    def score(query, name="ops/blue-finch-habitat"):
        hits, _ = ask._rank(query, Pages(), None, 5, {})
        return next(h["score"] for h in hits if h["id"] == name)

    assert score("blue finch nest") == 0.1182
    assert score("blue finch habitat") == 0.2482
    assert score("Blue-Finch-Habitat map") == 0.2482
    assert score("where is blue finch habitat") == 0.2482
    assert score("where is Blue Finch habitat") == 0.2482
    assert score("where is Blue Finch nest") == 0.1182
    assert score("birds of prey map", "ops/birds-of-prey") == 0.2383
    assert score("birds and prey", "ops/birds-of-prey") == 0.1083
    monkeypatch.setattr(ask, "anchor_terms", lambda *args: {"island"})
    assert score("blue finch habitat island") == 0.1844
