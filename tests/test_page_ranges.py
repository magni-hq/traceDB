from test_ask_serve import A
from test_index import mk


def test_short_pages_match_after_range_clipping(tmp_path):
    store, _ = mk(tmp_path)
    paths = ["ops/brief", "memory/long", "ops/guide"]
    hits = [dict(id=p, readme=p + "/README.md") for p in paths]
    contents = [b"partial", b" " * 6000 + b"exact answer", b"exact answer"]
    store.put([(h["readme"], data, {}) for h, data in zip(hits, contents)])
    store.sync()
    result = A.prefer_complete_page(store, hits, "exact answer")
    assert result == {"id": paths[2], "path": paths[2] + "/README.md", "text": "exact answer"}
    assert [h["id"] for h in hits] == [paths[2], paths[0], paths[1]]
