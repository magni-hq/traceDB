"""Observe caller waits separately from overlapping background work."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from test_ask_serve import A


@pytest.mark.parametrize("index_failure", [False, True])
def test_elapsed_phases_and_page_fallback(monkeypatch, index_failure):
    ticks = [17.0]

    def work(cost, value):
        def run(*args, **kwargs):
            ticks[0] += cost
            if isinstance(value, Exception):
                raise value
            return value
        return run

    # Futures model the residual wait when the caller reaches result().
    class Pool:
        def __init__(self, workers):
            self.pending = iter((work(.2512, OSError("index") if index_failure else None),
                                 work(.5012, {"text": "extra"})))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, *args):
            return SimpleNamespace(result=next(self.pending))

    monkeypatch.setattr(A, "ThreadPoolExecutor", Pool)
    monkeypatch.setattr(A, "time", SimpleNamespace(time=lambda: ticks[0]))
    monkeypatch.setattr(A, "monotonic", lambda: ticks[0])
    for name in ("facts_numbers", "facts_claims"):
        monkeypatch.setattr(A, name, lambda *args: None)
    monkeypatch.setattr(A, "_load_onto", work(.1252, None))
    hit = {"id": "a", "readme": "a/README.md"}
    monkeypatch.setattr(A, "_rank", work(.3752, ([hit], "topic")))
    monkeypatch.setattr(A, "prefer_complete_page", work(.125, OSError("first read")))
    store = Mock()
    store.read.side_effect = work(.6262, b"answer")
    answer = A.ask(store, "topic")
    t = answer["timing"]
    assert ("search_error" in t) == index_failure
    assert answer["page"]["text"] == "answer" and answer["also"]["text"] == "extra"
    assert (t["ontology"], t["index_wait"], t["rank"], t["also_wait"], t["page"]) == (
        .125, .251, .375, .501, .751)
    assert t["total"] == 2
