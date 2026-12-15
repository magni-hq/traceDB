from test_ask_serve import A


def test_historical_decision_routes_topic_and_keeps_live_queries(monkeypatch):
    from unittest.mock import Mock
    store = Mock()
    store.sync_if_stale.side_effect = OSError()
    for name in ("facts_numbers", "facts_claims", "also", "_load_onto"):
        monkeypatch.setattr(A, name, lambda *args: None)
    monkeypatch.setattr(A, "_rank", lambda part, *args: ([], part))
    fetch = Mock(return_value=({}, "local"))
    monkeypatch.setattr(A, "_live_fetch", fetch)
    live = Mock(return_value={"active": True})
    monkeypatch.setattr(A, "live_summary", live)
    for q in (" What did we decide on status colors? ", "what did you decide about status colors?"):
        result = A.ask(store, q)
        assert result["question"] == q and result["query"] == "status colors?"
        assert "live" not in result
    live.assert_not_called()
    fetch.assert_not_called()
    for q in ("show status", "what did they decide on status colors?", "what did we decide about", "status labels",
              "did we decide on labels", "what we decide about labels", "what did we about labels"):
        result = A.ask(store, q)
        assert result["query"] == q
    assert live.call_count == 3
    q = "show status what did we decide on labels"
    result = A.ask(store, q)
    assert result["query"] == q and result["live"] == {"active": True}
    assert live.call_count == 4
    monkeypatch.setattr(A, "split_parts", lambda q: ["status colors", "current status"])
    result = A.ask(store, "what did we decide on status colors? current status?")
    assert result["query"] == "status colors | current status"
    assert result["live"] == {"active": True}
    assert fetch.call_count == 5
