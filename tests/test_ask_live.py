from tracedb import ask


def _units():
    return {"at": "", "seats": [], "units": [
        {"unit": "a.service", "result": "success"},
        {"unit": "b.service", "result": "failed"},
        {"output": "org-sync status", "action": "alert", "result": "already-sent"}]}


def test_stallwatch_rows_without_unit(monkeypatch):
    monkeypatch.setattr(ask, "_live_fetch", lambda: ({"stallwatch": _units()}, "local"))
    out = ask.live_summary(None)
    assert out["stallwatch"]["failed_units"] == ["b.service: failed", "org-sync status: already-sent"]


def test_broken_live_state_keeps_the_answer(monkeypatch):
    monkeypatch.setattr(ask, "_live_fetch", lambda: ({"stallwatch": {"units": "not-a-list-of-dicts"}}, "local"))
    r = {"question": "q", "query": "q", "timing": {"total": 0}, "hits": [],
         "live": {"error": "AttributeError: boom"}}
    assert "live state unavailable: AttributeError: boom" in ask.render(r)
