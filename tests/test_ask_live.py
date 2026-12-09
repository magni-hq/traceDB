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


def test_registry_replaces_the_manifest_list(monkeypatch):
    reg = {"meta": {"snapshot": ""}, "rows": [
        {"lane": "b", "priority": 1, "status": "active", "rsi": "x", "max_seats": 2, "live": ["b"], "status_age_h": 0.5,
         "status_head": "b: shipped   the thing"},
        {"lane": "a", "priority": 0, "status": "active", "rsi": "y", "max_seats": 3, "live": [], "status_age_h": 5.0, "stale": True},
        {"lane": "c", "priority": 0, "status": "done"}]}
    lanes = {"generated": "", "lanes": [{"lane": "old-manifest", "state": "idle"}]}
    monkeypatch.setattr(ask, "_live_fetch", lambda: ({"registry": reg, "lanes": lanes}, "local"))
    out = ask.live_summary(None)
    assert "lanes" not in out
    assert out["registry"]["lanes"] == ["a: P0 rsi=y 0/3 seats live, status 5.0 h old STALE",
                                        "b: P1 rsi=x 1/2 seats live, status 0.5 h old: b: shipped the thing"]
    r = {"question": "q", "query": "q", "timing": {"total": 0}, "hits": [], "live": out}
    assert "active lanes by priority (2 of 3 governed; live via local, age unknown):" in ask.render(r)
