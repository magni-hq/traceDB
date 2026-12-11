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
