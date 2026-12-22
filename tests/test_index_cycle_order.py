import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "tools" / "index_cycle.sh"
TEXT = SCRIPT.read_text()
WORK_VAR = re.search(r"\$\{(\w+_WORK):-", TEXT).group(1)
STORE_VAR = re.search(r"\$\{(\w+_STORE)%", TEXT).group(1)
CLI = re.search(r"T=\$TW/venv/bin/(\w+)", TEXT).group(1)
SMALL_VAR = "MERGE_SMALL"  # the documented knob; a rename in the script must fail this test


def _stub(path: Path, body: str) -> None:
    path.write_text("#!/usr/bin/env bash\n" + body + "\n")
    path.chmod(0o755)


def _run(tmp_path: Path, *, onto_due: bool, merge_rc: int = 0, build_rc: int = 0, update_rc: int = 0, small: str | None = None):
    tools, work, home = tmp_path / "tools", tmp_path / "work", tmp_path / "home"
    (work / "venv" / "bin").mkdir(parents=True)
    tools.mkdir()
    home.mkdir()
    shutil.copy(SCRIPT, tools / "index_cycle.sh")
    calls = tmp_path / "calls"
    log = f'echo "$*" >> "{calls}"'
    _stub(work / "venv" / "bin" / CLI,
          '[ "$INDEX_CYCLE_CACHE" = 1 ] || exit 8\n' + log + f'\n[ "$1 $2" = "index merge" ] && exit {merge_rc}\n[ "$1 $2" = "index update" ] && exit {update_rc}\nexit 0')
    _stub(work / "venv" / "bin" / "python", "exit 0")
    _stub(tools / "rebuild_ontology.sh", f'echo ontology >> "{calls}"; exit {build_rc}')
    cyc = work / "index-cycle"
    cyc.mkdir()
    if not onto_due:
        (cyc / "last-ontology").write_text(str(int(time.time())))
    env = {"PATH": os.environ["PATH"], "HOME": str(home), WORK_VAR: str(work), STORE_VAR: "s3://example/store",
           "ONTOLOGY_EVERY_S": "3600"}
    _stub(tools / "nice", '[ "$1 $2" = "-n 10" ] || exit 9\nshift 2\nexec "$@"')
    env["PATH"] = str(tools) + ":" + env["PATH"]
    if small is not None:
        env["INDEX_JOBS"] = "5"
        env[SMALL_VAR] = small
    r = subprocess.run(["bash", str(tools / "index_cycle.sh")], env=env,
                       capture_output=True, text=True, timeout=60)
    lines = calls.read_text().splitlines()
    assert f"index update --small {small or 20000} --jobs {5 if small else 8}" in lines
    merges = [l for l in lines if l.startswith("index merge")]
    assert merges == [f"index merge --min-deltas 2 --small {small or 20000}"]
    steps = [" ".join(l.split()[:2]) for l in lines]
    return r.returncode, steps, cyc


@pytest.mark.parametrize("onto_due, expected", [
    (True, ["sync", "index update", "ontology", "index merge"]),
    (False, ["sync", "index update", "index merge"]),
])
def test_the_merge_runs_last_whether_or_not_the_ontology_is_due(tmp_path, onto_due, expected):
    rc, steps, cyc = _run(tmp_path, onto_due=onto_due)
    assert (rc, steps) == (0, expected)
    assert (cyc / "last-ok").exists() and not (cyc / "last-fail").exists()


@pytest.mark.parametrize("published, stamped", [(True, True), (False, False)])
def test_a_failed_store_copy_waits_for_the_next_due_time_only_when_published(tmp_path, published, stamped):
    pub = tmp_path / "work" / "onto-build" / "pub" / "meta.json"
    pub.parent.mkdir(parents=True)
    pub.write_text("{}")
    os.utime(pub, (time.time() - 60 if not published else time.time() + 60,) * 2)  # refilled during the build, or left from before
    rc, steps, cyc = _run(tmp_path, onto_due=True, build_rc=3)
    assert (rc, steps) == (1, ["sync", "index update", "ontology", "index merge"])
    assert (cyc / "last-fail").exists() and (cyc / "last-ontology").exists() is stamped


def test_a_failed_merge_marks_the_cycle_failed(tmp_path):
    rc, steps, cyc = _run(tmp_path, onto_due=False, merge_rc=3)
    assert (rc, steps) == (1, ["sync", "index update", "index merge"])
    assert (cyc / "last-fail").exists() and not (cyc / "last-ok").exists()


def test_the_small_tail_size_comes_from_the_env_when_set(tmp_path):
    rc, steps, _ = _run(tmp_path, onto_due=False, small="500")
    assert (rc, steps) == (0, ["sync", "index update", "index merge"])


def test_update_failure_still_merges(tmp_path):
    rc, steps, cyc = _run(tmp_path, onto_due=False, update_rc=7)
    assert (rc, steps) == (1, ["sync", "index update", "index merge"])
    assert (cyc / "last-fail").exists()


def test_independent_refresh_obeys_build_lock_and_preserves_index_state(tmp_path):
    import fcntl

    _, _, cycle = _run(tmp_path, onto_due=False, merge_rc=3)
    script = tmp_path / "tools" / SCRIPT.name
    work = tmp_path / "work"
    calls = tmp_path / "calls"
    calls.write_text("")
    due = cycle / "last-ontology"
    due.unlink()
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path / "home"),
           WORK_VAR: str(work), STORE_VAR: "s3://example/store"}

    def run(*args):
        return subprocess.run(["bash", str(script), *args], env=env, timeout=10).returncode

    with (cycle / "ontology.lock").open("w") as build:
        fcntl.flock(build, fcntl.LOCK_EX)
        assert run("--ontology-only") == 0
        assert calls.read_text() == ""
        assert run() == 1
        assert "ontology" not in calls.read_text()
        assert not due.exists()
    failed = (cycle / "last-fail").read_bytes()
    calls.write_text("")
    with (cycle / "lock").open("w") as merge:
        fcntl.flock(merge, fcntl.LOCK_EX)
        assert run() == 0 and calls.read_text() == ""
        assert run("--ontology-only") == 0
        assert due.exists()
        assert run("--ontology-only") == 0
        assert calls.read_text() == "ontology\n"
        due.unlink()
        _stub(script.parent / "rebuild_ontology.sh", "exit 3")
        assert run("--ontology-only") == 1
        assert not due.exists()
    assert (cycle / "last-fail").read_bytes() == failed
    assert not (cycle / "last-ok").exists()


def test_failed_publication_still_merges_and_keeps_refresh_due(tmp_path):
    rc, steps, cycle = _run(tmp_path, onto_due=True, build_rc=3)
    assert (rc, steps) == (1, ["sync", "index update", "ontology", "index merge"])
    assert not (cycle / "last-ontology").exists()
    assert (cycle / "last-fail").exists()


@pytest.mark.parametrize("filename, args", [("lock", []), ("ontology.lock", ["--ontology-only"])])
def test_lock_open_failure_stops_before_any_work(tmp_path, filename, args):
    _, _, cycle = _run(tmp_path, onto_due=False)
    (cycle / filename).unlink()
    (cycle / filename).mkdir()
    calls = tmp_path / "calls"
    calls.write_text("")
    (cycle / "last-ontology").unlink()
    script = tmp_path / "tools" / SCRIPT.name
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path / "home"),
           WORK_VAR: str(tmp_path / "work"), STORE_VAR: "s3://example/store"}
    result = subprocess.run(["bash", str(script), *args], env=env, timeout=10)
    assert result.returncode == 1
    assert calls.read_text() == ""


@pytest.mark.parametrize("error", [1, 64])
@pytest.mark.parametrize("args, fd", [([], 9), (["--ontology-only"], 8)])
def test_lock_errors_are_not_contention(tmp_path, error, args, fd):
    _, _, cycle = _run(tmp_path, onto_due=False)
    (cycle / "last-ontology").unlink()
    tools = tmp_path / "tools"
    calls = tmp_path / "calls"
    calls.write_text("")
    _stub(tools / "flock", f'[ "$*" = "-n -E 75 {fd}" ] || exit 99\nexit {error}')
    env = {"PATH": str(tools) + ":" + os.environ["PATH"], "HOME": str(tmp_path / "home"),
           WORK_VAR: str(tmp_path / "work"), STORE_VAR: "s3://example/store"}
    result = subprocess.run(["bash", str(tools / SCRIPT.name), *args], env=env, timeout=10)
    assert result.returncode == error
    assert not (cycle / "last-ontology").exists()
    assert calls.read_text() == ""
