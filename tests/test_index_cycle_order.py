import importlib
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


def _run(tmp_path: Path, *, onto_due: bool, merge_rc: int = 0, build_rc: int = 0, update_rc: int = 0, small: str | None = None, jobs: str | None = None):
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
    _stub(tools / "nice", 'printf "%s\\0" "$@" >> "$HOME/nice-args"\nshift 2\nexec "$@"')
    env["PATH"] = str(tools) + ":" + env["PATH"]
    if small is not None:
        env["INDEX_JOBS"] = jobs if jobs is not None else "5"
        env[SMALL_VAR] = small
    r = subprocess.run(["bash", str(tools / "index_cycle.sh")], env=env,
                       capture_output=True, text=True, timeout=60)
    lines = calls.read_text().splitlines()
    size = small or "20000"
    workers = ("5" if jobs is None else jobs or "8") if small is not None else "8"
    prefix = ["-n", "10", str(work / "venv" / "bin" / CLI), "index"]
    assert (home / "nice-args").read_text().split("\0") == [
        *prefix, "update", "--small", size, "--jobs", workers,
        *(["-n", "10", "bash", str(tools / "rebuild_ontology.sh")] if onto_due else []),
        *prefix, "merge", "--min-deltas", "2", "--small", size, "",
    ]
    assert lines[0] == f"index update --small {size} --jobs {workers}"
    merges = [l for l in lines if l.startswith("index merge")]
    assert merges == [f"index merge --min-deltas 2 --small {small or 20000}"]
    steps = [" ".join(l.split()[:2]) for l in lines]
    return r.returncode, steps, cyc


@pytest.mark.parametrize("onto_due, expected", [
    (True, ["index update", "ontology", "index merge"]),
    (False, ["index update", "index merge"]),
])
def test_the_merge_runs_last_whether_or_not_the_ontology_is_due(tmp_path, onto_due, expected):
    rc, steps, cyc = _run(tmp_path, onto_due=onto_due)
    assert (rc, steps) == (0, expected)
    assert (cyc / "last-ok").exists() and not (cyc / "last-fail").exists()


def test_a_failed_merge_marks_the_cycle_failed(tmp_path):
    rc, steps, cyc = _run(tmp_path, onto_due=False, merge_rc=3)
    assert (rc, steps) == (1, ["index update", "index merge"])
    assert (cyc / "last-fail").exists() and not (cyc / "last-ok").exists()


def test_the_small_tail_size_comes_from_the_env_when_set(tmp_path):
    rc, steps, _ = _run(tmp_path, onto_due=False, small="500")
    assert (rc, steps) == (0, ["index update", "index merge"])


@pytest.mark.parametrize("size,jobs", [("500 600", "3 4"), ("", "")])
def test_override_boundaries_and_empty_defaults(tmp_path, size, jobs):
    rc, steps, _ = _run(tmp_path, onto_due=False, small=size, jobs=jobs)
    assert (rc, steps) == (0, ["index update", "index merge"])


def test_update_sync_failure_stops_before_manifest():
    update_index = importlib.import_module(f"{CLI}.index").update_index

    class Source:
        def sync(self):
            raise OSError("sync unavailable")

    with pytest.raises(OSError, match="sync unavailable"):
        update_index(Source())


def test_update_failure_still_merges(tmp_path):
    rc, steps, cyc = _run(tmp_path, onto_due=False, update_rc=7)
    assert (rc, steps) == (1, ["index update", "index merge"])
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
    assert (rc, steps) == (1, ["index update", "ontology", "index merge"])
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
