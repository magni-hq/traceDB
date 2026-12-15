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


def _run(tmp_path: Path, *, onto_due: bool, merge_rc: int = 0, update_rc: int = 0, small: str | None = None, jobs: str | None = None):
    tools, work, home = tmp_path / "tools", tmp_path / "work", tmp_path / "home"
    (work / "venv" / "bin").mkdir(parents=True)
    tools.mkdir()
    home.mkdir()
    shutil.copy(SCRIPT, tools / "index_cycle.sh")
    calls = tmp_path / "calls"
    priorities = tmp_path / "priorities"
    _stub(tools / "nice", f'echo "$1 $2 $4 $5" >> "{priorities}"\nshift 2\nexec "$@"')
    argv = tmp_path / "argv"
    log = f'echo "$*" >> "{calls}"\nprintf "%s|" "$@" >> "{argv}"'
    _stub(work / "venv" / "bin" / CLI,
          log + f'\n[ "$1 $2" = "index update" ] && exit {update_rc}\n[ "$1 $2" = "index merge" ] && exit {merge_rc}\nexit 0')
    _stub(work / "venv" / "bin" / "python", "exit 0")
    _stub(tools / "rebuild_ontology.sh", f'echo ontology >> "{calls}"')
    cyc = work / "index-cycle"
    cyc.mkdir()
    if not onto_due:
        (cyc / "last-ontology").write_text(str(int(time.time())))
    env = {"PATH": f"{tools}:{os.environ['PATH']}", "HOME": str(home), WORK_VAR: str(work), STORE_VAR: "s3://example/store",
           "ONTOLOGY_EVERY_S": "3600"}
    if jobs is not None:
        env["INDEX_JOBS"] = jobs
    if small is not None:
        env[SMALL_VAR] = small
    r = subprocess.run(["bash", str(tools / "index_cycle.sh")], env=env,
                       capture_output=True, text=True, timeout=60)
    lines = calls.read_text().splitlines()
    assert argv.read_text() == (f"index|update|--jobs|{jobs or 8}|"
                                f"index|merge|--min-deltas|3|--small|{small or 20000}|")
    assert priorities.read_text().splitlines()[0] == "-n 10 index update"
    assert lines[0] == f"index update --jobs {jobs or 8}"
    merges = [l for l in lines if l.startswith("index merge")]
    assert merges == [f"index merge --min-deltas 3 --small {small or 20000}"]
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
    rc, steps, _ = _run(tmp_path, onto_due=False, small="500 600")
    assert (rc, steps) == (0, ["index update", "index merge"])


def test_update_error_keeps_failure_stamp_and_runs_due_ontology(tmp_path):
    rc, steps, cyc = _run(tmp_path, onto_due=True, update_rc=7)
    assert (rc, steps) == (1, ["index update", "ontology", "index merge"])
    assert (cyc / "last-fail").exists() and not (cyc / "last-ok").exists()


@pytest.mark.parametrize("jobs", ["3", "", "1 2", "2 --prefix extra/"])
def test_update_workers_accept_override_and_empty_default(tmp_path, jobs):
    rc, steps, _ = _run(tmp_path, onto_due=False, jobs=jobs)
    assert (rc, steps) == (0, ["index update", "index merge"])
