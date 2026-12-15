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


def _run(tmp_path: Path, *, onto_due: bool, merge_rc: int = 0, update_rc: int = 0, small: str | None = None):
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
    _stub(tools / "rebuild_ontology.sh", f'echo ontology >> "{calls}"')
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
