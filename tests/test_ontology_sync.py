"""tools/ontology_sync.sh: after pulling each ontology copy it prewarms THAT copy's parsed-ontology cache (the cache is
keyed per copy path, so warming only the first copy leaves a seat reading another copy to pay the build in its first
ask). The real -c payload runs here: a fake interpreter checks for -I, then runs python with a stub ontolagni.query
whose Onto(dir_) logs its argument. A missing or failing prewarm never fails the sync."""
import subprocess, sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "ontology_sync.sh"


def _run(tmp_path, stub_raises=False, with_py=True):
    home, bin_, stub = tmp_path / "home", tmp_path / "bin", tmp_path / "stub" / "ontolagni"
    home.mkdir(); bin_.mkdir(); stub.mkdir(parents=True)
    log = tmp_path / "calls.log"
    (stub / "__init__.py").write_text("")
    (stub / "query.py").write_text(
        "import os\nclass Onto:\n    def __init__(self, dir_):\n"
        f"        open({str(log)!r}, 'a').write('onto ' + dir_ + ' ' + str(os.path.isfile(os.path.join(dir_, 'ontology.jsonl'))) + '\\n')\n"
        + ("        raise RuntimeError('boom')\n" if stub_raises else ""))
    # fake aws: "s3 sync SRC DEST/ ..." writes a synthetic ontology into DEST and logs the call
    (bin_ / "aws").write_text(f"""#!/bin/sh
echo "aws $4" >> {log}
mkdir -p "$4"; echo '{{"id":"zeta-9b"}}' > "$4/ontology.jsonl"
""")
    # fake interpreter: logs its args, refuses without -I, then runs the real payload against the stub package
    py = bin_ / "fakepy"
    py.write_text(f"""#!/bin/sh
for a; do last=$a; done; echo "args $1 $2 n=$# $last" >> {log}
[ "$1" = "-I" ] || {{ echo "no-I" >> {log}; exit 9; }}
shift
PYTHONPATH={tmp_path / 'stub'} exec {sys.executable} "$@"
""")
    for f in bin_.iterdir():
        f.chmod(0o755)
    o, extra = tmp_path / "onto dir", tmp_path / "extra"  # a space in the path pins the quoting
    env = {"HOME": str(home), "PATH": f"{bin_}:/usr/bin:/bin", "ONTOLOGY_DIR": str(o), "ONTOLAGNI_EXTRA_DIRS": str(extra),
           "ONTOLOGY_DESTS": "s3://bucket-x/ontology/", "TRACEDB_ASK_HOST": "elsewhere",
           "ONTOLAGNI_PY": str(py if with_py else tmp_path / "absent")}
    r = subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True, text=True, timeout=60)
    return r, (log.read_text().splitlines() if log.exists() else []), o, extra


def test_real_payload_constructs_onto_on_each_copy_right_after_its_pull(tmp_path):
    r, calls, o, extra = _run(tmp_path)
    assert r.returncode == 0, r.stderr
    assert [c for c in calls if c.startswith(("aws", "onto"))] == [
        f"aws {o}/", f"onto {o} True", f"aws {extra}/", f"onto {extra} True"]


def test_payload_runs_isolated_with_the_copy_path_as_last_arg(tmp_path):
    r, calls, o, extra = _run(tmp_path)
    assert [c for c in calls if c.startswith("args")] == [f"args -I -c n=4 {o}", f"args -I -c n=4 {extra}"]


def test_a_raising_prewarm_does_not_fail_the_sync_and_every_copy_still_warms(tmp_path):
    r, calls, o, extra = _run(tmp_path, stub_raises=True)
    assert r.returncode == 0, r.stderr
    assert "boom" not in r.stderr
    assert [c for c in calls if c.startswith("onto")] == [f"onto {o} True", f"onto {extra} True"]


def test_no_prewarm_interpreter_still_syncs_every_copy(tmp_path):
    r, calls, o, extra = _run(tmp_path, with_py=False)
    assert r.returncode == 0, r.stderr
    assert calls == [f"aws {o}/", f"aws {extra}/"]
