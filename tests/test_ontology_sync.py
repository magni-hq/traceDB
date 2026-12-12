"""tools/ontology_sync.sh: after pulling each ontology copy it prewarms THAT copy's parsed-ontology cache (the cache is
keyed per copy path, so warming only the first copy leaves a seat reading another copy to pay the build in its first
ask). A missing or failing prewarm never fails the sync."""
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "ontology_sync.sh"


def _run(tmp_path, py_exit=0, with_py=True):
    home, bin_ = tmp_path / "home", tmp_path / "bin"
    home.mkdir(); bin_.mkdir()
    log = tmp_path / "calls.log"
    # fake aws: "s3 sync SRC DEST/ ..." writes a synthetic ontology into DEST and logs the call
    (bin_ / "aws").write_text(f"""#!/bin/sh
echo "aws $4" >> {log}
mkdir -p "$4"; echo '{{"id":"zeta-9b"}}' > "$4/ontology.jsonl"; echo '{{}}' > "$4/meta.json"
""")
    # fake prewarm interpreter: logs the copy it was given (last arg) and whether that copy was already pulled
    py = bin_ / "fakepy"
    py.write_text(f"""#!/bin/sh
for a; do d=$a; done
[ -f "$d/ontology.jsonl" ] && seen=pulled || seen=missing
echo "warm $d $seen" >> {log}
exit {py_exit}
""")
    for f in bin_.iterdir():
        f.chmod(0o755)
    o, extra = tmp_path / "onto", tmp_path / "extra"
    env = {"HOME": str(home), "PATH": f"{bin_}:/usr/bin:/bin", "ONTOLOGY_DIR": str(o), "ONTOLAGNI_EXTRA_DIRS": str(extra),
           "ONTOLOGY_DESTS": "s3://bucket-x/ontology/", "TRACEDB_ASK_HOST": "elsewhere",
           "ONTOLAGNI_PY": str(py if with_py else tmp_path / "absent")}
    r = subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True, text=True, timeout=60)
    calls = log.read_text().splitlines() if log.exists() else []
    return r, calls, o, extra


def test_every_pulled_copy_is_prewarmed_right_after_its_pull(tmp_path):
    r, calls, o, extra = _run(tmp_path)
    assert r.returncode == 0, r.stderr
    assert calls == [f"aws {o}/", f"warm {o} pulled", f"aws {extra}/", f"warm {extra} pulled"]


def test_a_failing_prewarm_does_not_fail_the_sync(tmp_path):
    r, calls, o, extra = _run(tmp_path, py_exit=3)
    assert r.returncode == 0, r.stderr
    assert calls == [f"aws {o}/", f"warm {o} pulled", f"aws {extra}/", f"warm {extra} pulled"]


def test_no_prewarm_interpreter_still_syncs_every_copy(tmp_path):
    r, calls, o, extra = _run(tmp_path, with_py=False)
    assert r.returncode == 0, r.stderr
    assert calls == [f"aws {o}/", f"aws {extra}/"]
