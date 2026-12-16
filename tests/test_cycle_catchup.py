"""Time advances only inside the stub build and merge. No real index or network."""
import os
from pathlib import Path
import re
import shutil
import subprocess

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "tools/index_cycle.sh"


@pytest.mark.parametrize("delay, build, failure", [
    (1199, 0, ""), (1200, 0, ""), (1201, 0, "merge"), (3600, 0, "sync"), (3600, 0, "update"),
    (3600, 0, "start-clock"), (3600, 0, "end-clock"),
    (810, 389, ""), (810, 390, ""), (810, 390, "build"), (0, 1200, ""),
])
@pytest.mark.parametrize("custom", [True, False])
def test_slow_cycle(tmp_path, delay, build, failure, custom):
    script = tmp_path / SCRIPT.name
    shutil.copy(SCRIPT, script)
    source = script.read_text()
    work = tmp_path / "work"
    tools = work / "venv/bin"
    tools.mkdir(parents=True)
    cli = re.search(r"T=\$TW/venv/bin/(\w+)", source).group(1)
    work_var = re.search(r"\$\{(\w+_WORK):-", source).group(1)
    cycle = work / "index-cycle"
    cycle.mkdir()
    env = {"HOME": str(tmp_path), "PATH": str(tools) + ":" + os.environ["PATH"],
           work_var: str(work), "DELAY": str(delay), "FAIL": failure}
    if build:
        env[re.search(r"\$\{(\w+_STORE)%", source).group(1)] = "s3://example/store"
        (tmp_path / "rebuild_ontology.sh").write_text(
            f'echo {100000 + build} > clock\n[ "$FAIL" != build ]\n')
    else:
        (cycle / "last-ontology").write_text("100000")
    if custom:
        env.update(MERGE_SMALL="456", INDEX_JOBS="3")
    for name, body in {
        "python": "exit 0",
        "date": """
if [ "$1" != +%s ]; then exec /bin/date "$@"; fi
if [ -f merged ]; then
    [ "$FAIL" != end-clock ] || { cat clock; exit 2; }
elif [ ! -f tick ]; then
    [ "$FAIL" != start-clock ] || { cat clock; exit 2; }
fi
touch tick
cat clock
""",
        "nice": '[ "$1 $2" = "-n 10" ] || exit 9; shift 2; exec "$@"',
        cli: """
echo "$*" >> calls
if [ "$2" = merge ]; then
    echo $(($(cat clock) + DELAY)) > clock
    touch merged
    if [ "$FAIL" = merge ]; then exit 7; fi
elif [ -n "$FAIL" ] && [ -f merged ] && { [ "$1" = "$FAIL" ] || [ "$2" = "$FAIL" ]; }; then
    exit 8
fi
""",
    }.items():
        tool = tools / name
        tool.write_text("#!/bin/bash\n" + body + "\n")
        tool.chmod(0o755)
    (cycle / "clock").write_text("100000")
    result = subprocess.run(["bash", str(script)], env=env, timeout=10)
    update = f"index update --small {456 if custom else 20000} --jobs {3 if custom else 8}"
    expected = ["sync", update, f"index merge --min-deltas 2 --small {456 if custom else 20000}"]
    if build + delay >= 1200 and not failure.endswith("-clock"):
        expected += ["sync"] if failure == "sync" else ["sync", update]
    assert (cycle / "calls").read_text().splitlines() == expected
    assert result.returncode == int(bool(failure))
    assert (cycle / "last-fail").exists() == bool(failure)
    assert (cycle / "last-ok").exists() != bool(failure)
