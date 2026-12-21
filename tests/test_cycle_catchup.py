"""Time advances inside the stub ontology build and merge. No real index or network."""
import os
from pathlib import Path
import re
import shutil
import subprocess

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "tools/index_cycle.sh"


@pytest.mark.parametrize("delay, failure", [
    (1199, ""), (1200, ""), (1201, "merge"), (3600, "first-update"), (3600, "update"),
    (3600, "start-clock"), (3600, "end-clock"),
])
@pytest.mark.parametrize("custom", [True, False, None])
@pytest.mark.parametrize("build", [0, 600])
def test_slow_cycle(tmp_path, delay, failure, custom, build):
    if build and failure == "merge":
        failure = "ontology"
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
    (cycle / "last-ontology").write_text("0" if build else "100000")
    env = {"HOME": str(tmp_path), "PATH": str(tools) + ":" + os.environ["PATH"],
           work_var: str(work), "DELAY": str(delay), "FAIL": failure}
    env[re.search(r"\$\{(\w+_STORE)%", source).group(1)] = "s3://example/store"
    env["BUILD"] = str(build)
    if custom:
        env.update(MERGE_SMALL="456", INDEX_JOBS="3")
    elif custom is None:
        env.update(MERGE_SMALL="", INDEX_JOBS="")
    for name, body in {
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
        "python": "exit 0",
        "rebuild_ontology.sh": 'echo ontology >> calls; echo $((100001 + BUILD)) > clock; [ "$FAIL" != ontology ]',
        "nice": '[ "$1 $2" = "-n 10" ] || exit 9; shift 2; export NICE_OK=1; exec "$@"',
        cli: """
if [ "$2" = update ]; then [ "$NICE_OK" = 1 ] && [ "$#" = 6 ] || exit 9; fi
echo "$*" >> calls
# Initial update time precedes the refresh window. Keep 1199 s below threshold.
if [ "$2" = update ] && [ ! -f merged ]; then
    echo 100001 > clock
    [ "$FAIL" != first-update ] || exit 8
fi
if [ "$2" = merge ]; then
    echo $((100001 + DELAY)) > clock
    touch merged
    if [ "$FAIL" = merge ]; then exit 7; fi
elif [ -n "$FAIL" ] && [ -f merged ] && { [ "$1" = "$FAIL" ] || [ "$2" = "$FAIL" ]; }; then
    exit 8
fi
""",
    }.items():
        tool = (tmp_path if name == "rebuild_ontology.sh" else tools) / name
        tool.write_text("#!/bin/bash\n" + body + "\n")
        tool.chmod(0o755)
    (cycle / "clock").write_text("100000")
    result = subprocess.run(["bash", str(script)], env=env, timeout=10)
    update = f"index update --small {456 if custom else 20000} --jobs {3 if custom else 8}"
    expected = [update, f"index merge --min-deltas 2 --small {456 if custom else 20000}"]
    if build:
        expected.insert(1, "ontology")
    if delay >= 1200 and not failure.endswith("-clock"):
        expected.append(update)
    assert (cycle / "calls").read_text().splitlines() == expected
    assert result.returncode == int(bool(failure))
    assert (cycle / "last-fail").exists() == bool(failure)
    assert (cycle / "last-ok").exists() != bool(failure)
