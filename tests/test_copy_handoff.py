"""Exercise the rebuild with isolated command stubs, including the legacy path."""
from pathlib import Path
import re
import subprocess

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "rebuild_ontology.sh"
TEXT = SCRIPT.read_text()
STORE = re.search(r"\$\{(\w+_STORE)%", TEXT)[1]
VENV = re.search(r"\$\{(\w+_VENV):-", TEXT)[1]
CLI = re.search(r'T="\$BIN/(\w+)"', TEXT)[1]
CHECK = "systemctl --user is-active --quiet ontology-copy.timer"
START = "systemctl --user start --no-block ontology-copy.service"
DIRECT = CLI + " put pub --prefix ontology/"


def run(home, mode=None, fail="", dry=False, custom=False):
    commands = home / "bin"
    commands.mkdir()
    for name in (CLI, "python", "ontolagni", "systemctl"):
        exe = commands / name
        exe.write_text("""#!/bin/bash
set -eu
echo "${0##*/} $*" >> "$HOME/log"
case "$*" in
    export-catalog*) touch catalog.jsonl ;;
    *sync-down*) if [[ "$FAIL" == sync ]]; then exit 8; fi; touch pub/complete ;;
    *ontology-copy.*) test -f pub/complete ;;
esac
if [[ "${0##*/} $*" == "$FAIL" ]]; then exit 7; fi
""")
        exe.chmod(0o700)
    env = dict(HOME=str(home), PATH=f"{commands}:/usr/bin:/bin", VAULT_STORE="unused",
               FAIL=fail, NO_PUBLISH=str(int(dry)))
    if custom:
        env["ONTO_WORK"] = str(home / "custom")
    env[STORE] = "s3://example/store"
    env[VENV] = str(home)
    if mode is not None:
        env["ONTOLOGY_COPY_MODE"] = mode
    proc = subprocess.run(["bash", str(SCRIPT)], env=env, timeout=10, capture_output=True, text=True)
    calls = (home / "log").read_text().splitlines()
    selected = [c for c in calls if c.startswith(("systemctl ", CLI + " put "))]
    return proc.returncode, selected, proc.stdout


@pytest.mark.parametrize("mode,fail,rc,expected", [
    (None, "", 0, [DIRECT]), ("direct", DIRECT, 7, [DIRECT]),
    ("service", "", 0, [CHECK, START]), ("service", CHECK, 7, [CHECK]),
    ("service", START, 7, [CHECK, START]), ("service", "sync", 8, []),
    ("typo", "", 1, []), ("", "", 1, []),
])
def test_handoff(tmp_path, mode, fail, rc, expected):
    code, calls, out = run(tmp_path, mode, fail)
    assert (code, calls) == (rc, expected)
    assert ("store copy requested, verify the service receipt" in out) == (mode == "service" and rc == 0)


def test_build_only(tmp_path):
    assert run(tmp_path, "service", dry=True)[:2] == (0, [])


@pytest.mark.parametrize("mode", ["service", "direct"])
def test_custom_work_directory(tmp_path, mode):
    code, calls, out = run(tmp_path, mode, custom=True)
    if mode == "service":
        assert (code, calls) == (1, [])
        assert "5 publish" not in out
    else:
        assert (code, calls) == (0, [DIRECT])
