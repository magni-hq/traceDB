"""tools/shell_block.sh on a synthetic HOME: a non-interactive login shell (`bash -lc`, as headless agents run)
sees ~/.config/tracedb/env, wins over an earlier export in the profile, and the block is written once."""
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "shell_block.sh"
GUARD = "case $- in\n    *i*) ;;\n      *) return;;\nesac\n"


def _home(tmp_path, login=".profile"):
    h = tmp_path / "h"
    (h / ".config" / "tracedb").mkdir(parents=True)
    (h / ".config" / "tracedb" / "env").write_text("SYN_DIR=$HOME/from-env\nSYN_ONLY=1\n")
    (h / ".config" / "tracedb" / "env.local").write_text("SYN_LOCAL=2\n")
    (h / ".bashrc").write_text(GUARD + "SYN_RC_TAIL=1\n")
    (h / login).write_text('[ -f "$HOME/.bashrc" ] && . "$HOME/.bashrc"\nexport SYN_DIR=$HOME/from-profile\n')
    return h


def _apply(h, os_name="Linux"):
    return subprocess.run(["bash", str(SCRIPT)], env={"HOME": str(h), "PATH": "/usr/bin:/bin", "OS": os_name},
                          capture_output=True, text=True, check=True).stdout


def _shell(h, flags, cmd):
    env = {"HOME": str(h), "PATH": "/usr/bin:/bin", "TERM": "dumb"}
    return subprocess.run(["bash", *flags, cmd], env=env, capture_output=True, text=True, check=True,
                          stdin=subprocess.DEVNULL, start_new_session=True).stdout.strip().splitlines()[-1]


def test_login_shell_loads_env_after_profile_exports(tmp_path):
    h = _home(tmp_path)
    assert _shell(h, ["-lc"], 'echo "${SYN_DIR:-none}|${SYN_ONLY:-none}"') == f"{h}/from-profile|none"
    _apply(h)
    assert _shell(h, ["-lc"], 'echo "$SYN_DIR|$SYN_ONLY|$SYN_LOCAL"') == f"{h}/from-env|1|2"


def test_interactive_shell_still_loads_env(tmp_path):
    h = _home(tmp_path)
    _apply(h)
    assert _shell(h, ["-ic"], 'echo "$SYN_DIR|$SYN_LOCAL"') == f"{h}/from-env|2"


def test_first_login_file_bash_reads_takes_the_block(tmp_path):
    for i, login in enumerate((".bash_profile", ".bash_login")):
        h = _home(tmp_path / str(i), login=login)
        _apply(h)
        assert "# >>> tracedb bootstrap >>>" in (h / login).read_text()
        assert not (h / ".profile").exists()
        assert _shell(h, ["-lc"], 'echo "$SYN_DIR"') == f"{h}/from-env"


def test_bash_profile_wins_over_bash_login(tmp_path):
    h = _home(tmp_path, login=".bash_profile")
    (h / ".bash_login").write_text("SYN_BL=1\n")
    _apply(h)
    assert "# >>> tracedb bootstrap >>>" in (h / ".bash_profile").read_text()
    assert (h / ".bash_login").read_text() == "SYN_BL=1\n"
    assert _shell(h, ["-lc"], 'echo "$SYN_DIR|${SYN_BL:-none}"') == f"{h}/from-env|none"


def test_env_reaches_child_processes(tmp_path):
    h = _home(tmp_path)
    _apply(h)
    assert _shell(h, ["-lc"], 'bash -c \'echo "$SYN_ONLY|$SYN_LOCAL"\'') == "1|2"


def test_vars_set_after_the_block_stay_unexported(tmp_path):
    h = _home(tmp_path)
    _apply(h)
    assert _shell(h, ["-lc"], 'SYN_LATER=1; bash -c \'echo "${SYN_LATER:-none}"\'') == "none"


def test_macos_writes_bashrc_and_zshrc_only(tmp_path):
    h = _home(tmp_path)
    profile = (h / ".profile").read_text()
    out = _apply(h, "Darwin")
    assert out.split("\n")[:-1] == [f"updated {h}/.bashrc", f"updated {h}/.zshrc"]
    assert (h / ".profile").read_text() == profile
    assert (h / ".zshrc").read_text().count("# >>> tracedb bootstrap >>>") == 1


def test_idempotent_and_one_path_entry(tmp_path):
    h = _home(tmp_path)
    first = _apply(h)
    texts = {p: (h / p).read_text() for p in (".bashrc", ".profile")}
    second = _apply(h)
    assert first.split("\n")[:-1] == [f"updated {h}/.bashrc", f"updated {h}/.profile"]
    assert second.split("\n")[:-1] == [f"ok {h}/.bashrc", f"ok {h}/.profile"]
    assert {p: (h / p).read_text() for p in texts} == texts
    for p in texts:
        assert texts[p].count("# >>> tracedb bootstrap >>>") == 1
    path = _shell(h, ["-ilc"], 'echo "$PATH"').split(":")   # login + interactive: both files run the block
    assert path.count(f"{h}/.local/bin") == 1


def test_old_block_is_replaced_in_place(tmp_path):
    h = _home(tmp_path)
    old = ("# >>> tracedb bootstrap >>> (old)\nexport PATH=\"$HOME/.local/bin:$PATH\"\n# <<< tracedb bootstrap <<<\n")
    (h / ".bashrc").write_text(GUARD + old + "SYN_RC_TAIL=1\n")
    _apply(h)
    rc = (h / ".bashrc").read_text()
    assert rc.count("# >>> tracedb bootstrap >>>") == 1 and "(old)" not in rc
    assert rc.endswith("# <<< tracedb bootstrap <<<\nSYN_RC_TAIL=1\n")
