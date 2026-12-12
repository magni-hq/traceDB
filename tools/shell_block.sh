#!/usr/bin/env bash
# shell_block.sh: write the managed tracedb block (PATH + ~/.config/tracedb/env) into the shell start-up files.
# Interactive rc files (~/.bashrc; ~/.zshrc on macOS or when present) and the login profile bash reads
# (the first of ~/.bash_profile, ~/.bash_login, ~/.profile that exists, else ~/.profile; not on macOS): a non-interactive login shell (`bash -lc`, as
# headless agents and systemd launchers use) stops at the interactive guard in ~/.bashrc and would never load the env.
# Appended at the end when absent, so it wins over earlier exports; replaced in place when present. Idempotent.
#   bash tools/shell_block.sh            (bootstrap.sh step 8; uses $HOME)
set -euo pipefail
OS=${OS:-$(uname -s)}
BLOCK='# >>> tracedb bootstrap >>> (managed by traceDB tools/bootstrap.sh; edits inside are overwritten)
case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) export PATH="$HOME/.local/bin:$PATH" ;; esac
[ -f "$HOME/.config/tracedb/env" ] && { set -a; . "$HOME/.config/tracedb/env"; [ -f "$HOME/.config/tracedb/env.local" ] && . "$HOME/.config/tracedb/env.local"; set +a; }
# <<< tracedb bootstrap <<<'
RCS=("$HOME/.bashrc")
{ [ "$OS" = Darwin ] || [ -f "$HOME/.zshrc" ]; } && RCS+=("$HOME/.zshrc")
if [ "$OS" != Darwin ]; then
  # bash -l reads only the first of these that exists
  if [ -f "$HOME/.bash_profile" ]; then RCS+=("$HOME/.bash_profile")
  elif [ -f "$HOME/.bash_login" ]; then RCS+=("$HOME/.bash_login")
  else RCS+=("$HOME/.profile"); fi
fi
for rc in "${RCS[@]}"; do
  touch "$rc"
  python3 -I - "$rc" "$BLOCK" <<'PY'
import sys, re, os
p, block = sys.argv[1], sys.argv[2]
s = open(p).read()
new = re.sub(r"(?s)# >>> tracedb bootstrap >>>.*?# <<< tracedb bootstrap <<<\n?", lambda m: block + "\n", s) if "# >>> tracedb bootstrap >>>" in s \
      else s + ("" if s.endswith("\n") or not s else "\n") + block + "\n"
if new != s:
    open(p + ".tmp", "w").write(new); os.replace(p + ".tmp", p); print("updated", p)
else:
    print("ok", p)
PY
done
