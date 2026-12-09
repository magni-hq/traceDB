#!/usr/bin/env bash
# Back up this laptop's Claude memory and chat transcripts to the ops host, where ops-publish.timer publishes them:
#   memory      -> ~/tracedb-work/memory/laptop/        -> traceDB memory/<name>/README.md + ontology nodes memory/<name>
#   transcripts -> ~/tracedb-work/laptop/claude-projects/ -> traceDB traces/claude-code/wsl-jerry/ (redacted by tools/ingest.py)
# The laptop is volatile (ops/laptop-volatile): nothing may live only here.
set -euo pipefail
# TRACEDB_OPS_HOST (the ops host's ssh alias) comes from the environment or ~/.config/tracedb/env.
H=${TRACEDB_OPS_HOST:-$(sed -n 's/^\(export \)\{0,1\}TRACEDB_OPS_HOST=//p' "$HOME/.config/tracedb/env" 2>/dev/null | tail -1 || true)}
H=${H%\"}; H=${H#\"}
[[ "$H" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || { echo "memory_push: set TRACEDB_OPS_HOST to an ssh host alias (env or ~/.config/tracedb/env)" >&2; exit 2; }
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
MEM="$HOME/.claude/projects/$(printf '%s' "$HOME" | tr / -)/memory/"   # Claude's project dir for $HOME
rsync -a --delete -e "$SSH" "$MEM" "$H:tracedb-work/memory/laptop/"
$SSH "$H" "mkdir -p ~/tracedb-work/laptop/claude-projects ~/tracedb-work/logs"
exec rsync -a -e "$SSH" "$HOME/.claude/projects/" "$H:tracedb-work/laptop/claude-projects/"
