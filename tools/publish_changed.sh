#!/usr/bin/env bash
# publish_changed.sh -- run by ops-publish.timer on the ops host every 10 min: republish the ops runbook and the user's
# memory (tools/publish_ops.py) to traceDB + the ontology when their source pages changed since the last publish.
# Sources: ~/tracedb-work/ops/<topic>/README.md, ~/tracedb-work/memory/laptop/*.md (pushed by the laptop's
# memory-push.timer). Takes the team ingest lock (ops/tracedb-ingest). Idempotent; a failed publish retries next run.
set -uo pipefail
set -a; . ~/.config/tracedb/env; set +a
PY=~/tracedb-work/venv/bin/python
TL=$(cd "$(dirname "$0")" && pwd)   # this checkout's tools/ (the unit runs the locked live worktree)
TOOL=$TL/publish_ops.py
STATE=~/.local/state/ops-publish; mkdir -p "$STATE"
declare -A SRC=([ops]="${OPS_DIR:-$HOME/tracedb-work/ops}" [memory]="${MEMORY_DIR:-$HOME/tracedb-work/memory/laptop}")
# sha1 of the store's "<path> <sha>" listing under <root>/ (its own put changes it too: recomputed after a publish)
served() { timeout 120 "${PY%/python}/tracedb" ls "$1/" 2>/dev/null \
  | $PY -c 'import json,sys; print("\n".join(sorted(e["path"] + " " + str(e.get("sha")) for e in json.load(sys.stdin))))' \
  | sha1sum | cut -c1-40; }
rc=0
for root in ops memory; do
  d=${SRC[$root]}
  [ -d "$d" ] || { echo "$root: no $d"; continue; }
  dig=$(cd "$d" && find . -name '*.md' -type f -print0 | sort -z | xargs -0 sha1sum | sha1sum | cut -c1-40)
  # plus what the store serves: a page put from another machine must reach publish_ops.py, whose guard pulls it into
  # the local copy (else the local page stays behind until its next edit turns into a CONFLICT). A failed listing
  # changes the digest too, so it costs one extra (idempotent) publish, never a missed one.
  dig="$dig-$(served "$root")"
  if [ "$dig" = "$(cat "$STATE/$root.digest" 2>/dev/null)" ]; then echo "$root: unchanged"; continue; fi
  # A compaction can require a full catalog scan. Do that outside the shared
  # lock, then check again inside before resolving conflicts or publishing.
  if ! timeout -k 30 900 "$PY" "$TOOL" --sync-only; then
    echo "$root: sync failed"; rc=1; continue
  fi
  out=$(flock -w 3500 $HOME/pb-intel/.ingest.lock timeout -k 30 900 $PY "$TOOL" --root "$root" --incremental 2>&1); st=$?
  printf '%s\n' "$out" | awk '/CONFLICT/ || !/README\.md: /'  # per-page lines stay quiet; a CONFLICT line stays visible
  if [ $st = 0 ]; then
    # the local half as read before the publish (an edit made meanwhile, or a page the guard pulled, makes the next
    # run publish again: idempotent) and the store half after this publish's own put
    echo "${dig%-*}-$(served "$root")" > "$STATE/$root.digest"; echo "$root: published $(date -u +%FT%TZ)"
  else
    echo "$root: publish failed"; rc=1
  fi
done
# laptop chat transcripts (pushed by the laptop's memory-push.timer): redacting ingest of what changed since the last run
T=~/tracedb-work/laptop/claude-projects
if [ -d "$T" ]; then
  stamp="$STATE/transcripts.stamp"
  full="$STATE/transcripts.full"
  now=$(date +%s)
  age=$(( now - $(stat -c %Y "$stamp" 2>/dev/null || echo 0) ))
  since="$stamp"
  # Reconcile the entire source daily and when the redaction inputs change.
  if [ ! -f "$stamp" ] || [ "$age" -lt 0 ] || [ ! -f "$full" ] ||
     (( now - $(stat -c %Y "$full") >= 86400 )); then
    since=-
  fi
  for config in "$TL/ingest.py" "${TRACEDB_REDACT_TERMS:-}" "${TRACEDB_REDACT_PATTERNS:-}"; do
    if [ -n "$config" ] && [ "$config" -nt "$stamp" ]; then since=-; fi
  done
  if [ "$age" -ge 0 ] && [ "$age" -lt "${TRANSCRIPT_MIN_AGE:-1800}" ]; then echo "transcripts: deferred (${age}s since last)"
  elif [ "$since" = - ] || [ -n "$(find "$T" -type f \( -newer "$stamp" -o -cnewer "$stamp" \) -print -quit)" ]; then
    next=$(mktemp "$STATE/transcripts.next.XXXXXXXX") || exit 1
    export TRACEDB_INGEST_SINCE="$since"
    if flock -w 3500 $HOME/pb-intel/.ingest.lock timeout -k 30 1800 $PY "$TL/ingest.py" "$T=traces/claude-code/wsl-jerry/" | tail -2; then
      mv "$next" "$stamp" || exit 1
      if [ "$since" = - ]; then touch -r "$stamp" "$full" || exit 1; fi
      echo "transcripts: ingested $(date -u +%FT%TZ)"
    else
      rm -f "$next"
      echo "transcripts: ingest failed"; rc=1
    fi
    unset TRACEDB_INGEST_SINCE
  else echo "transcripts: unchanged"; fi
fi
exit $rc
