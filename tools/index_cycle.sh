#!/usr/bin/env bash
# index_cycle.sh -- search-index update + merge and the hourly ontology rebuild, on a host that holds the
# redaction config (~/.config/tracedb/env with TRACEDB_REDACT_TERMS). Run by tools/systemd/tracedb-index-cycle.timer.
# These were steps 4-5 of box_sync.sh; a sync box without the redaction config cannot write the main store
# (the write guard refuses), so box_sync.sh now skips them unless TRACEDB_BOX_INDEX=1.
# Stamps: $W/last-ok or $W/last-fail (UTC time of the last finished cycle).
set -uo pipefail
[ -f ~/.config/tracedb/env ] && { set -a; . ~/.config/tracedb/env; set +a; }
TW=${TRACEDB_WORK:-$HOME/tracedb-work}; T=$TW/venv/bin/tracedb; PY=$TW/venv/bin/python
TL=$(cd "$(dirname "$0")" && pwd)
W=${INDEX_CYCLE_DIR:-$TW/index-cycle}; mkdir -p "$W"; cd "$W" || exit 1
log() { echo "[$(date -u +%H:%M:%SZ)] $*"; }
fail=0
# This host runs periodic prefetch, which also prunes superseded generations.
export INDEX_CYCLE_CACHE=1
# An independent timer can refresh the ontology while the index is folding.
# Both callers serialize the shared build directory and due stamp.
if [ "${1:-}" != --ontology-only ]; then
  exec 9>"$W/lock" || exit 1
  flock -n -E 75 9 || { rc=$?; [ "$rc" = 75 ] && exit 0; exit "$rc"; }
  log "index update"
  $T sync && nice -n 10 $T index update --small "${MERGE_SMALL:-20000}" --jobs "${INDEX_JOBS:-8}" || { log "index rc=$?"; fail=1; }
  # Both the ontology build and the merge delay the next index refresh.
  refresh_started=$(date +%s) || { refresh_started=; fail=1; }
fi
(
  exec 8>"$W/ontology.lock" || exit 1
  flock -n -E 75 8 || { rc=$?; [ "$rc" = 75 ] && exit 0; exit "$rc"; }
fail=0
LASTO=$W/last-ontology; NOW=$(date +%s)
if [ ! -f "$LASTO" ] || [ $((NOW - $(cat "$LASTO"))) -gt "${ONTOLOGY_EVERY_S:-3600}" ]; then
  log "ontology rebuild"
  $PY "$TL/tls13_client.py" get "${TRACEDB_STORE%/*}/setup/describe.json" describe.json 2>/dev/null || true
  touch "$W/ontology-start"
  if DESCRIBE=$W/describe.json nice -n 10 bash "$TL/rebuild_ontology.sh"; then echo "$NOW" > "$LASTO"; else
    log "ontology rc=$?"; fail=1
    # pub/ is refilled only after the publish worked: then only the store copy failed, and a build at once would fail the
    # same way. Count it as built, so it runs when next due instead of back to back. The cycle still fails.
    if [ "${ONTO_WORK:-$TW/onto-build}/pub/meta.json" -nt "$W/ontology-start" ]; then echo "$NOW" > "$LASTO"; log "ontology published, store copy failed: next build when due"; fi
  fi
fi
exit "$fail"
) || fail=$?
if [ "${1:-}" = --ontology-only ]; then exit "$fail"; fi
# merge runs last: a long fold (an hour on a loaded host) must not hold back the ontology rebuild, and a
# timeout that kills the fold then loses only the fold, which the next cycle redoes.
# every search opens every generation: keep base + 2 deltas. Each update replaces the small tail of deltas (a few
# thousand files, seconds); once that tail passes MERGE_SMALL files every delta folds into one (bigger, rarer).
nice -n 10 $T index merge --min-deltas 2 --small "${MERGE_SMALL:-20000}" || { log "index merge rc=$?"; fail=1; }
# A long cycle can span timer ticks. Refresh the tail once while we still
# own the writer lock. Never race the merge or reset an earlier failure.
if ! refresh_ended=$(date +%s); then
  fail=1
elif [ -n "$refresh_started" ] && [ $((refresh_ended - refresh_started)) -ge 1200 ]; then
  log "index catch-up"
  $T sync && nice -n 10 $T index update --small "${MERGE_SMALL:-20000}" --jobs "${INDEX_JOBS:-8}" || { log "catch-up rc=$?"; fail=1; }
fi
rm -f "$W/last-ok" "$W/last-fail"; date -u +%FT%TZ > "$W/last-$( [ $fail = 0 ] && echo ok || echo fail )"
log "done fail=$fail"; exit $fail
