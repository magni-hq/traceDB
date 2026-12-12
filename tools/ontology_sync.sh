#!/usr/bin/env bash
# ontology_sync.sh -- keep this machine's read copies current, so a search never waits on a download.
# Installed as ~/.local/bin/ontology-sync, run by ontology-sync.timer every 5 min (laptop and the ops host).
#   1. pull the published ontology into $ONTOLOGY_DIR (what `ontolagni find` and `tracedb ask` read)
#   2. tracedb index prefetch: download new search-index generations, delete ones the manifest dropped
set -euo pipefail
[ -f ~/.config/tracedb/env ] && { set -a; . ~/.config/tracedb/env; [ -f ~/.config/tracedb/env.local ] && . ~/.config/tracedb/env.local; set +a; }
O=${ONTOLOGY_DIR:-$HOME/ontology}; mkdir -p "$O"
CANON=${ONTOLOGY_DESTS:-${TRACEDB_STORE%/*}/ontology/}; CANON=${CANON%% *}
AWS=$(command -v aws || echo "$HOME/.local/bin/aws")
OPY=${ONTOLAGNI_PY:-$HOME/tracedb-work/venv/bin/python}
# --exact-timestamps: a download otherwise skips a changed file of unchanged size (meta.json, ONTOLOGY.md), and
# ~/ontology served a week-old meta.json next to a current ontology.jsonl (found 2026-12-09, ops/tdb-freshness).
# Every other copy a seat may read (ONTOLAGNI_EXTRA_DIRS; rsi-lab's ~/.local/share/ontolagni when present) gets the same.
for d in "$O" ${ONTOLAGNI_EXTRA_DIRS:-} $([ -d ~/.local/share/ontolagni ] && [ ! ~/.local/share/ontolagni -ef "$O" ] && echo ~/.local/share/ontolagni); do
  "$AWS" s3 sync "$CANON" "$d/" --only-show-errors --exact-timestamps --exclude 'catalog.jsonl.gz'
  # Prewarm ontolagni's parsed-ontology cache of THIS copy (the cache is keyed per copy path): a sync that changed a
  # file makes the next `ontolagni find` / `tracedb ask` reading this copy re-parse it (5-12 s). Pay that here, not in
  # a query; a no-op load when unchanged. Skipped where ontolagni is not installed; never fails the sync.
  [ -x "$OPY" ] && { nice "$OPY" -I -c "import sys; from ontolagni.query import Onto; Onto(sys.argv[1])" "$d" 2>/dev/null || true; }
done
TDB=$(command -v tracedb || echo "$HOME/tracedb-work/venv/bin/tracedb")
# A machine whose asks run on TRACEDB_ASK_HOST does not keep its own index copy (a slow link never catches up).
[ -n "${TRACEDB_ASK_HOST:-}" ] || nice "$TDB" index prefetch
