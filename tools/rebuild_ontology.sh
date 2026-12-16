#!/usr/bin/env bash
# rebuild_ontology.sh -- rebuild + publish the ontology from ANY machine (no Mac-only inputs needed). Idempotent.
#   1. export the main store catalog
#   2. fetch the published ontology (carried over: other writers' nodes and fields are merged, never clobbered)
#   3. inputs from the stores: canonical ssh config (vault keys/files/.ssh/config, temp file, removed after),
#      box registry (config/boxes.json), skills manifest (skills/MANIFEST.json)
#   4. ontolagni build --carry --boxes --skills, verify (must pass), render, wiki
#   5. publish: s3://<bucket>/ontology/ via `ontolagni publish` (compare-and-swap), then the store prefix ontology/
# Other writers (push-boxes, rsi, ...) add nodes with `ontolagni overlay <nodes.jsonl> --name <writer> --to s3://<bucket>/ontology/`;
# their overlays/<writer>.jsonl files are re-applied by every publish, so a rebuild never drops them.
# Config: ~/.config/tracedb/env (TRACEDB_STORE, VAULT_STORE, AWS_PROFILE). Work dir: $ONTO_WORK (default ~/tracedb-work/onto-build).
# Env: NO_PUBLISH=1 builds and verifies only. DESCRIBE=describe.json (README summaries), DOCS=LOCALDIR=STOREPREFIX (box mentions). Extra docs to publish next to the ontology: put them in $ONTO_WORK/extra/.
set -euo pipefail
[ -f ~/.config/tracedb/env ] && { set -a; . ~/.config/tracedb/env; set +a; }
: "${TRACEDB_STORE:?set TRACEDB_STORE}" "${VAULT_STORE:?set VAULT_STORE}"
[ "${TRACEDB_KEYLESS:-0}" = 1 ] || export AWS_PROFILE=${AWS_PROFILE:-lab}   # keyless box (instance role): no profile
BIN=${TRACEDB_VENV:-$HOME/tracedb-work/venv}/bin
HERE=$(cd "$(dirname "$0")" && pwd)
tls13c() { "$BIN/python" "$HERE/tls13_client.py" "$@"; }   # AWS over TLS 1.3 only (the aws CLI offers 1.0-1.3)
W=${ONTO_WORK:-$HOME/tracedb-work/onto-build}
BUCKET_URL=${TRACEDB_STORE%/*}            # s3://bucket
# where the ontology is published: first = canonical, the rest mirrors (all get the same CAS publish)
DESTS=${ONTOLOGY_DESTS:-$BUCKET_URL/ontology/}; CANON=${DESTS%% *}
mkdir -p "$W/prev" "$W/out" "$W/extra"; cd "$W"
step() { echo "=== $(date -u +%H:%M:%S) $*"; }
T="$BIN/tracedb"; O="$BIN/ontolagni"

step "1 catalog"
"$T" export-catalog --out catalog.jsonl; wc -l < catalog.jsonl

step "2 previous ontology (carried)"
# --- fetch_or_default: the default ONLY when the object does not exist (exit 3); any other failure stops the rebuild ---
fetch_or_default() {  # fetch_or_default S3URL DEST DEFAULT-LINE ("" = an empty file)
  local rc=0; tls13c get "$1" "$2" || rc=$?
  if [ $rc -eq 3 ]; then
    if [ -n "$3" ]; then echo "$3" > "$2"; else : > "$2"; fi
  elif [ $rc -ne 0 ]; then
    echo "previous ontology: cannot read $1 (rc $rc): refusing to start from an empty carried copy" >&2; exit $rc
  fi
}
# --- end fetch_or_default ---
fetch_or_default "${CANON}ontology.jsonl" prev/ontology.jsonl ""
fetch_or_default "${CANON}meta.json" prev/meta.json '{}'

step "3 inputs"
SSHCFG=$(mktemp); chmod 600 "$SSHCFG"; trap 'rm -f "$SSHCFG"' EXIT
"$T" --store "$VAULT_STORE" get --max-bytes -1 keys/files/.ssh/config > "$SSHCFG"
"$T" get --max-bytes -1 config/boxes.json > boxes.json
"$T" get --max-bytes -1 skills/MANIFEST.json > skills.json

step "4 build + verify"
rm -rf ontology out; mkdir -p out
"$O" --dir ontology build catalog.jsonl --store "$TRACEDB_STORE" --carry prev/ontology.jsonl \
  --ssh-config "$SSHCFG:keys/files/.ssh/config" --boxes boxes.json:config/boxes.json --skills skills.json --max-depth 4 \
  ${DESCRIBE:+--describe "$DESCRIBE"} ${DOCS:+--docs "$DOCS"}
"$O" --dir ontology verify catalog.jsonl
"$O" --dir ontology render --out out          # local preview; publish re-renders with the overlays applied
gzip -c catalog.jsonl > out/catalog.jsonl.gz
ONTOLOGY_DIR="$W/ontology" "$O" --dir ontology find arc b390 --limit 3 | head -c 600; echo

if [ "${NO_PUBLISH:-0}" != 1 ]; then
  mode=${ONTOLOGY_COPY_MODE-direct}
  case "$mode" in
    direct) ;;
    service)
      if [ -n "${ONTO_WORK-}" ]; then
        echo "copy service requires the default work directory" >&2
        exit 1
      fi
      ;;
    *) echo "invalid ONTOLOGY_COPY_MODE" >&2; exit 1 ;;
  esac
  step "5 publish (compare-and-swap; carries + re-applies every overlays/*.jsonl written by other tools)"
  # shellcheck disable=SC2086
  "$O" --dir ontology publish --to "$DESTS"
  for d in $DESTS; do for f in out/catalog.jsonl.gz extra/*; do [ -f "$f" ] && tls13c put "$f" "$d$(basename "$f")"; done; done
  # store copy = exactly what was published to canonical (incl. other writers' overlay nodes)
  rm -rf pub; mkdir -p pub; tls13c sync-down "$CANON" pub/ --exclude 'overlays/*'
  # Opt in only after the local copy timer is armed. It reads this staging
  # directory and owns verification, retries and the served-copy receipt.
  if [ "$mode" = service ]; then
    systemctl --user is-active --quiet ontology-copy.timer
    systemctl --user start --no-block ontology-copy.service
    step "store copy requested, verify the service receipt"
  else
    "$T" put pub --prefix ontology/
  fi
fi
step "done ($W/out)"
