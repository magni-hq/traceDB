#!/bin/bash
# auto_sync.sh -- incremental refresh of the tracedb store from this Mac. Run by launchd every 6 h (com.tracedb.autosync).
# Crash-safe: single-instance lock (stale-pid aware), every step idempotent, stamp only advances after a full run,
# store writes wrapped in the shared mkdir lock logs/store-write.lock. Runs at nice 19 (also set in the plist).
# Steps: snapshot -> changed-source ingest (redacted) -> vault originals -> blobs -> git bundles -> index update -> ontology/wiki.
# Log: ~/tracedb-work/logs/auto-<UTC stamp>.log     Manual run: bash ~/tracedb-work/auto-sync.sh
export PATH=$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:$PATH
cd ~/tracedb-work || exit 1
mkdir -p logs state snap
STAMPNAME=$(date -u +%Y%m%dT%H%M%SZ); LOG=logs/auto-$STAMPNAME.log
exec >>"$LOG" 2>&1
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
# loud failures: ALERT.txt line + macOS notification + heartbeat (state/heartbeat.json) that other agents can read
alert() { echo "$(date -u +%FT%TZ) AUTOSYNC ALERT: $*" >> logs/ALERT.txt; log "ALERT: $*"
  osascript -e "display notification \"$*\" with title \"tracedb autosync\" sound name \"Basso\"" >/dev/null 2>&1 || true; heartbeat "alert" "$*"; }
heartbeat() { printf '{"time":"%s","status":"%s","detail":"%s","last_ok_stamp":"%s","log":"%s"}\n' "$(date -u +%FT%TZ)" "$1" "$2" \
  "$( [ -f state/last-sync.stamp ] && date -u -r state/last-sync.stamp +%FT%TZ || echo never)" "$LOG" > state/heartbeat.json.tmp && mv state/heartbeat.json.tmp state/heartbeat.json; }
heartbeat started ""
LK=state/auto-sync.lock
if ! mkdir "$LK" 2>/dev/null; then
  if kill -0 "$(cat $LK/pid 2>/dev/null)" 2>/dev/null; then log "another auto-sync is running; exit"; exit 0; fi
  rm -rf "$LK"; mkdir "$LK" || exit 0
fi
echo $$ > "$LK/pid"; trap 'rm -rf "$LK"; log exit' EXIT
renice -n 19 $$ >/dev/null 2>&1; taskpolicy -b -p $$ >/dev/null 2>&1 || true

# do not collide with the one-off refresh or any other ingest
if [ ! -f logs/refresh-done.flag ] && pgrep -f "refresh-run.sh" >/dev/null; then log "refresh-run.sh still running; skip this cycle"; exit 0; fi
if pgrep -f "(^|/)(ingest|ingest_blobs|vault_ingest|git_capture)\.py" >/dev/null; then log "another ingest running; skip this cycle"; exit 0; fi
# disk gate: ingest streams to S3 and needs only scratch (bundles are made one repo at a time and deleted after upload); 6 GB is enough
FREE_GB=$(df -g ~ | awk 'NR==2{print $4}'); if [ "${FREE_GB:-0}" -lt 6 ]; then alert "only ${FREE_GB}G free disk (<6G): prune the Mac (see logs/prune-*.log)"; exit 2; fi
[ "${FREE_GB:-0}" -lt 15 ] && log "WARN low disk ${FREE_GB}G"

# a broken CLI (e.g. Homebrew python/libexpat mismatch) must not be reported as expired credentials
aws --version >/dev/null 2>&1 || { alert "aws CLI at $(command -v aws) is broken or missing (this is NOT an expired login)"; exit 2; }
log "aws: $(command -v aws)"
# credentials: long-lived `tracedb` profile if it works, else lab; no prompts when expired
if aws configure list-profiles 2>/dev/null | grep -qx tracedb && AWS_PROFILE=tracedb venv/bin/python traceDB/tools/tls13_client.py whoami >/dev/null 2>&1; then export AWS_PROFILE=tracedb
elif AWS_PROFILE=lab venv/bin/python traceDB/tools/tls13_client.py whoami >/dev/null 2>&1; then export AWS_PROFILE=lab
else alert "AWS credentials expired/missing: run  aws login --profile lab  (cycle skipped, nothing synced)"; exit 2; fi
log "profile $AWS_PROFILE"
ACCT=$(venv/bin/python traceDB/tools/tls13_client.py whoami Account) || exit 2   # the stores are named after the account
export TRACEDB_STORE=s3://tracedb-all-$ACCT-us-east-1/store VAULT_STORE=s3://tracedb-vault-$ACCT-us-east-1/store
PY=venv/bin/python; T=traceDB/tools; LISTS="srcs.txt srcs2.txt srcs3.txt srcs4.txt"
STAMP=state/last-sync.stamp; NEWSTAMP=state/new-sync.stamp; touch "$NEWSTAMP"

withlock() { # withlock cmd... : hold the shared store-write lock only while the command runs
  local n=0; until mkdir logs/store-write.lock 2>/dev/null; do sleep 15; n=$((n+1)); [ $n -gt 480 ] && { log "lock wait > 2h"; return 3; }; done
  "$@"; local rc=$?; rmdir logs/store-write.lock 2>/dev/null; return $rc
}
step() { log "== $*"; }
fail=0

step snapshot; bash $T/system_snapshot.sh snap || fail=1
CH=$($PY $T/changed_srcs.py "$STAMP" $LISTS | tr '\n' ' ')
log "changed sources: $(echo $CH | wc -w)"
if [ -n "$CH" ]; then
  step ingest;  withlock $PY ingest.py $CH       || { log "ingest rc=$?"; fail=1; }
  step vault;   withlock $PY vault_ingest.py $CH || { log "vault rc=$?"; fail=1; }
  printf '%s\n' $CH > state/changed-srcs.txt
  step blobs;   withlock $PY ingest_blobs.py @state/changed-srcs.txt || { log "blobs rc=$?"; fail=1; }
fi
if [ -f srcs4-vault.txt ]; then step vault-extra; withlock $PY vault_ingest.py --all $(cat srcs4-vault.txt) || fail=1; fi
step git-capture;  $PY $T/git_capture.py ${GITCAP_ARGS:-} || { log "git_capture rc=$?"; fail=1; }   # takes the lock itself, per write
step gh-capture;   $PY $T/gh_capture.py || { log "gh_capture rc=$?"; fail=1; }   # all magni-hq repos, or $TRACEDB_GH_OWNER's (+ srcs-github.txt) -> repos/<name>/.git-bundle; clones deleted after capture
cat $LISTS | tr ' ' '\n' | grep = | awk '!s[$0]++' > srcs-all.txt
step rebuild;  withlock bash $T/rebuild_auto.sh || { log "rebuild rc=$?"; fail=1; }
if [ $fail = 0 ]; then mv "$NEWSTAMP" "$STAMP"; log "OK stamp advanced"; heartbeat ok "full run"; else log "finished WITH ERRORS; stamp not advanced (next run re-checks)"; alert "finished WITH ERRORS, stamp not advanced; see $LOG"; fi
date -u +%FT%TZ > state/last-run.txt
