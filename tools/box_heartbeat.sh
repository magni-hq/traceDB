#!/bin/bash
# box_heartbeat.sh STATUS [DETAIL] -- write s3://<bucket>/health/heartbeat.json (time, status, detail, last_ok). Keyless (instance role).
# STATUS: ok | running | alive | alert. last_ok is advanced only by `ok`. `tracedb health` and the CloudWatch alarm read this.
W=${TRACEDB_WORK:-$HOME/tracedb-work}; mkdir -p "$W/state"
[ -f ~/.config/tracedb/env ] && { set -a; . ~/.config/tracedb/env; set +a; }
B=${TRACEDB_STORE%/*}
[ "$1" = ok ] && date -u +%FT%TZ > "$W/state/last_ok"
LAST=$(cat "$W/state/last_ok" 2>/dev/null || echo never)
[ "$1" = alive ] && S=$(cat "$W/state/status" 2>/dev/null || echo ok) || { S=$1; echo "$1" > "$W/state/status"; }
CODE=$(git -C "$W/traceDB" rev-parse --short HEAD 2>/dev/null || echo unknown)
ORIGIN=$(git -C "$W/traceDB" remote get-url origin 2>/dev/null | sed -E 's#^(https://|git@)github.com[:/]##; s#\.git$##')
printf '{"time":"%s","status":"%s","detail":"%s","last_ok":"%s","host":"tracedb-sync","code":"%s","origin":"%s"}\n' "$(date -u +%FT%TZ)" "$S" "${2:-}" "$LAST" "$CODE" "${ORIGIN:-unknown}" > "$W/state/hb.json"
"$W/venv/bin/python" "$W/traceDB/tools/tls13_client.py" put "$W/state/hb.json" "$B/health/heartbeat.json" --content-type application/json
