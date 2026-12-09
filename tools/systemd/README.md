# systemd user units for the search mirrors and publishers

Install: copy the pair into `~/.config/systemd/user/`, then `systemctl --user daemon-reload && systemctl --user enable --now <name>.timer`.

| unit | where | runs |
|---|---|---|
| ontology-sync | every machine that searches | `~/.local/bin/ontology-sync` = `tools/ontology_sync.sh`, every 5 min: pull the ontology, sync the catalog, prefetch index generations |
| ops-publish | the ops-page host only | `tools/publish_changed.sh`, every 10 min: publish changed ops/memory pages, ingest new chat transcripts |
| tracedb-index-cycle | a host with the redaction config (the ops host) | `tools/index_cycle.sh`, at :07 and :37: search-index update + merge, hourly ontology rebuild (was sync-box steps 4-5) |
| memory-push | a workstation with a Claude memory dir | `~/.local/bin/memory-push` = `tools/memory_push.sh`, every 10 min: copy memory + transcripts to the ops-page host (`TRACEDB_OPS_HOST` in env or ~/.config/tracedb/env) |
| search-watch | the eval host (the ops host) | `bench/search_watch.sh`, daily: mine new chat questions, score every set, history in the store, RSI inbox item when the real-question score drops |
