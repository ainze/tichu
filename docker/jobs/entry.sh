#!/bin/bash
# Runs one job command and records its outcome in /work/out:
#   log.txt      combined stdout+stderr (also visible via `docker logs`)
#   started_at   UTC timestamp when the command started
#   finished_at  UTC timestamp when it ended
#   exit_code    the command's real exit status (absent = still running or killed)
set -u
OUT=/work/out
mkdir -p "$OUT"
rm -f "$OUT/exit_code" "$OUT/finished_at"
date -u +%Y-%m-%dT%H:%M:%SZ > "$OUT/started_at"
echo "+ $*" | tee "$OUT/log.txt"
set -o pipefail
"$@" 2>&1 | tee -a "$OUT/log.txt"
code=${PIPESTATUS[0]}
date -u +%Y-%m-%dT%H:%M:%SZ > "$OUT/finished_at"
echo "$code" > "$OUT/exit_code"
exit "$code"
