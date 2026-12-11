#!/usr/bin/env bash
# Show the state of the running (or last) campaign.   bash status.sh [lines]
cd "$(dirname "$(readlink -f "$0")")"
N="${1:-25}"
TS="$(cat runs/.active.ts 2>/dev/null)"
PID="$(cat runs/.active.pid 2>/dev/null)"
RUN="$(ls -d runs/*_"$TS" 2>/dev/null | head -1)"
LOG="$(ls -t logs/*_"$TS".log 2>/dev/null | grep -v mimic | head -1)"

if [ -n "$PID" ] && kill -0 "$PID" 2>/dev/null; then echo "● RUNNING (pid $PID) — campaign $TS"
else echo "○ NOT RUNNING — last campaign $TS"; fi
echo ""
if [ -f "$RUN/status.json" ]; then
    python3 - "$RUN/status.json" <<'PY'
import json, sys
for k, v in json.load(open(sys.argv[1])).items():
    print(f"  {k:12s} {v.get('state', ''):9s} {v.get('time', '')}  {v.get('note', '')[:110]}")
PY
fi
echo ""
for d in "$RUN"/dit_*; do
    [ -d "$d" ] || continue
    last=$(grep -h '^Epoch ' "$d"/attempt_*.log 2>/dev/null | tail -1)
    [ -n "$last" ] && echo "  $(basename "$d"): $last"
done
[ -f "logs/mimic_${TS}.log" ] && { echo ""; echo "  MIMIC: $(tail -1 "logs/mimic_${TS}.log" | cut -c1-150)"; }
echo ""
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu \
    --format=csv,noheader | sed 's/^/  GPU /'
echo "  Disk free: $(df -h . | awk 'NR==2 {print $4}')   RAM available: $(awk '/MemAvailable/ {printf "%.0f GB", $2/1048576}' /proc/meminfo)"
echo ""
echo "── last $N log lines ($LOG) ──"
tail -n "$N" "$LOG" 2>/dev/null
