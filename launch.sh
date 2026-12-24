#!/usr/bin/env bash
# ============================================================================
#  Start the 4-day training campaign in the background.
#
#      bash launch.sh            # campaign: encoder + DiT B, L, XL (~90 h)
#      bash launch.sh pilot      # encoder + DiT-L only (~8 h)
#      bash launch.sh smoke      # setup + tests + tiny run (minutes)
#
#  - If .env is missing but .env.enc exists, asks for the short passphrase once
#    and decrypts the W&B key (nothing long to type).
#  - Runs detached (setsid + nohup): closing the terminal / AnyDesk does not stop it.
#  - Blocks sleep/suspend while it runs (systemd-inhibit), if the system allows it.
#  - Refuses to start a second campaign while one is running.
# ============================================================================
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")"
MODE="${1:-campaign}"
mkdir -p logs runs

# ── already running? ──
if [ -f runs/.active.pid ] && kill -0 "$(cat runs/.active.pid)" 2>/dev/null; then
    echo "A campaign is already running (pid $(cat runs/.active.pid))."
    echo "Watch it:  bash status.sh        Stop it:  kill $(cat runs/.active.pid)"
    exit 1
fi

# ── W&B key: decrypt .env.enc with a short passphrase ──
if [ ! -f .env ] && [ -f .env.enc ]; then
    for i in 1 2 3; do
        read -r -s -p "Passphrase for .env.enc (Enter = run without W&B): " PASS; echo
        [ -z "$PASS" ] && { echo "Continuing without W&B."; break; }
        if printf '%s' "$PASS" | openssl enc -d -aes-256-cbc -pbkdf2 -iter 600000 -md sha256 -a -A \
                -in .env.enc -out .env.tmp -pass stdin 2>/dev/null && grep -q '^WANDB_API_KEY=.\+' .env.tmp; then
            mv .env.tmp .env; chmod 600 .env; echo "✅ .env decrypted (W&B key loaded)."; break
        fi
        rm -f .env.tmp; echo "❌ Wrong passphrase ($i/3)."
    done
    unset PASS
fi
# ── W&B key: check it ONLINE now, while you are still at the terminal ──
WB_KEY="$(grep -m1 '^WANDB_API_KEY=' .env 2>/dev/null | cut -d= -f2- | tr -d '\r"'"'"' ')"
if [ -z "$WB_KEY" ]; then
    echo "W&B: no key — training runs without W&B (local logs + TensorBoard)."
else
    WB_USER="$(printf 'user = "api:%s"\n' "$WB_KEY" | curl -s -m 20 -K - -H 'Content-Type: application/json' \
        -d '{"query":"{ viewer { username } }"}' https://api.wandb.ai/graphql \
        | grep -o '"username":"[^"]*"' | cut -d'"' -f4)"
    if [ -n "$WB_USER" ]; then
        echo "✅ W&B: key valid (user $WB_USER) — project ${WANDB_PROJECT:-$(grep -m1 '^WANDB_PROJECT=' .env | cut -d= -f2- | tr -d '\r')}"
    else
        echo ""
        echo "❌❌ W&B KEY REJECTED (expired, revoked or wrong), or api.wandb.ai is unreachable."
        echo "    Make a new key at https://wandb.ai/authorize and put it in .env (WANDB_API_KEY=...)."
        read -r -p "    Start anyway WITHOUT W&B (local logs + TensorBoard only)? [y/N] " ANS
        case "$ANS" in y|Y) echo "Continuing without W&B." ;; *) echo "Aborted — nothing started."; exit 1 ;; esac
    fi
fi
unset WB_KEY

# ── sleep inhibitor ──
INHIBIT=()
if command -v systemd-inhibit >/dev/null 2>&1 && \
   systemd-inhibit --what=idle:sleep --who=CardioEquation --why=test --mode=block true >/dev/null 2>&1; then
    INHIBIT=(systemd-inhibit --what=idle:sleep --who=CardioEquation --why="ECG model training" --mode=block)
    echo "Sleep/suspend blocked while training runs."
else
    echo "⚠️  Could not block suspend. Make sure the machine never sleeps:"
    echo "    Settings → Power → Automatic Suspend: Off   (or: sudo systemctl mask sleep.target suspend.target)"
fi

# ── start detached ──
TS="$(date '+%Y%m%d_%H%M%S')"
export CAMPAIGN_TS="$TS"
setsid nohup "${INHIBIT[@]}" bash run_all.sh "$MODE" > "logs/launcher_${TS}.out" 2>&1 < /dev/null &
PID=$!
echo "$PID" > runs/.active.pid
echo "$TS" > runs/.active.ts
sleep 3
if ! kill -0 "$PID" 2>/dev/null; then
    echo "❌ The campaign exited immediately:"; cat "logs/launcher_${TS}.out"; exit 1
fi
cat <<EOF

✅ Campaign started (pid $PID, mode $MODE).
   Live log:  tail -f logs/${MODE}_${TS}.log
   Summary:   bash status.sh

Before you leave (about 30–60 min after starting), check \`bash status.sh\` shows:
   smoke      OK
   preflight  OK      <- real data went through encoder → DiT → evaluation
After that you can disconnect; it keeps running.
EOF
