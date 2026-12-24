#!/usr/bin/env bash
# ============================================================================
#  CardioEquation — unattended training campaign (supervisor)
# ============================================================================
#  Start it with   bash launch.sh   (detaches; survives logout / AnyDesk closing)
#  Watch it with   bash status.sh
#
#  Modes:
#    campaign (default)  fresh identity encoder + DiT-ECG B, L, XL (one after another),
#                        each evaluated; everything fitted into CAMPAIGN_HOURS
#    pilot               fresh encoder + DiT-ECG-L for <= 6 h
#    smoke               setup + tests + tiny synthetic multi-GPU run (minutes)
#    quick               smoke + MIT-BIH only (77 MB) + real-data preflight: encoder ->
#                        DiT -> evaluation on a tiny budget (~20-30 min). Run it in the foreground.
#
#  Design rule: NOTHING here should end the campaign early. Every stage retries,
#  falls back, and is bounded in time; a failed model is recorded and the next
#  one starts. Training resumes from its last epoch after any crash.
#
#  Settings (export, or put in .env):
#    CAMPAIGN_HOURS=90      budget for encoder + training + evaluation, counted from when the data
#                           is ready (download time is not counted; CLOCK_AFTER_DATA=0 counts from launch)
#    MODELS="B L XL"        model sizes, trained in this order
#    PATCH_SIZE=5           samples per token (500 tokens)
#    GLOBAL_BATCH=1024      effective batch, kept constant whatever the GPU count
#    USE_MIMIC=1            include MIMIC-IV-ECG (falls back to 0 if disk/time short)
#    MIMIC_TIMEOUT_H=24     give up on MIMIC download+processing after this long
#    ENCODER_EPOCHS=100     identity encoder epochs (also capped at ENCODER_MAX_H)
#    ENCODER_MAX_H=6
#    EVAL_SAMPLES=2000
#    NGPU=auto
# ============================================================================
set -uo pipefail          # deliberately NOT -e: every failure is handled explicitly
cd "$(dirname "$(readlink -f "$0")")"
ROOT="$(pwd)"
MODE="${1:-campaign}"
case "$MODE" in campaign|pilot|smoke|quick) ;; *) echo "Usage: bash run_all.sh [campaign|pilot|smoke|quick]"; exit 2 ;; esac

TS="${CAMPAIGN_TS:-$(date '+%Y%m%d_%H%M%S')}"
mkdir -p logs
LOG="logs/${MODE}_${TS}.log"
exec > >(tee -a "$LOG") 2>&1
T_START=$(date +%s)

if [ -f .env ]; then set -a; # shellcheck disable=SC1090
    source <(tr -d '\r' < .env); set +a; fi   # tolerate Windows line endings

CAMPAIGN_HOURS="${CAMPAIGN_HOURS:-90}"
MODELS="${MODELS:-B L XL}"
PATCH_SIZE="${PATCH_SIZE:-5}"
GLOBAL_BATCH="${GLOBAL_BATCH:-1024}"
USE_MIMIC="${USE_MIMIC:-1}"
MIMIC_TIMEOUT_H="${MIMIC_TIMEOUT_H:-24}"
ENCODER_EPOCHS="${ENCODER_EPOCHS:-100}"
ENCODER_MAX_H="${ENCODER_MAX_H:-6}"
EVAL_SAMPLES="${EVAL_SAMPLES:-2000}"
NGPU_REQ="${NGPU:-auto}"
[ "$MODE" = pilot ] && { MODELS="L"; CAMPAIGN_HOURS="${PILOT_HOURS:-8}"; }
[ "$MODE" = quick ] && { USE_MIMIC=0; CAMPAIGN_HOURS=1; }
SOURCES="mitbih ptbxl chapman"; [ "$MODE" = quick ] && SOURCES="mitbih"
CAMPAIGN_SECS=$(awk -v h="$CAMPAIGN_HOURS" 'BEGIN{printf "%d", h*3600}')   # decimals allowed, e.g. 2.5
T_END=$(( T_START + CAMPAIGN_SECS ))

RUN="runs/${MODE}_${TS}"                 # checkpoints (git-ignored)
OUT="outputs/${MODE}_${TS}"              # reports + metrics (committed)
mkdir -p "$RUN" "$OUT"
FE="$RUN/feature_extractor_contrastive.pt"

export WANDB_PROJECT="${WANDB_PROJECT:-CardioEquation}"
export WANDB_RUN_GROUP="${MODE}_${TS}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export WANDB__SERVICE_WAIT=300 WANDB_INIT_TIMEOUT=300
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
export CLEAN_RAW=1

# ── helpers ────────────────────────────────────────────────────────────────
now() { date +%s; }
hms() { printf '%dh%02dm' $(( $1 / 3600 )) $(( ($1 % 3600) / 60 )); }
step() { echo ""; echo "============================================================";
         echo "  [$(date '+%m-%d %H:%M')] $*  (elapsed $(hms $(( $(now) - T_START ))), left $(hms $(( T_END - $(now) ))))";
         echo "============================================================"; }
status() {  # status <stage> <state> <note>
    "$(command -v python || command -v python3)" - "$RUN/status.json" "$1" "$2" "${3:-}" <<'PY' 2>/dev/null || true
import json, os, sys, time
p, stage, state, note = sys.argv[1:5]
d = json.load(open(p)) if os.path.exists(p) else {}
d[stage] = {'state': state, 'note': note, 'time': time.strftime('%Y-%m-%d %H:%M')}
json.dump(d, open(p, 'w'), indent=1)
PY
    echo "   📌 $1: $2 ${3:+— $3}"
    # Optional phone notification: NTFY_TOPIC=<random-name>, app "ntfy" subscribed to that topic
    if [ -n "${NTFY_TOPIC:-}" ]; then
        curl -s -m 15 -H "Title: CardioEquation $1: $2" -d "${3:-$2} ($(date '+%H:%M'))" \
            "https://ntfy.sh/${NTFY_TOPIC}" >/dev/null 2>&1 &
    fi
}
retry() {  # retry <attempts> <sleep_s> <cmd...>
    local n=$1 s=$2 i; shift 2
    for i in $(seq 1 "$n"); do
        "$@" && return 0
        echo "   ⚠️  attempt $i/$n failed: $*"; [ "$i" -lt "$n" ] && sleep "$s"
    done
    return 1
}
gpu_count() { command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L 2>/dev/null | grep -c '^GPU' || echo 0; }
launcher() {  # sets LAUNCH array for N GPUs
    local n=$1
    if [ "$n" -gt 1 ]; then LAUNCH=(torchrun --standalone --nproc_per_node="$n"); else LAUNCH=(python); fi
}
commit_results() {
    git add -f "$OUT" "$LOG" >/dev/null 2>&1 || true
    git -c user.name="${GIT_AUTHOR_NAME:-CardioEquation-runner}" -c user.email="${GIT_AUTHOR_EMAIL:-runner@localhost}" \
        commit -q -m "Campaign ${TS}: $1" >/dev/null 2>&1 && echo "   💾 git commit (local): $1" || true
}
report() { python scripts/make_report.py "$RUN" "$OUT" "$LOG" >/dev/null 2>&1 || true; }

step "CardioEquation $MODE — run dir $RUN — budget ${CAMPAIGN_HOURS}h, counted once the data is ready"
echo "   host $(hostname) | commit $(git rev-parse --short HEAD 2>/dev/null) | models: $MODELS | log: $LOG"
status setup running

# ── 0. System ──────────────────────────────────────────────────────────────
PY=""
# Inside a container that ships CUDA PyTorch (e.g. NGC nvcr.io/nvidia/pytorch), use that Python.
python3 -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" >/dev/null 2>&1 && PY=python3
[ -n "$PY" ] || for c in python3.12 python3.11 python3.13 python3.10 python3; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then PY="$c"; break; fi
done
[ -n "$PY" ] || { status setup FAILED "Python >= 3.10 not found"; exit 1; }
VISIBLE=$(gpu_count)
if [ "$VISIBLE" -gt 0 ]; then
    nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader | sed 's/^/   GPU /'
    DRIVER_CUDA="$(nvidia-smi | grep -oE 'CUDA Version: [0-9]+\.[0-9]+' | grep -oE '[0-9]+\.[0-9]+' || true)"
else
    DRIVER_CUDA=""; echo "   ⚠️  No GPU visible"
fi
NGPU=$([ "$NGPU_REQ" = auto ] && echo "$VISIBLE" || echo "$NGPU_REQ"); [ "$NGPU" -ge 1 ] 2>/dev/null || NGPU=1
echo "   Python $($PY --version 2>&1 | cut -d' ' -f2) | GPUs $NGPU | RAM $(awk '/MemTotal/ {printf "%.0f GB", $2/1048576}' /proc/meminfo) | free disk $(df -Pk . | awk 'NR==2 {printf "%.0f GB", $4/1048576}')"

# ── 1. Environment (retried) ──────────────────────────────────────────────
step "1. Python environment"
setup_env() {
    if [ ! -x venv_v2/bin/python ]; then
        if "$PY" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" >/dev/null 2>&1; then
            echo "   Using the system's CUDA PyTorch (container) — venv with --system-site-packages"
            "$PY" -m venv --system-site-packages venv_v2 \
                || "$PY" -m venv --system-site-packages --without-pip venv_v2 || return 1
        else
            "$PY" -m venv venv_v2 || return 1
        fi
    fi
    # shellcheck disable=SC1091
    source venv_v2/bin/activate
    python -m pip install -q --upgrade pip wheel || return 1
    local idx=""
    if [ -n "$DRIVER_CUDA" ]; then
        awk_ge() { awk -v a="$1" -v b="$2" 'BEGIN{exit !(a>=b)}'; }
        if awk_ge "$DRIVER_CUDA" 13.0; then idx=cu130; elif awk_ge "$DRIVER_CUDA" 12.8; then idx=cu128; elif awk_ge "$DRIVER_CUDA" 12.6; then idx=cu126
        elif awk_ge "$DRIVER_CUDA" 12.4; then idx=cu124; elif awk_ge "$DRIVER_CUDA" 12.1; then idx=cu121; else idx=cu118; fi
    fi
    if ! python -c "import torch,sys; sys.exit(0 if (torch.cuda.is_available() or not '$idx') else 1)" 2>/dev/null; then
        if [ -n "$idx" ]; then
            # Fallbacks: an older CUDA index, then PyPI (its Linux wheel is a CUDA build too).
            pip install -q --upgrade --force-reinstall torch --index-url "https://download.pytorch.org/whl/$idx" \
              || { [ "$idx" = cu130 ] && pip install -q --upgrade --force-reinstall torch --index-url "https://download.pytorch.org/whl/cu128"; } \
              || pip install -q --upgrade --force-reinstall torch || return 1
        else pip install -q torch || return 1; fi
    fi
    python -c "import torch, sys; sys.exit(0 if (torch.cuda.is_available() or not '$idx') else 1)" \
        || { echo "   ❌ torch $(python -c 'import torch; print(torch.__version__)' 2>/dev/null) cannot use the GPU (driver CUDA $DRIVER_CUDA)"; return 1; }
    pip install -q -r requirements_pytorch.txt || return 1
    # Optional: AWS CLI for fast dataset download from the AWS Open Data mirror (zips are the fallback)
    command -v aws >/dev/null 2>&1 || pip install -q awscli \
        || echo "   ⚠️  awscli not installed — datasets come from physionet.org zips (slower)"
    python -c "import torch; print(f'   torch {torch.__version__} | CUDA {torch.cuda.is_available()} | GPUs {torch.cuda.device_count()}')"
}
if ! retry 3 60 setup_env; then status setup FAILED "pip/venv failed 3x (network?)"; exit 1; fi
# shellcheck disable=SC1091
source venv_v2/bin/activate

# W&B: never fatal
WB=()
if [ -n "${WANDB_API_KEY:-}" ] && python -c "import os, wandb; wandb.login(key=os.environ['WANDB_API_KEY'], relogin=True, verify=True)" >/dev/null 2>&1; then
    echo "   ✅ W&B logged in — group: $WANDB_RUN_GROUP (project $WANDB_PROJECT)"
else
    echo "   ℹ️  W&B unavailable (no/invalid WANDB_API_KEY) — local logs + TensorBoard only"
    WB=(--no_wandb); export WANDB_MODE=disabled
fi

# ── 2. Tests + smoke (the only stage allowed to stop the campaign: you are still logged in) ──
step "2. Regression tests + multi-GPU smoke run"
python src/tests/test_final_run.py || echo "   ⚠️  regression tests reported failures (see above) — continuing"
SMOKE_SIZE=$(echo "$MODELS" | awk '{print $NF}')   # largest model: tests the memory path
smoke() {
    launcher "$1"; rm -rf "$RUN/smoke"
    "${LAUNCH[@]}" src/training/train_dit.py --dataset synthetic --synthetic_samples 512 --epochs 2 \
        --model_size "$SMOKE_SIZE" --patch_size "$PATCH_SIZE" --auto_batch --max_micro_batch 8 \
        --target_global_batch 16 --max_steps_per_epoch 6 --warmup_steps 5 --output_dir "$RUN/smoke" \
        --resume none --no_wandb --no_tensorboard --num_workers 0 && [ -f "$RUN/smoke/DONE.json" ]
}
if smoke "$NGPU"; then status smoke OK "DiT-$SMOKE_SIZE on $NGPU GPU(s)"
elif [ "$NGPU" -gt 1 ] && smoke 1; then
    status smoke DEGRADED "multi-GPU failed, single GPU works — campaign uses 1 GPU"; NGPU=1
else
    status smoke FAILED "training code does not run on this machine — see log"; exit 1
fi
rm -rf "$RUN/smoke"
if [ "$MODE" = smoke ]; then step "✅ smoke finished"; exit 0; fi

# ── 3. Data: small sources now, MIMIC in the background ───────────────────
step "3. Data — MIT-BIH, PTB-XL, Chapman (MIMIC-IV-ECG in background)"
status data running
FREE_GB=$(df -Pk . | awk 'NR==2 {print int($4/1048576)}')
if [ "$USE_MIMIC" = 1 ] && [ "$FREE_GB" -lt 180 ] && [ ! -f data/mimic_iv_ecg_processed.npz ]; then
    echo "   ⚠️  Only ${FREE_GB} GB free (MIMIC needs ~170 GB while processing) — skipping MIMIC"; USE_MIMIC=0
fi
MIMIC_PID=""
if [ "$USE_MIMIC" = 1 ]; then
    ( timeout "${MIMIC_TIMEOUT_H}h" bash -c 'for i in 1 2 3; do python download_all_datasets.py --mimic && exit 0; sleep 120; done; exit 1' \
        > "logs/mimic_${TS}.log" 2>&1 ) &
    MIMIC_PID=$!
    echo "   MIMIC download/processing running in background (pid $MIMIC_PID, log logs/mimic_${TS}.log, limit ${MIMIC_TIMEOUT_H}h)"
fi
for src in $SOURCES; do
    retry 3 120 timeout 3h python download_all_datasets.py --"$src" || echo "   ⚠️  $src failed after 3 attempts — continuing without it"
done
retry 2 30 python src/data/precompute_hr.py || echo "   ⚠️  HR labelling failed — unknown HR is trained as unconditional"
ls data/*_processed.npz data/mitbih_forecasting.npz >/dev/null 2>&1 || { status data FAILED "no dataset could be prepared"; exit 1; }

# ── 4. Real-data preflight (≈15 min, while MIMIC downloads) ───────────────
step "4. Preflight on real data: encoder 1 epoch → DiT 20 steps → eval 64 samples"
PF="$RUN/preflight"; mkdir -p "$PF"; launcher "$NGPU"
if python src/training/train_contrastive.py --epochs 1 --batch_size 512 --output_dir "$PF" --no_wandb \
   && "${LAUNCH[@]}" src/training/train_dit.py --dataset all --model_size "$SMOKE_SIZE" --patch_size "$PATCH_SIZE" \
        --auto_batch --target_global_batch "$GLOBAL_BATCH" --epochs 1 --max_steps_per_epoch 40 --val_samples 512 \
        --warmup_steps 10 --output_dir "$PF/dit" --fe_path "$PF/feature_extractor_contrastive.pt" --resume none \
        --no_wandb --no_tensorboard --num_workers 2 \
   && python src/evaluation/evaluate_dit.py --checkpoint "$PF/dit/dit_ecg_best.pt" \
        --fe_path "$PF/feature_extractor_contrastive.pt" --output_dir "$PF/eval" --n_samples 64 --fm_steps 4 --sampler midpoint --guidance 2.0 --no_wandb
then status preflight OK "real-data path works end to end"; PREFLIGHT_OK=1
else status preflight FAILED "real-data path failed — the campaign continues, but check the log"; fi
rm -rf "$PF/dit"/*.pt
if [ "$MODE" = quick ]; then
    if [ "${PREFLIGHT_OK:-0}" = 1 ]; then
        step "✅ QUICK TEST PASSED — setup, GPU, download, processing, encoder, DiT and evaluation all work. Launch: bash launch.sh"; exit 0
    else step "❌ QUICK TEST: preflight failed — see the log above"; exit 1; fi
fi

# ── 5. Wait for MIMIC, then HR labels + verification ──────────────────────
if [ -n "$MIMIC_PID" ]; then
    step "5. Waiting for MIMIC-IV-ECG (limit ${MIMIC_TIMEOUT_H}h from start)"
    if wait "$MIMIC_PID"; then echo "   ✅ MIMIC ready"; else echo "   ⚠️  MIMIC failed or timed out — training without it (see logs/mimic_${TS}.log)"; fi
    tail -5 "logs/mimic_${TS}.log" | sed 's/^/   /'
    retry 2 30 python src/data/precompute_hr.py || true
fi
python verify_datasets.py >/dev/null 2>&1 && echo "   ✅ verify_datasets passed" || echo "   ⚠️  verify_datasets reported issues (non-fatal) — run python verify_datasets.py"
status data OK "$(ls data/*_processed.npz data/mitbih_forecasting.npz 2>/dev/null | xargs -n1 basename | tr '\n' ' ')"

# RAM check: each GPU process holds the full dataset (fp16)
DATA_GB=$(du -cb data/*_processed.npz data/mitbih_forecasting.npz 2>/dev/null | tail -1 | awk '{print $1/1e9}')
AVAIL_GB=$(awk '/MemAvailable/ {print $2/1048576}' /proc/meminfo)
DATA_FRACTION=$(python -c "a,d,n=$AVAIL_GB,$DATA_GB,$NGPU; need=d*n*1.6+16; print(f'{max(0.1,min(1.0,(a-16)/max(d*n*1.6,1e-6))):.2f}' if need>a else '1.00')")
DATA_FRACTION="${DATA_FRACTION:-1.00}"; [ -n "$DATA_FRACTION" ] || DATA_FRACTION=1.00
echo "   Data ${DATA_GB} GB × ${NGPU} processes vs ${AVAIL_GB} GB RAM available -> data fraction ${DATA_FRACTION}"

# The training budget starts NOW: download/processing time is unknown in advance and is not counted.
if [ "${CLOCK_AFTER_DATA:-1}" = 1 ]; then
    T_END=$(( $(now) + CAMPAIGN_SECS ))
    echo "   ⏱️  Data ready — the ${CAMPAIGN_HOURS} h training budget starts now (ends $(date -d "@$T_END" '+%a %d %b %H:%M'))"
fi

# ── 6. Identity encoder (fresh) ───────────────────────────────────────────
step "6. Identity encoder — fresh SupCon training"
status encoder running
ENC_DEADLINE=$(( $(now) + ENCODER_MAX_H * 3600 ))
for BS in 1024 512 256; do
    timeout $(( ENCODER_MAX_H + 1 ))h python src/training/train_contrastive.py --epochs "$ENCODER_EPOCHS" --batch_size "$BS" --lr 2e-3 \
        --val_split 0.1 --output_dir "$RUN" --deadline "$ENC_DEADLINE" --wandb_run "encoder-${TS}" "${WB[@]}" \
        && [ -f "$FE" ] && break
    echo "   ⚠️  encoder failed with batch $BS — retrying smaller"; sleep 30
done
if [ -f "$FE" ]; then
    status encoder OK "batch $BS"; ID_ARGS=(--fe_path "$FE")
else
    status encoder FAILED "DiT models will train WITHOUT identity conditioning"; ID_ARGS=(--no_identity_loss)
fi
report

# ── 7. DiT models (fresh), time-shared ────────────────────────────────────
# Shares ~ training FLOPs per epoch (B : L : XL ≈ 0.66 : 1.14 : 1.67), so every size gets a
# similar number of epochs. Unused time (early stop / failure) rolls over to the next model.
share() { case "$1" in S) echo 0.10;; B) echo 0.66;; L) echo 1.14;; XL) echo 1.67;; *) echo 1.0;; esac; }
EVAL_RESERVE=2700    # 45 min per model for evaluation + report
REMAINING_MODELS="$MODELS"

train_model() {
    local size=$1 out="$RUN/dit_$1" deadline=$2 attempt=0 maxmicro=128 workers=4 frac=$DATA_FRACTION ng rc alog
    mkdir -p "$out"
    while [ $attempt -lt 8 ]; do
        attempt=$((attempt + 1))
        [ -f "$out/DONE.json" ] && return 0
        if [ "$(now)" -gt $(( deadline - 900 )) ]; then echo "   ⏰ no time left for DiT-$size"; break; fi
        ng=$(gpu_count); [ "$ng" -ge 1 ] || ng=1; [ "$ng" -gt "$NGPU" ] && ng=$NGPU
        launcher "$ng"; alog="$out/attempt_${attempt}.log"
        echo "   ▶ DiT-$size attempt $attempt: $ng GPU, max micro $maxmicro, workers $workers, data $frac, deadline $(date -d "@$deadline" '+%a %H:%M')"
        "${LAUNCH[@]}" src/training/train_dit.py --dataset all --model_size "$size" --patch_size "$PATCH_SIZE" \
            --auto_batch --max_micro_batch "$maxmicro" --target_global_batch "$GLOBAL_BATCH" \
            --epochs 1000 --lr 1e-4 --warmup_steps 5000 --ema_decay 0.9999 --patience 60 --val_split 0.1 \
            --val_samples 16384 --save_every 10 --keep_checkpoints 3 --deadline "$deadline" \
            --t_sampling logit_normal --hr_loss_weight 0.5 --soft_dtw_weight 0.0 --guidance_scale 2.0 \
            --num_workers "$workers" --data_fraction "$frac" --resume auto --output_dir "$out" \
            --wandb_run "DiT-${size}-p${PATCH_SIZE}-${TS}" "${ID_ARGS[@]}" "${WB[@]}" > "$alog" 2>&1 &
        local pid=$!
        tail -n +1 -f --pid="$pid" "$alog" &      # mirror into the main log
        # Watchdog: a process that prints nothing for WATCHDOG_MIN minutes is hung -> kill, resume.
        while kill -0 "$pid" 2>/dev/null; do
            sleep 60
            local age=$(( $(now) - $(stat -c %Y "$alog" 2>/dev/null || now) ))
            if [ "$age" -gt $(( ${WATCHDOG_MIN:-180} * 60 )) ]; then
                echo "   🐕 watchdog: no output for $((age / 60)) min — killing hung training (will resume)"
                kill -TERM "$pid" 2>/dev/null; sleep 60; kill -KILL "$pid" 2>/dev/null
                pkill -KILL -f "src/training/train_dit.py.*--output_dir $out" 2>/dev/null
            fi
            if [ "$(now)" -gt $(( deadline + 3600 )) ]; then
                echo "   ⏰ watchdog: 1 h past the deadline — stopping DiT-$size"
                kill -TERM "$pid" 2>/dev/null; sleep 60; kill -KILL "$pid" 2>/dev/null
            fi
        done
        wait "$pid"; rc=$?
        sleep 2
        [ -f "$out/DONE.json" ] && return 0
        echo "   ⚠️  DiT-$size attempt $attempt exited ($rc) — diagnosing"
        if [ -f "$out/.oom" ] || grep -qE 'OutOfMemoryError|CUDA out of memory' "$alog"; then
            local used; used=$(cat "$out/.oom" 2>/dev/null || echo "$maxmicro"); rm -f "$out/.oom"
            maxmicro=$(( used / 2 )); [ "$maxmicro" -ge 1 ] || maxmicro=1
            echo "     -> GPU OOM: max micro batch $maxmicro (global batch unchanged via accumulation)"
        elif grep -qE 'Bus error|shared memory|DataLoader worker .*(killed|exited unexpectedly)' "$alog"; then
            workers=0; echo "     -> DataLoader/shared-memory problem: num_workers 0"
        elif grep -qE 'exitcode *: *-9|Killed|MemoryError|SIGKILL' "$alog"; then
            frac=$(python -c "print(f'{max(0.1, $frac * 0.6):.2f}')"); workers=0
            echo "     -> host RAM exhausted: data fraction $frac"
        elif grep -qE 'non-finite steps' "$alog"; then
            echo "     -> numerical instability: resuming from the last good checkpoint"
        else
            [ $attempt -ge 2 ] && workers=0
            echo "     -> unknown error: resuming from last checkpoint (workers $workers)"
        fi
        sleep 60
    done
    [ -f "$out/dit_ecg_last.pt" ]   # partial training still counts (evaluated below)
}

for SIZE in $MODELS; do
    tot=0; for m in $REMAINING_MODELS; do tot=$(python -c "print($tot + $(share "$m"))"); done
    n_left=$(echo "$REMAINING_MODELS" | wc -w)
    avail=$(( T_END - $(now) - n_left * EVAL_RESERVE ))
    win=$(python -c "print(int(max(0, $avail) * $(share "$SIZE") / $tot))")
    DEADLINE=$(( $(now) + win ))
    step "7. DiT-ECG-$SIZE (patch $PATCH_SIZE) — training window $(hms "$win")"
    status "dit_$SIZE" running "window $(hms "$win")"
    if train_model "$SIZE" "$DEADLINE"; then
        status "dit_$SIZE" trained "$(cat "$RUN/dit_$SIZE/DONE.json" 2>/dev/null | tr -d '\n ' | cut -c1-160)"
    else
        status "dit_$SIZE" FAILED "no checkpoint — see $RUN/dit_$SIZE/attempt_*.log"
    fi
    REMAINING_MODELS=$(echo "$REMAINING_MODELS" | sed "s/\b$SIZE\b//")

    CK="$RUN/dit_$SIZE/dit_ecg_best.pt"; [ -f "$CK" ] || CK="$RUN/dit_$SIZE/dit_ecg_last.pt"
    if [ -f "$CK" ] && [ -f "$FE" ]; then
        step "8. Evaluate DiT-ECG-$SIZE ($EVAL_SAMPLES held-out patients)"
        mkdir -p "$OUT/$SIZE"
        if retry 2 60 timeout 2h python src/evaluation/evaluate_dit.py --checkpoint "$CK" --fe_path "$FE" \
                --output_dir "$OUT/$SIZE" --n_samples "$EVAL_SAMPLES" --guidance 2.0 --sampler midpoint --fm_steps 20 "${WB[@]}"; then
            status "eval_$SIZE" OK
        else status "eval_$SIZE" FAILED "re-run: python src/evaluation/evaluate_dit.py --checkpoint $CK --fe_path $FE"; fi
        mv -f "$OUT/$SIZE/generated_samples.npz" "$RUN/dit_$SIZE/" 2>/dev/null || true   # large: keep out of git
    fi
    cp "$RUN/dit_$SIZE/train_config.json" "$RUN/dit_$SIZE/DONE.json" "$OUT/$SIZE/" 2>/dev/null || true
    report; commit_results "DiT-$SIZE done"
done

# ── 9. Final report ────────────────────────────────────────────────────────
step "9. Final report"
status campaign finished "$(hms $(( $(now) - T_START ))) total"
cp "$RUN/status.json" "$OUT/status.json" 2>/dev/null || true
python scripts/make_report.py "$RUN" "$OUT" "$LOG" || true
commit_results "final report"
step "✅ CAMPAIGN COMPLETE — report: $OUT/REPORT.md — checkpoints: $RUN/"
