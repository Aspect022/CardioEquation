#!/usr/bin/env bash
# ============================================================================
#  CardioEquation — ONE command, start to finish
# ============================================================================
#  git clone https://github.com/Aspect022/CardioEquation.git && cd CardioEquation
#  cp .env.example .env    # put your WANDB_API_KEY in it (optional but recommended)
#  bash run_all.sh         # full run: setup → data → tests → encoder → DiT → eval → report → commit
#
#  Modes:
#    bash run_all.sh            full run (default)
#    bash run_all.sh pilot      same pipeline, DiT for 25 epochs (checkpoints/pilot)
#    bash run_all.sh smoke      setup + tests + tiny synthetic DDP run (minutes, no downloads)
#
#  Every step is idempotent / resumable: re-running the same command after a
#  crash skips finished downloads, keeps processed data, and resumes DiT
#  training from <out>/dit_ecg_last.pt (same W&B run).
#
#  Overridable settings (export before running, or put them in .env):
#    NGPU=auto            GPUs to use (default: all visible)
#    MODEL_SIZE=L         S | B | L | XL
#    PATCH_SIZE=5         samples per token (5 → 500 tokens; 10 → 250)
#    GLOBAL_BATCH=1024    effective batch (micro × accum × GPUs)
#    MICRO_BATCH=32       per-GPU micro batch
#    DIT_EPOCHS=500       upper bound (early stopping, patience 60)
#    DIT_LR=1e-4
#    USE_MIMIC=1          include MIMIC-IV-ECG (~800k ECGs; 34 GB download, ~90 GB extracted)
#    CONTRASTIVE_EPOCHS=100
#    EVAL_SAMPLES=2000
#    GIT_PUSH=0           1 = also `git push` the results commit
# ============================================================================
set -Eeuo pipefail
cd "$(dirname "$(readlink -f "$0")")"
ROOT="$(pwd)"

MODE="${1:-full}"
case "$MODE" in full|pilot|smoke) ;; *) echo "Usage: bash run_all.sh [full|pilot|smoke]"; exit 2 ;; esac

mkdir -p logs
TS="$(date '+%Y%m%d_%H%M%S')"
LOG="logs/run_${MODE}_${TS}.log"
exec > >(tee -a "$LOG") 2>&1
START_EPOCH_S=$(date +%s)
trap 'echo ""; echo "❌ FAILED at line $LINENO (exit $?). Full log: $LOG"; echo "   Re-run the same command to resume."' ERR

step() { echo ""; echo "============================================================"; echo "  $*"; echo "============================================================"; }

# ── .env (W&B key etc.; never committed) ───────────────────────────────────
if [ -f .env ]; then
    set -a; # shellcheck disable=SC1091
    source .env; set +a
fi

NGPU="${NGPU:-auto}"
MODEL_SIZE="${MODEL_SIZE:-L}"
PATCH_SIZE="${PATCH_SIZE:-5}"
GLOBAL_BATCH="${GLOBAL_BATCH:-1024}"
MICRO_BATCH="${MICRO_BATCH:-32}"
DIT_EPOCHS="${DIT_EPOCHS:-500}"
DIT_LR="${DIT_LR:-1e-4}"
USE_MIMIC="${USE_MIMIC:-1}"
CONTRASTIVE_EPOCHS="${CONTRASTIVE_EPOCHS:-100}"
EVAL_SAMPLES="${EVAL_SAMPLES:-2000}"
GIT_PUSH="${GIT_PUSH:-0}"
export WANDB_PROJECT="${WANDB_PROJECT:-CardioEquation}"
export WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-${MODE}-${MODEL_SIZE}-p${PATCH_SIZE}-${TS}}"

if [ "$MODE" = pilot ]; then DIT_EPOCHS=25; DIT_OUT=checkpoints/pilot; RUN_NAME="pilot-DiT-${MODEL_SIZE}-p${PATCH_SIZE}"
else DIT_OUT=checkpoints/final; RUN_NAME="final-DiT-${MODEL_SIZE}-p${PATCH_SIZE}"; fi
EVAL_OUT="outputs/eval_${MODE}"

step "CardioEquation — mode: $MODE — log: $LOG"
echo "   host: $(hostname)   commit: $(git rev-parse --short HEAD 2>/dev/null || echo n/a)"

# ── 0. System checks ───────────────────────────────────────────────────────
step "0. System checks"
PY=""
for c in python3.12 python3.11 python3.13 python3.10 python3; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then PY="$c"; break; fi
done
[ -n "$PY" ] || { echo "❌ Python >= 3.10 not found"; exit 1; }
echo "   Python: $($PY --version) ($PY)"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader | sed 's/^/   GPU /'
    DRIVER_CUDA="$(nvidia-smi | grep -oE 'CUDA Version: [0-9]+\.[0-9]+' | grep -oE '[0-9]+\.[0-9]+' || true)"
    VISIBLE_GPUS="$(nvidia-smi -L | wc -l)"
else
    echo "   ⚠️  nvidia-smi not found — running on CPU (only sensible for smoke mode)"
    DRIVER_CUDA=""; VISIBLE_GPUS=0
fi
[ "$NGPU" = auto ] && NGPU="$VISIBLE_GPUS"
[ "$NGPU" -ge 1 ] 2>/dev/null || NGPU=1
FREE_GB=$(df -Pk . | awk 'NR==2 {print int($4/1024/1024)}')
echo "   Free disk: ${FREE_GB} GB   GPUs used: ${NGPU}"
if [ "$MODE" != smoke ] && [ "$USE_MIMIC" = 1 ] && [ "$FREE_GB" -lt 200 ] && [ ! -f data/mimic_iv_ecg_processed.npz ]; then
    echo "   ⚠️  MIMIC-IV-ECG needs ~170 GB while processing (zip + extracted + npz). Free: ${FREE_GB} GB."
    echo "      Free space, or run with USE_MIMIC=0."
    exit 1
fi

# ── 1. Virtual environment + dependencies ─────────────────────────────────
step "1. Python environment (venv_v2)"
if [ ! -x venv_v2/bin/python ]; then
    "$PY" -m venv venv_v2 || { echo "❌ venv failed — on Debian/Ubuntu: sudo apt install ${PY}-venv"; exit 1; }
fi
# shellcheck disable=SC1091
source venv_v2/bin/activate
python -m pip install --upgrade pip wheel -q

TORCH_IDX=""
if [ -n "$DRIVER_CUDA" ]; then
    awk_ge() { awk -v a="$1" -v b="$2" 'BEGIN{exit !(a>=b)}'; }
    if   awk_ge "$DRIVER_CUDA" 12.8; then TORCH_IDX=cu128
    elif awk_ge "$DRIVER_CUDA" 12.6; then TORCH_IDX=cu126
    elif awk_ge "$DRIVER_CUDA" 12.4; then TORCH_IDX=cu124
    elif awk_ge "$DRIVER_CUDA" 12.1; then TORCH_IDX=cu121
    else TORCH_IDX=cu118; fi
fi
if ! python -c "import torch, sys; sys.exit(0 if (torch.cuda.is_available() or '$TORCH_IDX' == '') else 1)" 2>/dev/null; then
    if [ -n "$TORCH_IDX" ]; then
        echo "   Installing torch for driver CUDA $DRIVER_CUDA ($TORCH_IDX)"
        pip install -q --upgrade --force-reinstall torch --index-url "https://download.pytorch.org/whl/$TORCH_IDX"
    else
        pip install -q torch
    fi
fi
pip install -q -r requirements_pytorch.txt
python - <<'PY'
import torch
print(f"   torch {torch.__version__} | CUDA available: {torch.cuda.is_available()} | "
      f"GPUs: {torch.cuda.device_count()} | bf16: {torch.cuda.is_available() and torch.cuda.is_bf16_supported()}")
PY

# ── 2. Weights & Biases ────────────────────────────────────────────────────
step "2. Weights & Biases"
WANDB_FLAG=""
if [ -n "${WANDB_API_KEY:-}" ]; then
    if python -c "import os, wandb; wandb.login(key=os.environ['WANDB_API_KEY'], relogin=True)" >/dev/null 2>&1; then
        echo "   ✅ W&B authenticated (project: $WANDB_PROJECT${WANDB_ENTITY:+, entity: $WANDB_ENTITY}, group: $WANDB_RUN_GROUP)"
    else
        echo "   ⚠️  W&B login failed — check WANDB_API_KEY. Continuing with W&B disabled."; WANDB_FLAG="--no_wandb"
    fi
elif python -c "import wandb, sys; sys.exit(0 if wandb.api.api_key else 1)" >/dev/null 2>&1; then
    echo "   ✅ Using existing W&B login (~/.netrc)"
else
    echo "   ℹ️  No WANDB_API_KEY (.env) and no saved login — W&B disabled; TensorBoard logs still written."
    WANDB_FLAG="--no_wandb"
    export WANDB_MODE=disabled
fi

# ── 3. Tests (CPU regression tests + model sanity) ────────────────────────
step "3. Regression tests"
python src/tests/test_final_run.py

# ── 4. Smoke: tiny synthetic run through the real multi-GPU code path ─────
step "4. Smoke run (synthetic data, ${NGPU} GPU(s), DDP path)"
rm -rf checkpoints/smoke
LAUNCH=(python)
[ "$NGPU" -gt 1 ] && LAUNCH=(torchrun --standalone --nproc_per_node="$NGPU")
"${LAUNCH[@]}" src/training/train_dit.py --dataset synthetic --synthetic_samples 512 \
    --epochs 2 --batch_size 4 --accum_steps 2 --model_size "$MODEL_SIZE" --patch_size "$PATCH_SIZE" \
    --output_dir checkpoints/smoke --save_every 1 --warmup_steps 5 --max_steps_per_epoch 8 \
    --resume none --no_wandb --no_tensorboard --num_workers 0
test -f checkpoints/smoke/dit_ecg_best.pt
echo "   ✅ Smoke run OK"
if [ "$MODE" = smoke ]; then
    step "✅ Smoke mode finished in $(( ($(date +%s) - START_EPOCH_S) / 60 )) min — log: $LOG"
    exit 0
fi

# ── 5. Data ────────────────────────────────────────────────────────────────
step "5. Datasets (download → filter → 5 s/5 s pairs → HR labels → verify)"
DATA_ARGS=()
[ "$USE_MIMIC" = 1 ] || DATA_ARGS+=(--no_mimic)
python download_all_datasets.py "${DATA_ARGS[@]}"
python src/data/precompute_hr.py
python verify_datasets.py || echo "   ⚠️  verify_datasets reported problems — see above (continuing)."

# ── 6. Identity encoder (supervised contrastive) ──────────────────────────
step "6. Identity encoder (SupCon, held-out patient Re-ID)"
FE=checkpoints/feature_extractor_contrastive.pt
if [ -f "$FE" ] && [ -f checkpoints/.contrastive_done ]; then
    echo "   ✅ $FE exists (delete checkpoints/.contrastive_done to retrain)"
else
    python src/training/train_contrastive.py --epochs "$CONTRASTIVE_EPOCHS" --batch_size 1024 --lr 2e-3 \
        --val_split 0.1 --output_dir checkpoints $WANDB_FLAG --wandb_run "contrastive-${WANDB_RUN_GROUP}"
    touch checkpoints/.contrastive_done
fi

# ── 7. DiT training ────────────────────────────────────────────────────────
ACCUM=$(( GLOBAL_BATCH / (MICRO_BATCH * NGPU) )); [ "$ACCUM" -ge 1 ] || ACCUM=1
step "7. DiT-ECG-${MODEL_SIZE} (patch ${PATCH_SIZE}) — ${NGPU} GPU × ${MICRO_BATCH} × accum ${ACCUM} = $((MICRO_BATCH*NGPU*ACCUM)) — ≤${DIT_EPOCHS} epochs → ${DIT_OUT}"
mkdir -p "$DIT_OUT"
"${LAUNCH[@]}" src/training/train_dit.py \
    --dataset all --model_size "$MODEL_SIZE" --patch_size "$PATCH_SIZE" \
    --epochs "$DIT_EPOCHS" --batch_size "$MICRO_BATCH" --accum_steps "$ACCUM" \
    --lr "$DIT_LR" --warmup_steps 5000 --ema_decay 0.9999 \
    --output_dir "$DIT_OUT" --fe_path "$FE" --save_every 10 \
    --patience 60 --val_split 0.1 --val_max_batches 400 \
    --t_sampling logit_normal --hr_loss_weight 0.5 --soft_dtw_weight 0.0 \
    --guidance_scale 2.0 --num_workers 6 --resume auto \
    --wandb_run "$RUN_NAME" $WANDB_FLAG

# ── 8. Evaluation (held-out patients) ─────────────────────────────────────
step "8. Evaluation on held-out patients (${EVAL_SAMPLES} samples)"
python src/evaluation/evaluate_dit.py --checkpoint "$DIT_OUT/dit_ecg_best.pt" --fe_path "$FE" \
    --output_dir "$EVAL_OUT" --n_samples "$EVAL_SAMPLES" --guidance 2.0 --sampler midpoint --fm_steps 20 $WANDB_FLAG

# ── 9. Report ──────────────────────────────────────────────────────────────
step "9. Report"
ELAPSED_MIN=$(( ($(date +%s) - START_EPOCH_S) / 60 ))
python - "$DIT_OUT" "$EVAL_OUT" "$MODE" "$ELAPSED_MIN" "$LOG" <<'PY'
import json, os, sys, time
dit_out, eval_out, mode, mins, log = sys.argv[1:6]
cfg = json.load(open(os.path.join(dit_out, 'train_config.json')))
res = json.load(open(os.path.join(eval_out, 'clinical_results.json')))
import torch
best = torch.load(os.path.join(dit_out, 'dit_ecg_best.pt'), map_location='cpu', weights_only=False)
keys = ['FFD_gen_vs_real', 'FFD_real_vs_real_baseline', 'MMD_gen_vs_real', 'MMD_real_vs_real_baseline',
        'ReID_top1', 'ReID_top5', 'ReID_real_ceiling_top1', 'ReID_chance',
        'HR_MAE_per_sample', 'HR_within_5bpm', 'HR_within_10bpm', 'HR_corr_target_vs_generated',
        'HR_gen_mean', 'HR_real_mean']
fmt = lambda v: f'{v:.4f}' if isinstance(v, float) else str(v)
split = cfg.get('split', {})
lines = [f'# CardioEquation — {mode} run report', '',
         f'- Finished: {time.strftime("%Y-%m-%d %H:%M:%S")} — wall time {mins} min — log `{log}`',
         f'- Model: DiT-ECG-{cfg["model_size"]}, patch {cfg.get("patch_size", 10)}, world size {cfg.get("world_size", 1)}, '
         f'global batch {cfg["batch_size"] * cfg["accum_steps"] * cfg.get("world_size", 1)}, lr {cfg["lr"]}',
         f'- Data: sources {split.get("sources")}, train {split.get("train_samples")} / val {split.get("val_samples")} samples, '
         f'{split.get("train_groups")} / {split.get("val_groups")} patients (patient-disjoint)',
         f'- Best epoch {best.get("epoch")} (step {best.get("global_step")}), best Val(EMA) loss {best.get("best_val_loss"):.5f}',
         f'- W&B group: `{os.environ.get("WANDB_RUN_GROUP")}`', '',
         '| Metric (held-out patients) | Value |', '|---|---|']
lines += [f'| {k} | {fmt(res.get(k))} |' for k in keys]
lines += ['', f'HR MAE by source: {res.get("HR_MAE_by_source")}']
out = os.path.join(eval_out, 'REPORT.md')
open(out, 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
print(f'\n📝 {out}')
PY

# ── 10. Commit results locally (small files only; never data/weights/.env) ─
step "10. Git commit (local)"
cp "$DIT_OUT/train_config.json" "$EVAL_OUT/train_config.json" 2>/dev/null || true
git add -f "$EVAL_OUT/REPORT.md" "$EVAL_OUT/clinical_results.json" "$EVAL_OUT/train_config.json" "$LOG" 2>/dev/null || true
if git -c user.name="${GIT_AUTHOR_NAME:-CardioEquation-runner}" -c user.email="${GIT_AUTHOR_EMAIL:-runner@localhost}" \
        commit -m "Results: ${MODE} run DiT-ECG-${MODEL_SIZE} p${PATCH_SIZE} (${TS})" >/dev/null 2>&1; then
    echo "   ✅ Committed locally: $(git log -1 --oneline)"
    if [ "$GIT_PUSH" = 1 ]; then git push || echo "   ⚠️  git push failed — push manually."; fi
else
    echo "   ℹ️  Nothing new to commit."
fi

step "✅ DONE (${MODE}) in ${ELAPSED_MIN} min — report: ${EVAL_OUT}/REPORT.md — checkpoints: ${DIT_OUT}/"
