#!/bin/bash
# ============================================================
# CardioEquation V2: Full Training Pipeline — Final Run
# ============================================================
# Run this script on the GPU server after cloning the repo.
#
# Final-run changes (details: docs/final_run_changes.md):
# - Data v2: 500 Hz PTB-XL, lead II everywhere, real 5 s context -> 5 s
#   future pairs (no more context == future), patient-disjoint split
# - HR labels describe the FUTURE segment (validated vs MIT-BIH annotations)
# - Identity cross-attention can actually learn (was dead at init)
# - Target-lag HR loss, logit-normal timesteps, per-sample loss weighting
# - SupCon identity encoder trained with patient ids
# - Auto-resume from <output_dir>/dit_ecg_last.pt after a crash
#
# ALWAYS run `./run_training.sh pilot` first and check the pilot criteria
# printed at the end before launching the long run.
#
# Usage:
#   chmod +x run_training.sh
#   ./run_training.sh              # Full pipeline (data + contrastive + DiT + eval)
#   ./run_training.sh pilot        # Full pipeline but DiT for 25 epochs only
#   ./run_training.sh smoke        # Quick smoke test (synthetic, 2 epochs)
#   ./run_training.sh contrastive  # Only contrastive pre-training
#   ./run_training.sh dit          # Only DiT training (resumes automatically)
#   ./run_training.sh validate     # Only evaluation
# ============================================================

set -e

SMOKE_MODE=false
PILOT_MODE=false
RUN_DATA=true
RUN_CONTRASTIVE=true
RUN_DIT=true
RUN_VALIDATION=true

case "$1" in
    smoke)       echo "🔥 SMOKE TEST MODE"; SMOKE_MODE=true ;;
    pilot)       echo "🧪 PILOT MODE (DiT 25 epochs on real data)"; PILOT_MODE=true ;;
    contrastive) RUN_DIT=false; RUN_VALIDATION=false; echo "🔬 Contrastive pre-training only" ;;
    dit)         RUN_DATA=false; RUN_CONTRASTIVE=false; RUN_VALIDATION=false; echo "🚀 DiT training only" ;;
    validate)    RUN_DATA=false; RUN_CONTRASTIVE=false; RUN_DIT=false; echo "🏥 Evaluation only" ;;
esac

if [ "$PILOT_MODE" = true ]; then
    DIT_EPOCHS=25; DIT_OUT=checkpoints/pilot; RUN_NAME="Final-pilot"
else
    DIT_EPOCHS=750; DIT_OUT=checkpoints; RUN_NAME="Final-CFM-CrossAttn"
fi

echo "============================================================"
echo "  CardioEquation V2: Training Pipeline — Final Run"
echo "  Rectified flow + cross-attention identity + HR conditioning"
echo "============================================================"

# ── 0. Virtual Environment ───────────────────────────────
VENV_DIR="venv_v2"
if [ ! -d "$VENV_DIR" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv "$VENV_DIR"
fi
source "$VENV_DIR/bin/activate"
echo "   Python: $(python --version) ($(which python))"
pip install --upgrade pip -q
echo "📦 Installing PyTorch (CUDA 12.1)..."
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121 -q 2>/dev/null || \
pip install torch torchvision -q
echo "📦 Installing project dependencies..."
pip install -r requirements_pytorch.txt -q

# ── Weights & Biases (never hard-code the key) ───────────
if [ -n "$WANDB_API_KEY" ]; then
    python -c "import wandb, os; wandb.login(key=os.environ['WANDB_API_KEY'])" 2>/dev/null \
        && echo "   ✅ W&B authenticated" || echo "   ⚠️  W&B login failed"
else
    echo "   ℹ️  WANDB_API_KEY not set — using existing ~/.netrc login if any"
fi

# ── 1. GPU Check ─────────────────────────────────────────
python -c "
import torch
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f'   ✅ GPU: {p.name} ({p.total_memory/1e9:.1f} GB), BF16: {torch.cuda.is_bf16_supported()}, CUDA {torch.version.cuda}')
else:
    print('   ⚠️  No GPU detected! Training will be very slow.')
"

mkdir -p checkpoints data outputs/clinical_validation_final "$DIT_OUT"

# ── 2. Data: download, process (v2), HR labels ───────────
if [ "$SMOKE_MODE" = false ] && [ "$RUN_DATA" = true ]; then
    echo ""
    echo "============================================================"
    echo "📥 Step 1: Datasets"
    echo "============================================================"
    # Each download skips work already done (per-record / per-folder checks).
    # Do NOT gate on the processed .npz existing: old (v1) files exist on the
    # cluster, but v2 needs PTB-XL records500, which v1 never downloaded.
    python download_all_datasets.py --mitbih
    python download_all_datasets.py --ptbxl      # records500, ~2.6 GB
    python download_all_datasets.py --chapman

    echo "⚙️  Processing (re-processes any file that is not format v2)..."
    python download_all_datasets.py --process

    echo "❤️  HR labels for the FUTURE segment..."
    python src/data/precompute_hr.py

    echo "🔍 Verifying datasets..."
    python verify_datasets.py || echo "⚠️  Verification reported problems — read the output above."
fi

# ── 3. Model sanity check ────────────────────────────────
echo ""
echo "🧪 Model sanity check..."
python -c "
import sys, torch
sys.path.insert(0, '.')
from src.models.dit_ecg import dit_ecg_b
from src.models.feature_extractor_pt import FeatureExtractorPT
model = dit_ecg_b()
out = model(torch.randn(2, 1, 2500), torch.rand(2), torch.randn(2, 512), hr_bpm=torch.tensor([72.0, -1.0]))
assert out.shape == (2, 1, 2500), out.shape
out.pow(2).mean().backward()
g = sum(b.id_cross_attn.gate.grad.abs().sum().item() for b in model.blocks)
assert g > 0, 'identity cross-attention gate receives no gradient'
assert FeatureExtractorPT()(torch.randn(2, 1, 2500)).shape == (2, 512)
print(f'   ✅ DiT-ECG-B {sum(p.numel() for p in model.parameters())/1e6:.1f}M params; identity pathway receives gradient')
"

# ── 4. Contrastive pre-training (Stage 0) ────────────────
if [ "$RUN_CONTRASTIVE" = true ] && [ "$SMOKE_MODE" = false ]; then
    echo ""
    echo "============================================================"
    echo "🔬 Step 2: Supervised contrastive pre-training"
    echo "============================================================"
    python src/training/train_contrastive.py \
        --epochs 200 \
        --batch_size 256 \
        --lr 1e-3 \
        --val_split 0.1 \
        --output_dir checkpoints
fi

# ── 5. DiT training ──────────────────────────────────────
if [ "$RUN_DIT" = true ]; then
    echo ""
    echo "============================================================"
    echo "🚀 Step 3: DiT-ECG training ($DIT_EPOCHS epochs → $DIT_OUT)"
    echo "============================================================"
    if [ "$SMOKE_MODE" = true ]; then
        python src/training/train_dit.py \
            --epochs 2 --batch_size 4 --accum_steps 1 --model_size B \
            --dataset synthetic --output_dir checkpoints/smoke --save_every 1 \
            --warmup_steps 10 --max_steps_per_epoch 10 --resume none --no_wandb
    else
        # --resume auto continues from $DIT_OUT/dit_ecg_last.pt after a crash
        python src/training/train_dit.py \
            --epochs $DIT_EPOCHS \
            --batch_size 32 \
            --accum_steps 8 \
            --model_size B \
            --dataset all \
            --output_dir "$DIT_OUT" \
            --fe_path checkpoints/feature_extractor_contrastive.pt \
            --save_every 10 \
            --lr 5e-5 \
            --warmup_steps 3000 \
            --patience 60 \
            --val_split 0.1 \
            --t_sampling logit_normal \
            --hr_loss_weight 0.5 \
            --soft_dtw_weight 0.0 \
            --guidance_scale 2.0 \
            --resume auto \
            --wandb_run "$RUN_NAME"
    fi
fi

# ── 6. Evaluation (held-out patients) ────────────────────
if [ "$RUN_VALIDATION" = true ] && [ "$SMOKE_MODE" = false ]; then
    echo ""
    echo "============================================================"
    echo "🏥 Step 4: Evaluation on held-out patients"
    echo "============================================================"
    set +e
    python src/evaluation/evaluate_dit.py \
        --checkpoint "$DIT_OUT/dit_ecg_best.pt" \
        --fe_path checkpoints/feature_extractor_contrastive.pt \
        --output_dir outputs/clinical_validation_final \
        --n_samples 1000 \
        --guidance 2.0
    VALIDATION_EXIT=$?
    set -e
    [ $VALIDATION_EXIT -ne 0 ] && echo "   ⚠️  Evaluation failed — re-run with: ./run_training.sh validate"

    if [ "$PILOT_MODE" = true ]; then
        echo ""
        echo "🧪 PILOT CHECKS — all should hold before the long run:"
        echo "   1. 'id-gate |mean|' in the epoch lines grows clearly above 0"
        echo "   2. Val(EMA) flow loss decreases steadily; no NaNs"
        echo "   3. HR_corr_target_vs_generated > 0 and rising; HR_MAE_per_sample falling"
        echo "   4. ReID_top1 above ReID_chance"
        echo "   5. Epoch time × 750 fits your GPU budget (otherwise lower --epochs)"
    fi
fi

# ── 7. Commit results ────────────────────────────────────
if [ "$SMOKE_MODE" = false ]; then
    TIMESTAMP=$(date '+%Y-%m-%d %H:%M:%S')
    {
        echo "CardioEquation Final Run ($([ "$PILOT_MODE" = true ] && echo pilot || echo full))"
        echo "Timestamp: $TIMESTAMP"
        echo "GPU: $(python -c 'import torch; print(torch.cuda.get_device_name(0))' 2>/dev/null || echo N/A)"
        echo ""; ls -lh "$DIT_OUT" 2>/dev/null
    } > checkpoints/training_log.txt

    set +e
    git add checkpoints/training_log.txt "$DIT_OUT/train_config.json" \
        outputs/clinical_validation_final/clinical_results.json 2>/dev/null
    git commit -m "Final run results ($TIMESTAMP)" && git push origin main \
        || echo "   ℹ️  Nothing committed/pushed — push manually if needed."
    set -e
fi

echo ""
echo "============================================================"
echo "  ✅ Pipeline complete"
echo "  Checkpoints: $DIT_OUT/   Evaluation: outputs/clinical_validation_final/"
echo "============================================================"
