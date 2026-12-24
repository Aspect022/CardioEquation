"""
DiT-ECG Training Script — Final Run
=====================================
Rectified-flow (conditional flow matching) training of DiT-ECG with identity
cross-attention and HR conditioning.

Fixes vs the Run 6 draft (see docs/final_run_changes.md for details):
  * Identity cross-attention can actually learn (model-side fix in dit_ecg.py).
  * Timestep/HR embeddings scaled so nearby values are distinguishable.
  * Target-lag HR loss (old estimator under-read high HR); hr_variance_loss
    removed (it never produced a gradient).
  * CFG dropout no longer overwrites the HR-loss target with 75 bpm; dropped
    samples use a learned null HR embedding (hr = -1).
  * Artifact augmentations (noise / wander / gain) applied to the CONTEXT only;
    the target is only time-warped, and its HR label is rescaled accordingly.
  * Patient-disjoint train/val split (shared with contrastive + evaluation).
  * Validation uses EMA weights and FIXED noise/timesteps (deterministic).
  * Full resume: LR scheduler, best-val, patience, RNG; dit_ecg_last.pt is
    written every epoch so a crash loses at most one epoch.
  * Logit-normal timestep sampling (SD3); per-sample loss weighting; fp32 losses.
  * No per-micro-batch .item() GPU syncs.
  * Multi-GPU: launch with `torchrun --nproc_per_node=N` (DDP). Each rank
    draws its own HR-balanced sample stream; validation is sharded and
    all-reduced, so every rank takes identical early-stopping decisions.
  * Model sizes S/B/L/XL and --patch_size (5 = 500 tokens, finer QRS detail).
  * W&B run id is stored in <output_dir>, so a resumed run continues the
    same W&B run instead of starting a new one.

Legacy DDPM mode is still available via --no_flow_matching.

Examples:
    python src/training/train_dit.py --dataset all                   # 1 GPU
    torchrun --nproc_per_node=8 src/training/train_dit.py --dataset all --model_size L --patch_size 5
"""

import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from src.models.dit_ecg import build_dit, MODEL_SIZES
from src.models.feature_extractor_pt import FeatureExtractorPT
from src.training.ema import EMAModel
from src.training.noise_scheduler import CosineNoiseScheduler
from src.training.flow_matching import FlowMatchingScheduler
from src.training.losses_v2 import combined_diffusion_loss, DifferentiableHRLoss
from src.data.ecg_sources import load_all, patient_split, fill_missing_hr

NULL_HR = -1.0  # HR value meaning "unconditional" (learned null embedding)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description='Train DiT-ECG (final run)')
    # ── Core ──
    p.add_argument('--epochs', type=int, default=750)
    p.add_argument('--batch_size', type=int, default=32, help='Micro batch size')
    p.add_argument('--accum_steps', type=int, default=8)
    p.add_argument('--lr', type=float, default=5e-5)
    p.add_argument('--warmup_steps', type=int, default=3000)
    p.add_argument('--ema_decay', type=float, default=0.9999)
    p.add_argument('--cfg_dropout', type=float, default=0.1)
    p.add_argument('--guidance_scale', type=float, default=2.0)
    p.add_argument('--grad_clip', type=float, default=1.0)
    p.add_argument('--model_size', type=str, default='B', choices=list(MODEL_SIZES))
    p.add_argument('--patch_size', type=int, default=10, help='Signal samples per token (must divide 2500)')
    # ── Data ──
    p.add_argument('--dataset', type=str, default='mitbih', choices=['mitbih', 'all', 'synthetic'],
                   help="'mitbih'/'all' = every available real source; 'synthetic' = smoke test")
    p.add_argument('--data_path', type=str, default='data/mitbih_forecasting.npz',
                   help='(kept for compatibility; sources are read from data/)')
    p.add_argument('--output_dir', type=str, default='checkpoints')
    p.add_argument('--fe_path', type=str, default=None,
                   help='Contrastive encoder weights (default: <output_dir>/feature_extractor_contrastive.pt)')
    p.add_argument('--save_every', type=int, default=10)
    p.add_argument('--no_identity_loss', action='store_true')
    p.add_argument('--use_identity_loss', action='store_true', default=True, help=argparse.SUPPRESS)
    p.add_argument('--resume', type=str, default='auto',
                   help="Checkpoint to resume from; 'auto' = <output_dir>/dit_ecg_last.pt if present; 'none' = fresh")
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--use_bf16', action='store_true', default=True)
    p.add_argument('--no_bf16', action='store_true')
    p.add_argument('--compile', action='store_true', help='torch.compile the DiT (try it in a pilot first)')
    p.add_argument('--synthetic_samples', type=int, default=500)
    p.add_argument('--max_steps_per_epoch', type=int, default=0, help='Debug: cap micro-batches per epoch')
    # ── Flow matching ──
    p.add_argument('--no_flow_matching', action='store_true')
    p.add_argument('--fm_num_steps', type=int, default=20)
    p.add_argument('--t_sampling', type=str, default='logit_normal', choices=['logit_normal', 'uniform'])
    # ── Loss weights ──
    p.add_argument('--hr_loss_weight', type=float, default=0.5)
    p.add_argument('--hr_warmup_steps', type=int, default=2000)
    p.add_argument('--hr_t_gate', type=float, default=0.2)
    p.add_argument('--soft_dtw_weight', type=float, default=0.0,
                   help='Soft-DTW divergence weight (0 = off; untested at scale, ablate before using)')
    p.add_argument('--soft_dtw_start_epoch', type=int, default=20)
    p.add_argument('--soft_dtw_warmup_epochs', type=int, default=100)
    p.add_argument('--soft_dtw_batch_prob', type=float, default=0.1)
    # ── Tracking ──
    p.add_argument('--wandb_project', type=str, default=os.environ.get('WANDB_PROJECT', 'CardioEquation'))
    p.add_argument('--wandb_entity', type=str, default=os.environ.get('WANDB_ENTITY') or None)
    p.add_argument('--wandb_run', type=str, default=None)
    p.add_argument('--no_wandb', action='store_true')
    p.add_argument('--no_tensorboard', action='store_true')
    # ── Validation / early stopping ──
    p.add_argument('--val_split', type=float, default=0.1, help='Fraction of PATIENTS held out')
    p.add_argument('--patience', type=int, default=60)
    p.add_argument('--val_max_batches', type=int, default=0, help='0 = full validation set')
    # ── Augmentation ──
    p.add_argument('--no_augment', action='store_true')
    # ── Unattended-run robustness ──
    p.add_argument('--deadline', type=float, default=0.0,
                   help='Unix time by which training must finish; epochs are fitted to it (0 = none)')
    p.add_argument('--auto_batch', action='store_true',
                   help='Probe the largest micro batch that fits GPU memory (incl. optimizer/EMA/DDP overhead)')
    p.add_argument('--max_micro_batch', type=int, default=128, help='Upper bound for --auto_batch')
    p.add_argument('--target_global_batch', type=int, default=0,
                   help='Keep this effective batch (micro x accum x GPUs); 0 = use --batch_size/--accum_steps')
    p.add_argument('--keep_checkpoints', type=int, default=3, help='Periodic (EMA-only) checkpoints kept')
    p.add_argument('--val_samples', type=int, default=0,
                   help='Validation samples per epoch across all GPUs (overrides --val_max_batches; 0 = off)')
    p.add_argument('--data_fraction', type=float, default=1.0,
                   help='Keep this fraction of PATIENTS (RAM fallback; deterministic)')
    p.add_argument('--max_nonfinite_steps', type=int, default=200,
                   help='Abort (for a supervised restart from the last checkpoint) after this many skipped steps')
    args = p.parse_args(argv)
    if args.no_bf16:
        args.use_bf16 = False
    assert 2500 % args.patch_size == 0, '--patch_size must divide 2500'
    args.use_identity_loss = not args.no_identity_loss
    return args


def get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps):
    """total_steps may be an int or a dict {'total': int} that can be changed later
    (used to re-fit the schedule to a wall-clock deadline)."""
    ref = total_steps if isinstance(total_steps, dict) else {'total': total_steps}

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, ref['total'] - warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ── Augmentation ──────────────────────────────────────────────────────────

class ECGDiTAugmenter:
    """
    * CONTEXT (conditioning input only): gain, sensor noise, baseline wander —
      makes the identity embedding robust to recording artifacts.
      These are NOT applied to the target: augmenting the generation target
      with artifacts teaches the generator to produce artifacts.
    * TARGET: per-sample time warp (×0.9–1.1) for HR diversity. The HR label
      is rescaled by the same factor (previously it was left unchanged,
      giving up to ±10% label noise). Samples outside the target window are
      read from the preceding context, which is contiguous in format-v2 data.
    """

    def __init__(self, p=0.5, warp_range=0.1):
        self.p = p
        self.warp_range = warp_range

    def context_aug(self, x):
        B, _, T = x.shape
        dev = x.device
        m = (torch.rand(B, 1, 1, device=dev) < self.p).float()
        x = x * (1 + m * (0.4 * torch.rand(B, 1, 1, device=dev) - 0.2))
        m = (torch.rand(B, 1, 1, device=dev) < self.p).float()
        x = x + m * 0.02 * torch.rand(B, 1, 1, device=dev) * torch.randn_like(x)
        m = (torch.rand(B, 1, 1, device=dev) < self.p).float()
        t_axis = torch.linspace(0, 2 * math.pi, T, device=dev).view(1, 1, T)
        freq = 0.1 + 0.3 * torch.rand(B, 1, 1, device=dev)
        phase = 2 * math.pi * torch.rand(B, 1, 1, device=dev)
        x = x + m * 0.05 * torch.sin(freq * t_axis + phase)
        return x

    def time_warp(self, context, future, hr):
        """Returns (warped_future, rescaled_hr). hr < 0 (unknown) is preserved."""
        B, _, T = future.shape
        dev = future.device
        apply = torch.rand(B, device=dev) < self.p
        s = 1.0 + (2 * torch.rand(B, device=dev) - 1) * self.warp_range
        s = torch.where(apply, s, torch.ones_like(s))
        full = torch.cat([context, future], dim=-1)[:, 0, :]  # (B, 2T), contiguous in v2 data
        i = torch.arange(T, device=dev, dtype=torch.float32)[None, :]
        # Anchor the END of the window: out[i] = full[T + (T-1) - ((T-1) - i) * s]
        pos = (T + (T - 1) - ((T - 1) - i) * s[:, None]).clamp(0, 2 * T - 1)
        lo = pos.floor().long().clamp(max=2 * T - 2)
        frac = pos - lo.float()
        warped = full.gather(1, lo) * (1 - frac) + full.gather(1, lo + 1) * frac
        warped = (warped - warped.mean(-1, keepdim=True)) / (warped.std(-1, keepdim=True) + 1e-6)
        hr_new = torch.where(hr > 0, hr * s, hr)
        return warped.unsqueeze(1), hr_new


# ── Data ──────────────────────────────────────────────────────────────────

def create_synthetic_arrays(num_samples=500, T=2500, fs=500, seed=0):
    """Contiguous 10 s synthetic ECG split into context/future (smoke tests)."""
    rng = np.random.default_rng(seed)
    t = np.arange(2 * T) / fs
    ctx, fut, hrs = [], [], []
    for _ in range(num_samples):
        hr = rng.uniform(50, 130)
        rr = 60.0 / hr
        sig = np.zeros(2 * T)
        beat = rng.uniform(0, rr)
        while beat < t[-1] + 0.5:
            sig += np.exp(-((t - beat) ** 2) / (2 * 0.010 ** 2))
            sig += 0.12 * np.exp(-((t - beat + 0.16) ** 2) / (2 * 0.025 ** 2))
            sig += 0.30 * np.exp(-((t - beat - 0.25) ** 2) / (2 * 0.045 ** 2))
            beat += rr * (1 + 0.02 * rng.standard_normal())
        sig += 0.02 * rng.standard_normal(2 * T)
        c, f = sig[:T], sig[T:]
        ctx.append((c - c.mean()) / c.std())
        fut.append((f - f.mean()) / f.std())
        hrs.append(hr)
    return (np.array(ctx, np.float32), np.array(fut, np.float32), np.array(hrs, np.float32))


def is_main():
    return not dist.is_initialized() or dist.get_rank() == 0


def build_datasets(args):
    if args.dataset == 'synthetic':
        print(f'📊 Synthetic dataset ({args.synthetic_samples} samples, smoke test)')
        ctx, fut, hr = create_synthetic_arrays(args.synthetic_samples)
        idx = np.random.default_rng(args.seed).permutation(len(ctx))
        n_val = max(1, int(len(ctx) * args.val_split))
        val_idx, train_idx = idx[:n_val], idx[n_val:]
        split_info = {'type': 'random (synthetic)'}
    else:
        print('📊 Loading real ECG sources')
        data = load_all(verbose=is_main())
        if args.data_fraction < 1.0:
            g = data['groups'].astype(np.int64)
            keep = ((g * 2654435761) % 10_000) < int(args.data_fraction * 10_000)
            for k in ('context', 'future', 'hr', 'groups', 'local_groups', 'source'):
                data[k] = data[k][keep]
            print(f'   ⚠️  RAM fallback: keeping {args.data_fraction:.0%} of patients -> {keep.sum():,} segments')
        ctx, fut = data['context'], data['future']
        hr = fill_missing_hr(data['hr'], default=NULL_HR)  # unknown HR -> unconditional
        train_idx, val_idx = patient_split(data, args.val_split)
        split_info = {
            'type': 'patient-disjoint (hash)',
            'val_frac': args.val_split,
            'train_groups': int(len(np.unique(data['groups'][train_idx]))),
            'val_groups': int(len(np.unique(data['groups'][val_idx]))),
            'sources': data['source_names'],
        }
        assert not (set(data['groups'][train_idx].tolist()) & set(data['groups'][val_idx].tolist())), \
            'patient leakage between train and val'

    full = torch.utils.data.TensorDataset(
        torch.from_numpy(ctx).unsqueeze(1),
        torch.from_numpy(fut).unsqueeze(1),
        torch.from_numpy(hr).float(),
    )
    train_ds = torch.utils.data.Subset(full, train_idx.tolist())
    val_ds = torch.utils.data.Subset(full, val_idx.tolist())
    print(f'   Train: {len(train_ds):,} | Val: {len(val_ds):,} ({split_info["type"]})')
    split_info['train_samples'], split_info['val_samples'] = len(train_ds), len(val_ds)
    return full, train_ds, val_ds, np.asarray(train_idx), split_info


# ── Checkpointing ─────────────────────────────────────────────────────────

class _nullctx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def atomic_save(obj, path):
    tmp = path + '.tmp'
    torch.save(obj, tmp)
    os.replace(tmp, path)


def safe_save(obj, path):
    """Atomic save that never raises (full disk, NFS hiccup): warn and keep training."""
    try:
        atomic_save(obj, path)
        return True
    except Exception as e:
        print(f'   ⚠️  Could not save {os.path.basename(path)}: {e}')
        try:
            os.remove(path + '.tmp')
        except OSError:
            pass
        return False


def prune_snapshots(out_dir, keep):
    import glob
    snaps = sorted(glob.glob(os.path.join(out_dir, 'dit_ecg_ema_epoch_*.pt')))
    for old in snaps[:-keep] if keep > 0 else snaps:
        try:
            os.remove(old)
        except OSError:
            pass


def gate_stats(model):
    gates = [b.id_cross_attn.gate.detach().abs().float() for b in model.blocks]
    g = torch.stack([x.reshape(()) for x in gates])
    return g.mean().item(), g.max().item()


# ── Loss computation (shared by train + val) ──────────────────────────────

def compute_loss(model, batch_tensors, fe, args, fm, ddpm, hr_loss_fn, hr_weight,
                 dtw_weight, train, generator=None):
    """
    Returns (loss, loss_dict). `batch_tensors` = (context, future, hr) already
    on device (and already augmented for training).
    """
    context, future, hr_true = batch_tensors
    B = future.shape[0]
    dev = future.device

    with torch.no_grad():
        identity = fe(context).float() if fe is not None else torch.zeros(B, 512, device=dev)

    # CFG dropout: separate conditioning HR from the HR-loss target.
    hr_cond = hr_true.clone()
    keep = torch.ones(B, dtype=torch.bool, device=dev)
    if train and args.cfg_dropout > 0:
        keep = torch.rand(B, device=dev) >= args.cfg_dropout
        identity = identity * keep[:, None].float()
        hr_cond = torch.where(keep, hr_cond, torch.full_like(hr_cond, NULL_HR))

    use_amp = args.use_bf16 and dev.type == 'cuda'
    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
        if fm is not None:
            t = fm.sample_t(B, dev, generator=generator)
            noise = torch.randn(future.shape, device=dev, generator=generator)
            x_t, target = fm.interpolate(future, noise, t)
            pred = model(x_t, t, identity, hr_bpm=hr_cond)
            x0_pred = fm.predict_x0(x_t, pred.float(), t)
            t_norm, alpha_bar = t, None
        else:
            if generator is not None:
                t_idx = torch.randint(0, ddpm.num_train_timesteps, (B,), device=dev, generator=generator)
                noise = torch.randn(future.shape, device=dev, generator=generator)
                ab = ddpm.alpha_bar_t.to(dev)[t_idx].view(-1, 1, 1)
                x_t = ab.sqrt() * future + (1 - ab).sqrt() * noise
            else:
                t_idx = ddpm.sample_timesteps(B, dev)
                x_t, noise = ddpm.q_sample(future, t_idx)
            t_norm = t_idx.float() / ddpm.num_train_timesteps
            pred = model(x_t, t_norm, identity, hr_bpm=hr_cond)
            ab = ddpm.alpha_bar_t.to(dev)[t_idx].view(-1, 1, 1)
            x0_pred = (x_t - (1 - ab).sqrt() * pred.float()) / ab.sqrt().clamp(min=1e-8)
            target, alpha_bar = noise, ab.view(-1)

    loss, ld = combined_diffusion_loss(
        target, pred, future, x0_pred,
        feature_extractor=fe if args.use_identity_loss else None,
        t_normalized=t_norm if alpha_bar is None else None,
        alpha_bar_t=alpha_bar,
        w_soft_dtw=dtw_weight,
        use_flow_matching=fm is not None,
        sample_mask=keep,
    )
    # HR loss only where the model was given the HR it is asked to produce.
    hr_target = torch.where(keep, hr_true, torch.full_like(hr_true, NULL_HR))
    hr_l, hr_est = hr_loss_fn(x0_pred, hr_target, t_norm, weight=hr_weight)
    loss = loss + hr_l
    ld['hr_loss'] = hr_l.detach()
    known = hr_true > 0
    if known.any():
        ld['hr_abs_err_all_t'] = (hr_est[known] - hr_true[known]).abs().mean()
        low_t = known & (t_norm < 0.2)
        if low_t.any():
            ld['hr_abs_err_low_t'] = (hr_est[low_t] - hr_true[low_t]).abs().mean()
    return loss, ld


# ── Training ──────────────────────────────────────────────────────────────

def safe_log(run, data, step):
    """W&B logging must never kill a multi-day run (network blips, quota, ...)."""
    if run is None:
        return
    try:
        run.log(data, step=step)
    except Exception as e:  # pragma: no cover
        print(f'   ⚠️  W&B log failed ({e}); continuing')


def agree_max(value, device, world):
    """Same float on every rank (max over ranks)."""
    if world == 1:
        return float(value)
    t = torch.tensor([float(value)], device=device, dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t.item())


def probe_micro_batch(model, fe, args, fm, ddpm, hr_loss_fn, device, extra_bytes, log=print):
    """Largest power-of-two micro batch whose measured peak memory (forward +
    backward with every loss term) plus the not-yet-allocated optimizer / EMA /
    DDP-bucket memory stays under 85% of the GPU."""
    total = torch.cuda.get_device_properties(device).total_memory
    cands, b = [], 1
    while b <= args.max_micro_batch:
        cands.append(b)
        b *= 2
    for bs in reversed(cands):
        try:
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            c = torch.randn(bs, 1, 2500, device=device)
            f = torch.randn(bs, 1, 2500, device=device)
            h = 50 + 70 * torch.rand(bs, device=device)
            loss, _ = compute_loss(model, (c, f, h), fe, args, fm, ddpm, hr_loss_fn, 0.5, 0.0, train=True)
            loss.backward()
            torch.cuda.synchronize(device)
            peak = torch.cuda.max_memory_allocated(device)
            ok = peak + extra_bytes < 0.85 * total
            log(f'   🔎 micro batch {bs:4d}: peak {peak / 1e9:6.1f} GB + overhead {extra_bytes / 1e9:.1f} GB '
                f'/ {total / 1e9:.0f} GB -> {"fits" if ok else "too big"}')
            del c, f, h, loss
            if ok:
                model.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                return bs
        except torch.cuda.OutOfMemoryError:
            log(f'   🔎 micro batch {bs:4d}: OOM')
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
    raise RuntimeError('Even micro batch 1 does not fit in GPU memory')


def setup_distributed():
    """Initialise DDP when launched by torchrun. Returns (rank, world_size, local_rank)."""
    if 'RANK' in os.environ and int(os.environ.get('WORLD_SIZE', '1')) > 1:
        local_rank = int(os.environ['LOCAL_RANK'])
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        from datetime import timedelta
        # A hung collective becomes an error after 30 min (the supervisor then restarts
        # from the last checkpoint) instead of blocking for days.
        dist.init_process_group(backend='nccl' if torch.cuda.is_available() else 'gloo',
                                timeout=timedelta(minutes=30))
        return dist.get_rank(), dist.get_world_size(), local_rank
    return 0, 1, 0


def init_wandb(args, use_fm, extra_config):
    """W&B on rank 0. The run id is stored in output_dir so a resumed run continues the same W&B run."""
    if args.no_wandb:
        return None
    try:
        import wandb
    except ImportError:
        print('   ⚠️  wandb not installed — continuing without W&B')
        return None
    id_file = os.path.join(args.output_dir, 'wandb_run_id.txt')
    run_id = None
    if args.resume != 'none' and os.path.exists(id_file):
        run_id = open(id_file).read().strip() or None
    try:
        run = wandb.init(project=args.wandb_project, entity=args.wandb_entity,
                         name=args.wandb_run or f'Final-{"CFM" if use_fm else "DDPM"}-DiT-{args.model_size}',
                         group=os.environ.get('WANDB_RUN_GROUP'), job_type='dit',
                         id=run_id, resume='allow' if run_id else None,
                         config=dict(vars(args), **extra_config))
        with open(id_file, 'w') as f:
            f.write(run.id)
        print(f'📊 W&B: {run.url}' + (' (resumed)' if run_id else ''))
        return run
    except Exception as e:
        print(f'   ⚠️  W&B init failed: {e} — continuing without W&B')
        return None


def train(args):
    rank, world, local_rank = setup_distributed()
    main = rank == 0
    if not main:  # keep logs readable: only rank 0 prints
        import builtins
        builtins.print = lambda *a, **k: None
    # Different stream per rank (augmentation, CFG dropout, timesteps), reproducible overall
    torch.manual_seed(args.seed + 1000 * rank)
    np.random.seed(args.seed + 1000 * rank)
    random.seed(args.seed + 1000 * rank)
    device = torch.device(f'cuda:{local_rank}' if torch.cuda.is_available() else 'cpu')
    use_fm = not args.no_flow_matching
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print(f'🖥️  GPU: {torch.cuda.get_device_name(local_rank)} '
              f'({torch.cuda.get_device_properties(local_rank).total_memory / 1e9:.1f} GB) x {world} process(es)')
    else:
        print('⚠️  No GPU detected — training will be very slow')
    os.makedirs(args.output_dir, exist_ok=True)

    # ── Tracking (rank 0 only) ──
    wandb_run, tb = None, None
    if main:
        wandb_run = init_wandb(args, use_fm, {'world_size': world,
                                              'global_batch': args.batch_size * args.accum_steps * world})
    if main and not args.no_tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter
            tb = SummaryWriter(log_dir=os.path.join(args.output_dir, 'runs'))
        except Exception as e:
            print(f'   ⚠️  TensorBoard init failed: {e}')

    # ── Models ──
    model = build_dit(args.model_size, patch_size=args.patch_size).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'🏗️  DiT-ECG-{args.model_size} (patch {args.patch_size}, {2500 // args.patch_size} tokens): '
          f'{n_params / 1e6:.1f}M params')
    if wandb_run:
        wandb_run.config.update({'n_params': n_params}, allow_val_change=True)

    fe = None
    if args.use_identity_loss:
        fe = FeatureExtractorPT().to(device)
        fe_path = args.fe_path or os.path.join(args.output_dir, 'feature_extractor_contrastive.pt')
        if os.path.exists(fe_path):
            fe.load_state_dict(torch.load(fe_path, map_location=device, weights_only=True))
            print(f'   📥 Contrastive encoder: {fe_path}')
        elif args.dataset != 'synthetic':
            raise FileNotFoundError(f'{fe_path} not found — run train_contrastive.py first '
                                    f'(a random encoder makes identity conditioning meaningless).')
        else:
            print('   ⚠️  Random encoder (synthetic smoke test only)')
        for p_ in fe.parameters():
            p_.requires_grad = False
        fe.eval()

    fm = FlowMatchingScheduler(t_sampling=args.t_sampling) if use_fm else None
    ddpm = None if use_fm else CosineNoiseScheduler(num_train_timesteps=1000)
    print(f'   Mode: {"rectified flow / CFM, t~" + args.t_sampling if use_fm else "DDPM (legacy)"}')

    hr_loss_fn = DifferentiableHRLoss(fs=500.0, t_gate=args.hr_t_gate).to(device)

    # ── Micro batch: measured, not guessed ──
    if args.auto_batch and device.type == 'cuda':
        n_bytes = sum(p_.numel() * p_.element_size() for p_ in model.parameters())
        extra = n_bytes * (2 + 1 + (1 if world > 1 else 0))  # AdamW m+v, EMA shadow, DDP buckets
        bs = probe_micro_batch(model, fe, args, fm, ddpm, hr_loss_fn, device, extra)
        bs = int(-agree_max(-bs, device, world))  # min over ranks
        args.batch_size = bs
        print(f'   ✅ Auto micro batch: {bs} per GPU')
    if args.target_global_batch:
        args.accum_steps = max(1, round(args.target_global_batch / (args.batch_size * world)))
    if args.val_samples:
        args.val_max_batches = max(1, math.ceil(args.val_samples / (args.batch_size * world)))
    print(f'   Effective batch: {args.batch_size} x {args.accum_steps} accum x {world} GPU = '
          f'{args.batch_size * args.accum_steps * world}')

    ema = EMAModel(model, decay=args.ema_decay, use_warmup=True)
    # `model` stays the raw module (EMA, checkpoints, validation);
    # `fwd_model` is what the training forward/backward goes through.
    fwd_model = model
    if world > 1:
        fwd_model = DDP(model, device_ids=[local_rank], output_device=local_rank)
    if args.compile:
        fwd_model = torch.compile(fwd_model)
    augmenter = None if args.no_augment else ECGDiTAugmenter(p=0.5)

    # ── Data ──
    full_ds, train_ds, val_ds, train_idx, split_info = build_datasets(args)
    all_hr = full_ds.tensors[2].numpy()
    train_hr = all_hr[train_idx]
    hr_bins = np.digitize(np.where(train_hr > 0, train_hr, 75.0), bins=[40, 55, 65, 75, 85, 100, 120, 160])
    bin_counts = np.bincount(hr_bins, minlength=9).clip(min=1)
    # With replacement, so each rank simply draws its own 1/world share of an epoch.
    sampler = torch.utils.data.WeightedRandomSampler(
        torch.as_tensor(1.0 / bin_counts[hr_bins], dtype=torch.double), len(hr_bins) // world,
        replacement=True, generator=torch.Generator().manual_seed(args.seed + 1000 * rank))
    print(f'   ❤️  HR-balanced sampling (bin counts: {bin_counts.tolist()})')
    loader_kw = dict(num_workers=args.num_workers, pin_memory=device.type == 'cuda',
                     persistent_workers=args.num_workers > 0)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler,
                                               drop_last=True, **loader_kw)
    # Validation is sharded over ranks (deterministic) and all-reduced.
    val_shard = torch.utils.data.Subset(val_ds, list(range(rank, len(val_ds), world)))
    val_loader = torch.utils.data.DataLoader(val_shard, batch_size=args.batch_size, shuffle=False,
                                             drop_last=False, **loader_kw)

    # ── Optimiser ──
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999),
                                  eps=1e-8, weight_decay=0.01)
    batches_per_epoch = len(train_loader)
    if args.max_steps_per_epoch:
        batches_per_epoch = min(batches_per_epoch, args.max_steps_per_epoch)
    steps_per_epoch = max(1, batches_per_epoch // args.accum_steps)
    total_steps = args.epochs * steps_per_epoch
    sched_ref = {'total': total_steps}
    lr_scheduler = get_cosine_schedule_with_warmup(optimizer, args.warmup_steps, sched_ref)
    print(f'   Batch {args.batch_size} x accum {args.accum_steps} x {world} GPU = '
          f'{args.batch_size * args.accum_steps * world} | '
          f'{steps_per_epoch} opt steps/epoch | {total_steps:,} total')

    # ── Resume ──
    start_epoch, global_step = 0, 0
    best_val, patience_counter = float('inf'), 0
    last_path = os.path.join(args.output_dir, 'dit_ecg_last.pt')
    resume_path = None
    if args.resume == 'auto':
        resume_path = last_path if os.path.exists(last_path) else None
    elif args.resume and args.resume != 'none':
        resume_path = args.resume
    if resume_path:
        ck = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ck['model'])
        optimizer.load_state_dict(ck['optimizer'])
        ema.load_state_dict(ck['ema'])
        if 'lr_scheduler' in ck:
            lr_scheduler.load_state_dict(ck['lr_scheduler'])
        else:  # old checkpoint: fast-forward the schedule
            for _ in range(ck.get('global_step', 0)):
                lr_scheduler.step()
        start_epoch = ck.get('epoch', 0)
        # Keep the deadline-fitted epoch plan (and so the cosine LR curve) across restarts;
        # otherwise the first epoch after a crash would run on the --epochs 1000 schedule.
        planned = (ck.get('args') or {}).get('epochs')
        if args.deadline and planned and start_epoch < planned < args.epochs:
            args.epochs = int(planned)
            sched_ref['total'] = args.epochs * steps_per_epoch
        if world > 1:  # fresh per-rank streams after resume (RNG state is per process)
            torch.manual_seed(args.seed + 1000 * rank + start_epoch)
        global_step = ck.get('global_step', 0)
        best_val = ck.get('best_val_loss', float('inf'))
        patience_counter = ck.get('patience_counter', 0)
        if 'rng' in ck and world == 1:
            torch.set_rng_state(ck['rng']['torch'])
            np.random.set_state(ck['rng']['numpy'])
            random.setstate(ck['rng']['python'])
            if device.type == 'cuda' and ck['rng'].get('cuda') is not None:
                torch.cuda.set_rng_state_all(ck['rng']['cuda'])
        print(f'🔄 Resumed {resume_path}: epoch {start_epoch}, step {global_step}, best_val {best_val:.5f}')

    def full_state(epoch):
        return {
            'epoch': epoch, 'global_step': global_step,
            'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
            'ema': ema.state_dict(), 'lr_scheduler': lr_scheduler.state_dict(),
            'best_val_loss': best_val, 'patience_counter': patience_counter,
            'args': vars(args), 'use_flow_matching': use_fm, 'split': split_info,
            'rng': {'torch': torch.get_rng_state(), 'numpy': np.random.get_state(),
                    'python': random.getstate(),
                    'cuda': torch.cuda.get_rng_state_all() if device.type == 'cuda' else None},
        }

    config = dict(vars(args), use_flow_matching=use_fm, run='Final', split=split_info, world_size=world)
    if main:
        with open(os.path.join(args.output_dir, 'train_config.json'), 'w') as f:
            json.dump(config, f, indent=2)

    if start_epoch >= args.epochs:
        print(f'   Already trained {start_epoch} epochs (>= {args.epochs}); nothing to do.')
    print(f'\n🚀 Training epochs {start_epoch + 1}..{args.epochs}')
    print('=' * 70)

    oom_marker = os.path.join(args.output_dir, '.oom')
    if main and os.path.exists(oom_marker):
        os.remove(oom_marker)
    nonfinite = 0
    epoch_wall = None
    epoch = start_epoch
    wall0 = time.time()  # measured re-plan to re-plan, so checkpoint saves are included
    while epoch < args.epochs:
        model.train()
        t0 = time.time()
        optimizer.zero_grad(set_to_none=True)
        sums, counts, n_batches = {}, {}, 0
        loss_sum = torch.zeros((), device=device)

        if args.soft_dtw_weight > 0 and epoch >= args.soft_dtw_start_epoch:
            ramp = min(1.0, (epoch - args.soft_dtw_start_epoch) / max(1, args.soft_dtw_warmup_epochs))
            dtw_epoch_w = ramp * args.soft_dtw_weight
        else:
            dtw_epoch_w = 0.0

        for b_idx, (context, future, hr) in enumerate(train_loader):
            if args.max_steps_per_epoch and b_idx >= args.max_steps_per_epoch:
                break
            context = context.to(device, non_blocking=True).float()   # fp16 storage -> fp32
            future = future.to(device, non_blocking=True).float()
            hr = hr.to(device, non_blocking=True)
            if augmenter is not None:
                future, hr = augmenter.time_warp(context, future, hr)
                context = augmenter.context_aug(context)

            hr_w = args.hr_loss_weight * min(1.0, global_step / max(1, args.hr_warmup_steps))
            dtw_w = dtw_epoch_w if (dtw_epoch_w > 0 and random.random() < args.soft_dtw_batch_prob) else 0.0
            sync_now = (b_idx + 1) % args.accum_steps == 0
            ctx_mgr = fwd_model.no_sync() if (world > 1 and not sync_now and hasattr(fwd_model, 'no_sync')) \
                else _nullctx()
            try:
                with ctx_mgr:
                    loss, ld = compute_loss(fwd_model, (context, future, hr), fe, args, fm, ddpm,
                                            hr_loss_fn, hr_w, dtw_w, train=True)
                    (loss / args.accum_steps).backward()
            except torch.cuda.OutOfMemoryError:
                # Tell the supervisor to restart with a smaller micro batch (same global batch).
                with open(oom_marker, 'w') as fh:
                    fh.write(str(args.batch_size))
                raise

            loss_sum += loss.detach()
            for k, v in ld.items():
                sums[k] = sums.get(k, 0.0) + v.detach()
                counts[k] = counts.get(k, 0) + 1
            n_batches += 1

            if sync_now:
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                # grad_norm is computed from all-reduced grads -> identical on every rank
                if not torch.isfinite(grad_norm):
                    optimizer.zero_grad(set_to_none=True)
                    nonfinite += 1
                    print(f'   ⚠️  non-finite gradient — step skipped ({nonfinite} so far)')
                    if nonfinite > args.max_nonfinite_steps:
                        raise RuntimeError('Too many non-finite steps; restart from the last checkpoint')
                    continue
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                ema.update(model, step=global_step)
                global_step += 1

                if global_step % 100 == 0:  # heartbeat for the supervisor's hang watchdog
                    rate = (b_idx + 1) * args.batch_size * world / max(time.time() - t0, 1e-6)
                    print(f'   step {global_step} | epoch {epoch + 1} batch {b_idx + 1}/{batches_per_epoch} | '
                          f'loss {loss.item():.4f} | {rate:,.0f} samples/s', flush=True)
                if global_step % 50 == 0:
                    log = {'loss_step': loss.item(), 'lr': optimizer.param_groups[0]['lr'],
                           'grad_norm': float(grad_norm), 'step': global_step}
                    log.update({f'component/{k}': float(v) for k, v in ld.items()})
                    if tb:
                        for k, v in log.items():
                            tb.add_scalar(f'train/{k}', v, global_step)
                    safe_log(wandb_run, log, global_step)

        # ── Epoch stats (single sync point) ──
        if world > 1:
            dist.all_reduce(loss_sum)
            loss_sum /= world
        avg_loss = (loss_sum / max(n_batches, 1)).item()
        avg_comp = {k: float(v) / counts[k] for k, v in sums.items()}
        elapsed = time.time() - t0

        # ── Validation: EMA weights, fixed noise/timesteps ──
        ema.apply_to(model)
        model.eval()
        gen = torch.Generator(device=device).manual_seed(1234 + rank)
        vacc = torch.zeros(4, device=device, dtype=torch.float64)  # sum, flow, hr, n
        with torch.no_grad():
            for vb, (c_v, f_v, h_v) in enumerate(val_loader):
                if args.val_max_batches and vb >= args.val_max_batches:
                    break
                vl, vd = compute_loss(model, (c_v.to(device).float(), f_v.to(device).float(), h_v.to(device)),
                                      fe, args, fm, ddpm, hr_loss_fn, args.hr_loss_weight, 0.0,
                                      train=False, generator=gen)
                vacc += torch.stack([vl.detach().double(), vd['primary_loss'].double(),
                                     vd['hr_loss'].double(), torch.ones((), device=device, dtype=torch.float64)])
        if world > 1:
            dist.all_reduce(vacc)
        v_sum, v_flow, v_hr, v_n = vacc.tolist()
        ema.restore(model)
        model.train()
        val_loss = v_sum / max(v_n, 1)
        g_mean, g_max = gate_stats(model)

        print(f'Epoch {epoch + 1:03d}/{args.epochs} | Loss {avg_loss:.5f} | Val(EMA) {val_loss:.5f} '
              f'(flow {v_flow / max(v_n, 1):.5f}, hr {v_hr / max(v_n, 1):.4f}) | '
              f'LR {optimizer.param_groups[0]["lr"]:.2e} | id-gate |mean| {g_mean:.4f} | '
              f'{elapsed:.0f}s | step {global_step}')
        if (epoch + 1) % 10 == 0 or epoch == start_epoch:
            print('   ' + ' | '.join(f'{k}: {v:.4f}' for k, v in avg_comp.items()))

        epoch_log = {'epoch': epoch + 1, 'loss': avg_loss, 'val_loss': val_loss,
                     'val_flow': v_flow / max(v_n, 1), 'val_hr': v_hr / max(v_n, 1),
                     'id_gate_mean': g_mean, 'id_gate_max': g_max, 'epoch_time_s': elapsed,
                     'patience_counter': patience_counter, 'soft_dtw_weight': dtw_epoch_w}
        epoch_log.update({f'epoch_component/{k}': v for k, v in avg_comp.items()})
        if tb:
            for k, v in epoch_log.items():
                tb.add_scalar(f'epoch/{k}', v, epoch + 1)
        safe_log(wandb_run, epoch_log, global_step)

        if epoch == start_epoch + 4 and g_max < 1e-6:
            print('   ⚠️  Identity cross-attention gates are still ~0 — identity pathway is not learning!')

        # ── Best / patience ──
        improved = val_loss < best_val
        if improved:
            best_val = val_loss
            patience_counter = 0
        else:
            patience_counter += 1

        # ── Wall-clock deadline: fit the remaining epochs (identical decision on all ranks).
        # Done BEFORE saving, so the checkpoint carries the current plan into a restart. ──
        deadline_stop = False
        if args.deadline:
            done_epochs = epoch + 1
            this_wall = agree_max(time.time() - wall0, device, world)
            wall0 = time.time()
            epoch_wall = this_wall if epoch_wall is None else max(0.7 * epoch_wall + 0.3 * this_wall, this_wall * 0.9)
            remaining = agree_max(args.deadline - time.time(), device, world) - 600  # 10 min safety
            fit = done_epochs + int(max(0.0, remaining) // (1.05 * epoch_wall))
            if fit < args.epochs:
                if fit <= done_epochs:
                    deadline_stop = True
                else:
                    print(f'   ⏰ Deadline: epoch takes {epoch_wall / 60:.1f} min -> training for {fit} epochs '
                          f'(was {args.epochs}); cosine LR re-fitted')
                    args.epochs = fit
                    sched_ref['total'] = args.epochs * steps_per_epoch
                    safe_log(wandb_run, {'planned_epochs': args.epochs}, global_step)

        # ── Checkpoints ──
        if main:
            state = full_state(epoch + 1)
            safe_save(state, last_path)
            if improved:
                safe_save({k: state[k] for k in ('epoch', 'global_step', 'model', 'ema', 'best_val_loss',
                                                   'args', 'use_flow_matching', 'split')},
                          os.path.join(args.output_dir, 'dit_ecg_best.pt'))
                print(f'   🏆 New best Val(EMA) {best_val:.5f}')
            if (epoch + 1) % args.save_every == 0:
                # Periodic snapshots: EMA weights only (a full XL state is ~14 GB), keep the newest K
                ema.apply_to(model)
                safe_save({'epoch': epoch + 1, 'model': model.state_dict(), 'args': vars(args),
                           'use_flow_matching': use_fm},
                          os.path.join(args.output_dir, f'dit_ecg_ema_epoch_{epoch + 1:04d}.pt'))
                ema.restore(model)
                prune_snapshots(args.output_dir, args.keep_checkpoints)
            del state
        if world > 1:
            dist.barrier()
        epoch += 1
        if not improved and patience_counter >= args.patience:
            print(f'\n⏹️  Early stopping: no improvement for {args.patience} epochs (best {best_val:.5f})')
            break
        if deadline_stop:
            print(f'\n⏰ Deadline reached — stopping after epoch {epoch} (best {best_val:.5f})')
            break

    # ── Final EMA export + DONE marker (the supervisor checks it) ──
    if main:
        ema.apply_to(model)
        safe_save(model.state_dict(), os.path.join(args.output_dir, 'dit_ecg_ema_final.pt'))
        ema.restore(model)
        with open(os.path.join(args.output_dir, 'DONE.json'), 'w') as fh:
            json.dump({'epochs_trained': epoch, 'global_step': global_step, 'best_val_loss': best_val,
                       'micro_batch': args.batch_size, 'accum_steps': args.accum_steps, 'world_size': world,
                       'n_params': n_params, 'finished': time.strftime('%Y-%m-%d %H:%M:%S')}, fh, indent=2)
    print('=' * 70)
    print(f'✅ Done. Best Val(EMA): {best_val:.5f}. EMA weights → {args.output_dir}/dit_ecg_ema_final.pt')
    if tb:
        tb.close()
    if wandb_run:
        wandb_run.summary['best_val_loss'] = best_val
        wandb_run.finish()
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    train(parse_args())
