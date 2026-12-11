"""
Contrastive Pre-Training for the ECG Identity Encoder (Stage 0)
=================================================================
Learns a PATIENT-level identity embedding for DiT conditioning.

Changes vs Run 6:
  * Supervised contrastive loss (SupCon) with real patient ids. The previous
    SimCLR setup only treated two augmentations of the *same 5 s segment* as
    positives (patient ids were loaded but never used), so the encoder learned
    "this segment", not "this patient".
  * The two views are the CONTEXT and the FUTURE segment of the same
    recording (different 5 s windows -> genuine cross-time positives), each
    independently augmented. Other segments of the same patient in the batch
    are positives too.
  * Trains only on the DiT TRAINING patients (same patient-disjoint split as
    train_dit.py / evaluate_dit.py), so Re-ID on validation patients is honest.
  * Batched GPU augmentation (was a per-sample Python loop).
  * Held-out Re-ID accuracy reported every 10 epochs; best encoder saved.

Usage:
    python src/training/train_contrastive.py --epochs 200 --batch_size 256
"""

import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from src.models.feature_extractor_pt import ContrastiveFeatureExtractor
from src.training.losses_v2 import supcon_loss
from src.data.ecg_sources import load_all, patient_split


class BatchECGAugmenter:
    """Identity-preserving, batched augmentations. x: (B, 1, T) on any device."""

    def __call__(self, x):
        B, _, T = x.shape
        dev = x.device

        def mask(p):
            return (torch.rand(B, 1, 1, device=dev) < p).float()

        # Random crop (70-100%) + resize back: also varies apparent HR, which
        # pushes the embedding to be HR-invariant (HR is conditioned separately).
        crop = 0.7 + 0.3 * torch.rand(B, device=dev)
        crop = torch.where(torch.rand(B, device=dev) < 0.5, crop, torch.ones_like(crop))
        start = torch.rand(B, device=dev) * (1 - crop)
        grid_x = (start[:, None] + crop[:, None] * torch.linspace(0, 1, T, device=dev)[None]) * 2 - 1
        grid = torch.stack([grid_x, torch.zeros_like(grid_x)], dim=-1).unsqueeze(1)  # (B,1,T,2)
        x = F.grid_sample(x.unsqueeze(2), grid, align_corners=True).squeeze(2)

        # Temporal shift (circular, ±0.5 s)
        shifts = torch.randint(-250, 251, (B,), device=dev)
        shifts = torch.where(torch.rand(B, device=dev) < 0.7, shifts, torch.zeros_like(shifts))
        idx = (torch.arange(T, device=dev)[None, :] - shifts[:, None]) % T
        x = x.gather(2, idx.unsqueeze(1))

        # Gain, noise, baseline wander
        x = x * (1 + mask(0.8) * (1.5 * torch.rand(B, 1, 1, device=dev) - 0.5))
        x = x + mask(0.8) * 0.02 * torch.rand(B, 1, 1, device=dev) * torch.randn_like(x)
        t = torch.linspace(0, 2 * math.pi, T, device=dev).view(1, 1, T)
        freq = 0.05 + 0.45 * torch.rand(B, 1, 1, device=dev)
        amp = 0.1 * torch.rand(B, 1, 1, device=dev)
        x = x + mask(0.5) * amp * torch.sin(freq * t + 2 * math.pi * torch.rand(B, 1, 1, device=dev))

        return (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-6)


@torch.no_grad()
def heldout_reid(encoder, context, future, groups, device, n=1000, seed=0):
    """Patient-level top-1 Re-ID on held-out patients: ONE recording per patient
    (so chance = 1/n), each future segment must retrieve its own patient's
    context segment."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(context))
    _, first = np.unique(groups[order], return_index=True)
    idx = order[first]
    idx = rng.permutation(idx)[:n]
    encoder.eval()

    def emb(x):
        return torch.cat([encoder(torch.from_numpy(x[idx[i:i + 256]]).unsqueeze(1).float().to(device))
                          for i in range(0, len(idx), 256)])
    sim = F.normalize(emb(future), dim=-1) @ F.normalize(emb(context), dim=-1).T
    top1 = (sim.argmax(dim=1) == torch.arange(len(idx), device=device)).float().mean().item()
    return top1, len(idx)


def train_contrastive(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    print('🔬 Stage 0: Supervised contrastive pre-training (patient identity)')
    print('=' * 60)
    data = load_all()
    train_idx, val_idx = patient_split(data, args.val_split)
    ctx, fut, groups = data['context'], data['future'], data['groups']
    print(f'   Train: {len(train_idx):,} segments / {len(np.unique(groups[train_idx])):,} patients | '
          f'held-out: {len(val_idx):,} segments')

    tr_ctx = torch.from_numpy(ctx[train_idx]).unsqueeze(1)
    tr_fut = torch.from_numpy(fut[train_idx]).unsqueeze(1)
    tr_pid = torch.from_numpy(groups[train_idx])
    # Rows where context == future (legacy self-recon files) still work: the
    # two views are then two augmentations of one segment.

    model = ContrastiveFeatureExtractor(proj_dim=256).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = max(1, len(train_idx) // args.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr,
                                                total_steps=args.epochs * steps_per_epoch, pct_start=0.05)
    aug = BatchECGAugmenter()
    save_path = os.path.join(args.output_dir, 'feature_extractor_contrastive.pt')
    best_reid = -1.0

    wb = None
    if not args.no_wandb:
        try:
            import wandb
            wb = wandb.init(project=os.environ.get('WANDB_PROJECT', 'CardioEquation'),
                            entity=os.environ.get('WANDB_ENTITY') or None,
                            group=os.environ.get('WANDB_RUN_GROUP'), job_type='contrastive',
                            name=args.wandb_run or 'contrastive-encoder', config=vars(args))
        except Exception as e:
            print(f'   W&B disabled: {e}')

    epoch_wall = None
    for epoch in range(args.epochs):
        if args.deadline and epoch_wall and time.time() + 1.1 * epoch_wall > args.deadline:
            print(f'⏰ Deadline: stopping after {epoch} epochs')
            break
        model.train()
        t0 = time.time()
        perm = torch.randperm(len(train_idx))
        total, n = 0.0, 0
        for s in range(0, steps_per_epoch * args.batch_size, args.batch_size):
            b = perm[s:s + args.batch_size]
            c = tr_ctx[b].to(device, non_blocking=True).float()   # fp16 storage -> fp32
            f = tr_fut[b].to(device, non_blocking=True).float()
            pid = tr_pid[b].to(device)
            z = model(torch.cat([aug(c), aug(f)], dim=0), return_projection=True)
            loss = supcon_loss(z, torch.cat([pid, pid]), temperature=args.temperature)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            sched.step()
            total += loss.detach()
            n += 1

        ep_loss = float(total) / max(n, 1)
        msg = f'Epoch {epoch + 1:03d}/{args.epochs} | SupCon {ep_loss:.4f} | {time.time() - t0:.0f}s'
        log = {'contrastive/supcon': ep_loss, 'contrastive/lr': sched.get_last_lr()[0], 'epoch': epoch + 1}
        if (epoch + 1) % args.eval_every == 0 or epoch + 1 == args.epochs:
            if len(val_idx) > 1:
                reid, n_eval = heldout_reid(model.encoder, ctx[val_idx], fut[val_idx], groups[val_idx], device)
                log.update({'contrastive/heldout_reid_top1': reid, 'contrastive/reid_chance': 1 / n_eval})
                msg += f' | held-out Re-ID top-1 {reid * 100:.1f}% (n={n_eval}, chance {100 / n_eval:.2f}%)'
                if reid > best_reid:
                    best_reid = reid
                    torch.save(model.encoder.state_dict(), save_path)
                    msg += ' 💾'
            else:
                torch.save(model.encoder.state_dict(), save_path)
        print(msg)
        if wb:
            try:
                wb.log(log, step=epoch + 1)
            except Exception as e:
                print(f'   W&B log failed ({e}); continuing')
        epoch_wall = time.time() - t0

    if wb:
        try:
            wb.summary['best_heldout_reid_top1'] = max(best_reid, 0)
            wb.finish()
        except Exception:
            pass
    if best_reid < 0:
        torch.save(model.encoder.state_dict(), save_path)
    print(f'\n✅ Encoder saved: {save_path} (best held-out Re-ID {max(best_reid, 0) * 100:.1f}%)')


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--data_path', type=str, default=None, help='(unused; kept for compatibility)')
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--batch_size', type=int, default=256)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--temperature', type=float, default=0.1)
    p.add_argument('--val_split', type=float, default=0.1, help='Must match train_dit.py --val_split')
    p.add_argument('--eval_every', type=int, default=10)
    p.add_argument('--output_dir', type=str, default='checkpoints')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--no_wandb', action='store_true')
    p.add_argument('--wandb_run', type=str, default=None)
    p.add_argument('--deadline', type=float, default=0.0, help='Unix time to stop by (0 = none)')
    return p.parse_args(argv)


if __name__ == '__main__':
    train_contrastive(parse_args())
