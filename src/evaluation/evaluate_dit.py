"""
DiT-ECG Evaluation — Final Run
================================
Generates ECGs for HELD-OUT patients and scores them.

Protocol (fixes vs Run 6 draft):
  * Patients come from the validation split shared with train_dit.py /
    train_contrastive.py — never from training data.
  * Identity is extracted from the CONTEXT segment; the generated signal is
    compared to the real FUTURE segment of the same recording.
  * Each sample is conditioned on ITS OWN HR label (the future segment's HR),
    instead of a constant 82 bpm. HR fidelity is the per-sample MAE between
    the generated signal's HR and that target (as in DiffuSETS), not the old
    "|mean(real HR) - mean(fake HR)|".
  * EMA weights, strict loading (load_dit_weights).
  * Re-ID: each generated sample must retrieve its own patient's real FUTURE
    segment (a different 5 s window from the conditioning context). The real
    context->future Re-ID is reported as the reference ceiling.
  * FFD/MMD with a real-vs-real baseline (real future vs real context) so
    the numbers are interpretable; default n=1000 (FFD on 200 samples with a
    512-dim covariance is unreliable).

Usage:
    python src/evaluation/evaluate_dit.py --checkpoint checkpoints/dit_ecg_best.pt
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from src.data.ecg_sources import load_all, patient_split
from src.data.precompute_hr import GPUBatchedHRExtractor
from src.evaluation.eval_metrics import compute_ffd, compute_mmd, compute_morphological_metrics
from src.models.dit_ecg import build_dit, load_dit_weights, MODEL_SIZES
from src.models.feature_extractor_pt import FeatureExtractorPT
from src.training.flow_matching import FlowMatchingScheduler


def pick_heldout(n, val_split, seed):
    data = load_all()
    _, val_idx = patient_split(data, val_split)
    if len(val_idx) == 0:
        raise RuntimeError('Validation split is empty.')
    rng = np.random.default_rng(seed)
    # One segment per patient first (so Re-ID is well-defined), then fill.
    groups = data['groups'][val_idx]
    order = rng.permutation(len(val_idx))
    _, first = np.unique(groups[order], return_index=True)
    chosen = order[first]
    rng.shuffle(chosen)
    chosen = chosen[:n]
    idx = val_idx[chosen]
    return (data['context'][idx].astype(np.float32), data['future'][idx].astype(np.float32),
            data['hr'][idx], data['groups'][idx],
            [data['source_names'][s] for s in data['source'][idx]])


@torch.no_grad()
def embed(fe, x, device, bs=256):
    return torch.cat([fe(torch.from_numpy(x[i:i + bs]).unsqueeze(1).float().to(device)).float()
                      for i in range(0, len(x), bs)])


def reid_top1_top5(query, gallery):
    sim = F.normalize(query, dim=-1) @ F.normalize(gallery, dim=-1).T
    labels = torch.arange(len(query), device=query.device)
    top1 = (sim.argmax(1) == labels).float().mean().item()
    top5 = (sim.topk(min(5, len(gallery)), dim=1).indices == labels[:, None]).any(1).float().mean().item()
    return top1, top5


@torch.no_grad()
def generate(model, fm, identity, hr, args, device):
    out = []
    bs = args.batch_size
    sampler = fm.midpoint_sample if args.sampler == 'midpoint' else fm.euler_sample
    s = 0
    while s < len(identity):
        idn = identity[s:s + bs]
        h = hr[s:s + bs]
        try:
            g = sampler(model, (len(idn), 1, 2500), idn, hr_bpm=h, num_steps=args.fm_steps,
                        guidance_scale=args.guidance, device=device)
        except torch.cuda.OutOfMemoryError:
            if bs == 1:
                raise
            bs = max(1, bs // 2)
            torch.cuda.empty_cache()
            print(f'\n   OOM while sampling - batch size -> {bs}')
            continue
        out.append(g.squeeze(1).float().cpu().numpy())
        s += len(idn)
        print(f'   generated {s}/{len(identity)}', end='\r')
    print()
    g = np.concatenate(out)
    return ((g - g.mean(1, keepdims=True)) / (g.std(1, keepdims=True) + 1e-6)).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description='DiT-ECG evaluation (held-out patients)')
    ap.add_argument('--checkpoint', default='checkpoints/dit_ecg_best.pt')
    ap.add_argument('--fe_path', default='checkpoints/feature_extractor_contrastive.pt')
    ap.add_argument('--output_dir', default='outputs/clinical_validation_final')
    ap.add_argument('--n_samples', type=int, default=1000)
    ap.add_argument('--fm_steps', type=int, default=20)
    ap.add_argument('--sampler', choices=['euler', 'midpoint'], default='euler')
    ap.add_argument('--guidance', type=float, default=2.0)
    ap.add_argument('--batch_size', type=int, default=64)
    ap.add_argument('--model_size', choices=['auto'] + list(MODEL_SIZES), default='auto')
    ap.add_argument('--patch_size', type=int, default=0, help='0 = value stored in the checkpoint')
    ap.add_argument('--no_wandb', action='store_true')
    ap.add_argument('--val_split', type=float, default=None, help='Default: value stored in the checkpoint')
    ap.add_argument('--no_ema', action='store_true', help='Evaluate raw training weights instead of EMA')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    meta = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    ck_args = meta.get('args', {}) if isinstance(meta, dict) else {}
    if isinstance(meta, dict) and not meta.get('use_flow_matching', True):
        raise SystemExit('This evaluator supports flow-matching checkpoints only.')
    size = args.model_size if args.model_size != 'auto' else ck_args.get('model_size', 'B')
    patch = args.patch_size or ck_args.get('patch_size', 10)
    val_split = args.val_split if args.val_split is not None else ck_args.get('val_split', 0.1)
    del meta

    model = build_dit(size, patch_size=patch)
    loaded = load_dit_weights(model, args.checkpoint, prefer_ema=not args.no_ema)
    model = model.to(device).eval()
    print(f'🔧 DiT-ECG-{size}: {loaded} from {args.checkpoint}')

    fe = FeatureExtractorPT()
    fe.load_state_dict(torch.load(args.fe_path, map_location='cpu', weights_only=True), strict=True)
    fe = fe.to(device).eval()

    print(f'📊 Held-out patients (val_split={val_split})')
    ctx, fut, hr_target, groups, src = pick_heldout(args.n_samples, val_split, args.seed)
    n = len(ctx)
    known = np.isfinite(hr_target) & (hr_target > 0)
    print(f'   {n} samples from {len(np.unique(groups))} patients; {known.sum()} with HR labels')

    identity = embed(fe, ctx, device)
    hr_cond = torch.from_numpy(np.where(known, hr_target, -1.0).astype(np.float32)).to(device)
    gen = generate(model, FlowMatchingScheduler(), identity, hr_cond, args, device)
    np.savez_compressed(os.path.join(args.output_dir, 'generated_samples.npz'),
                        context=ctx, real_future=fut, generated=gen, hr_target=hr_target, groups=groups)

    # ── Distribution metrics ──
    f_gen, f_fut, f_ctx = embed(fe, gen, device), embed(fe, fut, device), embed(fe, ctx, device)
    res = {
        'FFD_gen_vs_real': compute_ffd(f_fut.cpu().numpy(), f_gen.cpu().numpy()),
        'FFD_real_vs_real_baseline': compute_ffd(f_fut.cpu().numpy(), f_ctx.cpu().numpy()),
        'MMD_gen_vs_real': compute_mmd(f_fut.cpu().numpy(), f_gen.cpu().numpy()),
        'MMD_real_vs_real_baseline': compute_mmd(f_fut.cpu().numpy(), f_ctx.cpu().numpy()),
    }

    # ── Re-ID (one segment per patient) ──
    r1, r5 = reid_top1_top5(f_gen, f_fut)
    c1, c5 = reid_top1_top5(f_ctx, f_fut)
    res.update({'ReID_top1': r1, 'ReID_top5': r5, 'ReID_real_ceiling_top1': c1,
                'ReID_real_ceiling_top5': c5, 'ReID_chance': 1.0 / n})

    # ── HR fidelity (same validated extractor as the training labels) ──
    ext = GPUBatchedHRExtractor(fs=500.0)
    hr_gen = ext.extract_dataset(gen)
    hr_real = ext.extract_dataset(fut)
    err = np.abs(hr_gen[known] - hr_target[known])
    res.update({
        'HR_MAE_per_sample': float(err.mean()) if known.any() else float('nan'),
        'HR_within_5bpm': float((err <= 5).mean()) if known.any() else float('nan'),
        'HR_within_10bpm': float((err <= 10).mean()) if known.any() else float('nan'),
        'HR_corr_target_vs_generated': float(np.corrcoef(hr_target[known], hr_gen[known])[0, 1])
        if known.sum() > 2 else float('nan'),
        'HR_gen_mean': float(hr_gen.mean()), 'HR_gen_std': float(hr_gen.std()),
        'HR_real_mean': float(hr_real.mean()), 'HR_real_std': float(hr_real.std()),
    })
    by_src = {}
    for s in sorted(set(src)):
        m = np.array([x == s for x in src]) & known
        if m.any():
            by_src[s] = float(np.abs(hr_gen[m] - hr_target[m]).mean())
    res['HR_MAE_by_source'] = by_src

    # ── Morphology (neurokit2, optional) ──
    res['real_morphology'] = compute_morphological_metrics(fut, fs=500)
    res['fake_morphology'] = compute_morphological_metrics(gen, fs=500)

    res.update({'run': 'Final', 'checkpoint': args.checkpoint, 'weights': loaded, 'n_samples': n,
                'guidance_scale': args.guidance, 'fm_steps': args.fm_steps, 'sampler': args.sampler})

    def fmt(v):
        return f'{v:.4f}' if isinstance(v, float) else str(v)

    print('\n' + '=' * 64)
    print('📊 EVALUATION (held-out patients)')
    print('=' * 64)
    for k in ['FFD_gen_vs_real', 'FFD_real_vs_real_baseline', 'MMD_gen_vs_real', 'MMD_real_vs_real_baseline',
              'ReID_top1', 'ReID_top5', 'ReID_real_ceiling_top1', 'ReID_chance',
              'HR_MAE_per_sample', 'HR_within_5bpm', 'HR_within_10bpm', 'HR_corr_target_vs_generated',
              'HR_gen_mean', 'HR_gen_std', 'HR_real_mean', 'HR_real_std']:
        print(f'  {k:32s} {fmt(res[k])}')
    print(f'  HR_MAE_by_source                 {by_src}')
    print('  (Run 5b, old protocol: FFD 91.1, Re-ID top-1 0.0%, "HR MAE" 23.6 = diff of means)')

    def to_json(v):
        if isinstance(v, dict):
            return {k: to_json(x) for k, x in v.items()}
        if isinstance(v, (np.floating, np.integer)):
            return float(v)
        return v
    out = os.path.join(args.output_dir, 'clinical_results.json')
    with open(out, 'w') as f:
        json.dump(to_json(res), f, indent=2)

    # ── W&B (same project/group as training; skipped without credentials) ──
    if not args.no_wandb:
        try:
            import wandb
            run = wandb.init(project=os.environ.get('WANDB_PROJECT', ck_args.get('wandb_project', 'CardioEquation')),
                             entity=os.environ.get('WANDB_ENTITY') or None,
                             group=os.environ.get('WANDB_RUN_GROUP'), job_type='eval',
                             name=f"eval-{os.path.basename(os.path.dirname(os.path.abspath(args.checkpoint)))}",
                             config=dict(vars(args), model_size=size, patch_size=patch))
            flat = {k: v for k, v in to_json(res).items() if isinstance(v, (int, float))}
            run.summary.update(flat)
            run.log({f'eval/{k}': v for k, v in flat.items()})
            run.finish()
        except Exception as e:
            print(f'   W&B logging skipped: {e}')
    print(f'\n💾 {out}')


if __name__ == '__main__':
    main()
