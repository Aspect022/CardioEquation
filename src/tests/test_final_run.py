"""
CPU regression tests for the final-run fixes. No GPU or datasets needed.

    python -m pytest src/tests/test_final_run.py -q
    # or without pytest:
    python src/tests/test_final_run.py
"""

import math
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from src.models.dit_ecg import dit_ecg_s, load_dit_weights  # noqa: E402
from src.training.flow_matching import FlowMatchingScheduler  # noqa: E402
from src.training.losses_v2 import (DifferentiableHRLoss, combined_diffusion_loss,  # noqa: E402
                                    soft_dtw_loss, supcon_loss)
from src.training.ema import EMAModel  # noqa: E402


def synth_ecg(hr, T=2500, fs=500, jitter=0.02, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(T) / fs
    sig = np.zeros(T)
    beat, rr = 0.1, 60.0 / hr
    while beat < t[-1]:
        sig += np.exp(-((t - beat) ** 2) / (2 * 0.010 ** 2))
        sig += 0.12 * np.exp(-((t - beat + 0.16) ** 2) / (2 * 0.025 ** 2))
        sig += 0.30 * np.exp(-((t - beat - 0.25) ** 2) / (2 * 0.045 ** 2))
        beat += rr * (1 + jitter * rng.standard_normal())
    return ((sig - sig.mean()) / sig.std()).astype(np.float32)


def _batch(B=4):
    torch.manual_seed(0)
    x0 = torch.randn(B, 1, 2500)
    return x0, torch.randn_like(x0), torch.rand(B)


def test_identity_pathway_learns():
    """Run 6 draft: tokenizer AND gate zero-init -> gradients exactly 0 forever."""
    model = dit_ecg_s()
    fm = FlowMatchingScheduler()
    x0, x1, t = _batch()
    xt, v = fm.interpolate(x0, x1, t)
    out = model(xt, t, torch.randn(4, 512), hr_bpm=torch.tensor([60., 75., 90., 120.]))
    ((out - v) ** 2).mean().backward()
    g = sum(b.id_cross_attn.gate.grad.abs().sum().item() for b in model.blocks)
    assert g > 0, 'identity cross-attention gate has zero gradient'


def test_identity_changes_output_after_training_step():
    model = dit_ecg_s()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    fm = FlowMatchingScheduler()
    x0, x1, t = _batch()
    for _ in range(3):
        opt.zero_grad()
        xt, v = fm.interpolate(x0, x1, t)
        ((model(xt, t, torch.randn(4, 512)) - v) ** 2).mean().backward()
        opt.step()
    model.eval()
    xt, _ = fm.interpolate(x0, x1, t)
    with torch.no_grad():
        a = model(xt, t, torch.randn(4, 512))
        b = model(xt, t, torch.zeros(4, 512))
    assert (a - b).abs().max() > 0, 'identity input has no effect on the output'


def test_timestep_embedding_resolves_nearby_t():
    model = dit_ecg_s()
    with torch.no_grad():
        e1 = model.time_embed(torch.tensor([0.10]) * model.time_scale)
        e2 = model.time_embed(torch.tensor([0.12]) * model.time_scale)
        e3 = model.time_embed(torch.tensor([0.10]))  # unscaled (old behaviour)
        e4 = model.time_embed(torch.tensor([0.12]))
    assert (e1 - e2).norm() > 5 * (e3 - e4).norm()


def test_null_hr_differs_from_75():
    model = dit_ecg_s()
    with torch.no_grad():
        model.hr_embed.null_emb.fill_(0.5)
        e75 = model.hr_embed(torch.tensor([75.0]))
        enull = model.hr_embed(torch.tensor([-1.0]))
        e60 = model.hr_embed(torch.tensor([60.0]))
    assert not torch.allclose(e75, enull)
    assert (e60 - e75).norm() > 1e-3


def test_hr_loss_minimum_at_true_hr():
    hrl = DifferentiableHRLoss(t_gate=0.2)
    for true_hr in [50, 75, 110, 150]:
        x = torch.from_numpy(synth_ecg(true_hr))[None, None]
        cands = [c for c in (true_hr / 2, true_hr * 0.85, true_hr, true_hr * 1.15, true_hr * 2) if 30 <= c <= 200]
        losses = {c: hrl(x, torch.tensor([float(c)]), torch.zeros(1))[0].item() for c in cands}
        assert min(losses, key=losses.get) == true_hr, (true_hr, losses)


def test_hr_loss_has_gradient_and_respects_masks():
    hrl = DifferentiableHRLoss(t_gate=0.2)
    x = torch.from_numpy(np.stack([synth_ecg(70), synth_ecg(100)]))[:, None].requires_grad_(True)
    loss, _ = hrl(x, torch.tensor([90.0, 90.0]), torch.zeros(2))
    loss.backward()
    assert x.grad.abs().sum() > 0
    # gated (t >= gate) or null-HR samples contribute nothing
    l2, _ = hrl(x, torch.tensor([90.0, 90.0]), torch.ones(2))
    l3, _ = hrl(x, torch.tensor([-1.0, -1.0]), torch.zeros(2))
    assert l2.item() == 0.0 and l3.item() == 0.0


def test_hr_monitor_estimate_reasonable():
    hrl = DifferentiableHRLoss()
    x = torch.from_numpy(np.stack([synth_ecg(h) for h in (60, 90, 130)]))[:, None]
    est = hrl.estimate_hr(x)
    assert torch.allclose(est, torch.tensor([60., 90., 130.]), rtol=0.1), est


def test_soft_dtw_divergence():
    x = torch.randn(3, 40)
    y = torch.randn(3, 40)
    d_same = soft_dtw_loss(x, x.clone(), reduction='none')
    d_diff = soft_dtw_loss(x, y, reduction='none')
    assert torch.allclose(d_same, torch.zeros(3), atol=1e-4)
    assert (d_diff > 0).all()


def test_combined_loss_per_sample_weighting():
    B = 4
    clean = torch.randn(B, 1, 2500)
    recon = clean + 0.5 * torch.randn_like(clean)
    v = torch.randn(B, 1, 2500)
    # all-noisy samples (t=1) -> auxiliary terms get zero weight
    l_noisy, _ = combined_diffusion_loss(v, v, clean, recon, t_normalized=torch.ones(B), use_flow_matching=True)
    l_clean, _ = combined_diffusion_loss(v, v, clean, recon, t_normalized=torch.zeros(B), use_flow_matching=True)
    assert l_noisy.item() < 1e-6 < l_clean.item()


def test_supcon_uses_patient_ids():
    z = torch.nn.functional.normalize(torch.randn(8, 16), dim=-1)
    same = supcon_loss(z, torch.tensor([0, 0, 1, 1, 2, 2, 3, 3]))
    assert torch.isfinite(same)


def test_logit_normal_sampling_range():
    t = FlowMatchingScheduler(t_sampling='logit_normal').sample_t(10000, 'cpu')
    assert 0 < t.min() and t.max() < 1 and abs(t.mean().item() - 0.5) < 0.02


def test_checkpoint_loader_prefers_ema_and_is_strict():
    model = dit_ecg_s()
    ema = EMAModel(model, decay=0.5)
    for s in ema.shadow_params.values():
        s.fill_(0.123)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'ck.pt')
        torch.save({'model': model.state_dict(), 'ema': ema.state_dict()}, p)
        m2 = dit_ecg_s()
        assert load_dit_weights(m2, p) == 'EMA weights'
        assert torch.allclose(m2.blocks[0].id_cross_attn.gate, torch.tensor([0.123]))
        bad = {k: v for k, v in model.state_dict().items() if 'id_tokenizer' not in k}
        torch.save(bad, p)
        try:
            load_dit_weights(dit_ecg_s(), p)
            raise AssertionError('strict loading should have failed')
        except RuntimeError:
            pass


def test_time_warp_rescales_hr():
    from src.training.train_dit import ECGDiTAugmenter
    hrl = DifferentiableHRLoss()
    full = synth_ecg(80, T=5000, jitter=0.0)
    ctx = torch.from_numpy(full[:2500])[None, None]
    fut = torch.from_numpy(full[2500:])[None, None]
    aug = ECGDiTAugmenter(p=1.0, warp_range=0.1)
    torch.manual_seed(3)
    warped, hr_new = aug.time_warp(ctx, fut, torch.tensor([80.0]))
    est = hrl.estimate_hr(warped)
    assert abs(est.item() - hr_new.item()) < 0.06 * hr_new.item(), (est, hr_new)


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f'PASS {fn.__name__}')
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f'FAIL {fn.__name__}: {e!r}')
    print(f'\n{len(tests) - failed}/{len(tests)} passed')
    sys.exit(1 if failed else 0)
