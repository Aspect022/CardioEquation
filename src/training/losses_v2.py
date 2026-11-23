"""
Loss Functions for CardioEquation (PyTorch)
============================================
Multi-component loss for flow matching / diffusion training.

Final-run changes (vs Run 6 draft):
  - Per-sample clarity weighting of auxiliary losses (was a batch-mean
    weight ~0.5 for every batch, i.e. no timestep weighting at all).
  - All loss terms computed in fp32 regardless of autocast.
  - HR loss rewritten as a target-lag autocorrelation loss. The old soft-argmax
    HR estimator badly under-read high heart rates (75->62, 160->86 bpm on
    clean synthetic ECG), so its gradient pointed the wrong way.
  - hr_variance_loss removed from training (it received a detached input, so it
    never produced a gradient — it only added a constant to the logged loss).
  - Soft-DTW is now the Soft-DTW *divergence* (raw Soft-DTW is not zero for
    identical inputs and can be negative).
  - Added supervised contrastive loss (SupCon) for patient-level identity.
"""

import math

import torch
import torch.nn.functional as F


# ── Soft-DTW ────────────────────────────────────────────────────────────────

_SOFT_DTW_CUDA_AVAILABLE = False
try:
    import pysdtw  # GPU Soft-DTW (pip install pysdtw)
    _SOFT_DTW_CUDA_AVAILABLE = True
except ImportError:
    pass


def _soft_dtw_forward_vectorized(D, gamma=0.1):
    """
    Soft-DTW via anti-diagonal vectorised DP (fallback when pysdtw is absent).

    Args:
        D: (B, N, M) pairwise squared-distance matrix
    Returns:
        (B,) soft-DTW values
    """
    B, N, M = D.shape
    R = torch.full((B, N + 1, M + 1), 1e9, device=D.device, dtype=D.dtype)
    R[:, 0, 0] = 0.0
    for d in range(2, N + M + 1):
        i_start, i_end = max(1, d - M), min(N, d - 1)
        if i_start > i_end:
            continue
        i = torch.arange(i_start, i_end + 1, device=D.device)
        j = d - i
        costs = torch.stack([R[:, i - 1, j - 1], R[:, i - 1, j], R[:, i, j - 1]], dim=-1)
        soft_min = -gamma * torch.logsumexp(-costs / gamma, dim=-1)
        R[:, i, j] = D[:, i - 1, j - 1] + soft_min
    return R[:, N, M]


def _soft_dtw_raw(x, y, gamma=0.1):
    """Per-sequence Soft-DTW. x: (B, L1), y: (B, L2) -> (B,)"""
    if _SOFT_DTW_CUDA_AVAILABLE and x.is_cuda:
        sdtw_fn = pysdtw.SoftDTW(gamma=gamma, use_cuda=True)
        return sdtw_fn(x.unsqueeze(-1), y.unsqueeze(-1))
    D = (x.unsqueeze(2) - y.unsqueeze(1)).pow(2)
    return _soft_dtw_forward_vectorized(D, gamma)


def soft_dtw_loss(x, y, gamma=0.1, reduction='mean'):
    """
    Soft-DTW divergence (Blondel, Mensch & Vert, 2021):
        D(x, y) = sdtw(x, y) - 0.5 * (sdtw(x, x) + sdtw(y, y))
    Non-negative and zero iff x == y, unlike raw Soft-DTW.
    """
    d = _soft_dtw_raw(x, y, gamma) - 0.5 * (
        _soft_dtw_raw(x, x, gamma) + _soft_dtw_raw(y, y, gamma).detach()
    )
    return d.mean() if reduction == 'mean' else d


def qrs_segment_dtw_loss(clean, recon, fs=500.0, gamma=0.1, window_ms=100, max_windows=4):
    """
    Soft-DTW divergence on fixed-stride 200 ms windows (GPU only, no R-peak
    detection). Windows are z-normalised.

    Returns:
        (B,) per-sample loss
    """
    B, _, T = clean.shape
    window_size = 2 * int(fs * window_ms / 1000)
    stride = int(fs * 0.2)
    if T < window_size + stride:
        return torch.zeros(B, device=clean.device)

    cw = clean[:, 0, :].unfold(1, window_size, stride)
    rw = recon[:, 0, :].unfold(1, window_size, stride)
    n = cw.shape[1]
    if n > max_windows:
        idx = torch.randperm(n, device=clean.device)[:max_windows]
        cw, rw = cw[:, idx], rw[:, idx]
    W = cw.shape[1]
    cw = cw.reshape(B * W, window_size)
    rw = rw.reshape(B * W, window_size)
    cw = (cw - cw.mean(-1, keepdim=True)) / (cw.std(-1, keepdim=True) + 1e-6)
    rw = (rw - rw.mean(-1, keepdim=True)) / (rw.std(-1, keepdim=True) + 1e-6)
    return soft_dtw_loss(rw, cw, gamma=gamma, reduction='none').view(B, W).mean(dim=1)


# ── Per-sample auxiliary losses ─────────────────────────────────────────────

def _per_sample_mse(a, b):
    return (a - b).pow(2).flatten(1).mean(dim=1)


def _per_sample_correlation_loss(clean, recon):
    c = clean.flatten(1)
    r = recon.flatten(1)
    c = c - c.mean(dim=1, keepdim=True)
    r = r - r.mean(dim=1, keepdim=True)
    corr = (c * r).mean(dim=1) / (c.pow(2).mean(dim=1).sqrt() * r.pow(2).mean(dim=1).sqrt() + 1e-8)
    return 1.0 - corr


def _per_sample_morphology_loss(clean, recon):
    """1st derivative (QRS slopes) + 0.1 × 2nd derivative (P/T curvature)."""
    c = clean.squeeze(1)
    r = recon.squeeze(1)
    gc, gr = torch.diff(c, dim=-1), torch.diff(r, dim=-1)
    cc, cr = torch.diff(gc, dim=-1), torch.diff(gr, dim=-1)
    return (gr - gc).pow(2).mean(dim=1) + 0.1 * (cr - cc).pow(2).mean(dim=1)


def _per_sample_spectral_loss(clean, recon):
    fc = torch.fft.rfft(clean.squeeze(1)).abs()
    fr = torch.fft.rfft(recon.squeeze(1)).abs()
    return (fr - fc).pow(2).mean(dim=1)


def combined_diffusion_loss(
    noise_true, noise_pred, clean_signal, recon_signal,
    feature_extractor=None,
    alpha_bar_t=None,
    t_normalized=None,
    w_noise=1.0, w_signal=1.0, w_identity=1.5,
    w_spectral=0.00001, w_correlation=0.2, w_morphology=0.3,
    w_soft_dtw=0.0,
    identity_snr_floor=0.3,
    use_flow_matching=False,
    sample_mask=None,
):
    """
    Multi-component loss with PER-SAMPLE clarity weighting.

    Each sample's auxiliary loss is scaled by its own signal clarity:
        flow matching: w_i = 1 - t_i      DDPM: w_i = alpha_bar_i
    Identity uses max(w_i, identity_snr_floor).

    Args:
        noise_true/noise_pred: velocity (flow matching) or noise (DDPM) target/prediction
        clean_signal: (B, 1, T) ground-truth x0
        recon_signal: (B, 1, T) model's x0 estimate
        sample_mask: optional (B,) bool — samples included in the identity loss
                     (exclude CFG-dropped samples: they had no identity input)
    Returns:
        total_loss (scalar), loss_dict (detached batch means for logging)
    """
    noise_true = noise_true.float()
    noise_pred = noise_pred.float()
    clean_signal = clean_signal.float()
    recon_signal = recon_signal.float()
    B = clean_signal.shape[0]
    device = clean_signal.device

    if alpha_bar_t is not None:
        clarity = alpha_bar_t.float().reshape(B).clamp(0.0, 1.0)
    elif t_normalized is not None:
        clarity = (1.0 - t_normalized.float().reshape(B)).clamp(0.0, 1.0)
    else:
        clarity = torch.ones(B, device=device)
    id_clarity = clarity.clamp(min=identity_snr_floor)

    l_noise = F.mse_loss(noise_pred, noise_true)
    l_signal = _per_sample_mse(recon_signal, clean_signal)
    l_spectral = _per_sample_spectral_loss(clean_signal, recon_signal)
    l_correlation = _per_sample_correlation_loss(clean_signal, recon_signal)
    l_morphology = _per_sample_morphology_loss(clean_signal, recon_signal)

    l_identity = torch.zeros(B, device=device)
    if feature_extractor is not None:
        with torch.no_grad():
            f_true = feature_extractor(clean_signal).float()
        f_pred = feature_extractor(recon_signal).float()
        l_identity = 1.0 - F.cosine_similarity(f_true, f_pred, dim=-1)
    id_mask = sample_mask.float() if sample_mask is not None else torch.ones(B, device=device)

    l_soft_dtw = torch.zeros(B, device=device)
    if w_soft_dtw > 0:
        l_soft_dtw = qrs_segment_dtw_loss(clean_signal, recon_signal, fs=500.0, gamma=0.1)

    aux = (w_signal * l_signal
           + w_spectral * l_spectral
           + w_correlation * l_correlation
           + w_morphology * l_morphology
           + w_soft_dtw * l_soft_dtw)
    total = (w_noise * l_noise
             + (clarity * aux).mean()
             + w_identity * (id_clarity * id_mask * l_identity).sum() / id_mask.sum().clamp(min=1.0))

    loss_dict = {
        'primary_loss': l_noise.detach(),
        'signal_mse': l_signal.mean().detach(),
        'identity': l_identity.mean().detach(),
        'spectral': l_spectral.mean().detach(),
        'correlation': l_correlation.mean().detach(),
        'morphology': l_morphology.mean().detach(),
        'soft_dtw': l_soft_dtw.mean().detach(),
        'clarity_mean': clarity.mean().detach(),
    }
    return total, loss_dict


# ── Contrastive losses ──────────────────────────────────────────────────────

def info_nce_loss(z_i, z_j, temperature=0.07):
    """SimCLR InfoNCE between two views (kept for compatibility)."""
    logits = torch.matmul(z_i, z_j.T) / temperature
    labels = torch.arange(len(z_i), device=z_i.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2.0


def supcon_loss(z, labels, temperature=0.1):
    """
    Supervised contrastive loss (Khosla et al., 2020).

    Every other sample in the batch with the same patient id is a positive, so
    the encoder learns PATIENT identity instead of "this exact segment"
    (plain SimCLR only treats two augmentations of one segment as positives).

    Args:
        z: (N, D) L2-normalised embeddings
        labels: (N,) integer patient ids
    """
    N = z.shape[0]
    sim = torch.matmul(z, z.T) / temperature
    self_mask = torch.eye(N, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(self_mask, float('-inf'))
    pos = (labels[:, None] == labels[None, :]) & ~self_mask
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    n_pos = pos.sum(dim=1)
    valid = n_pos > 0
    mean_log_prob_pos = log_prob.masked_fill(~pos, 0.0).sum(dim=1) / n_pos.clamp(min=1)
    return -(mean_log_prob_pos[valid]).mean()


# ── HR loss ─────────────────────────────────────────────────────────────────

def _normalised_acf(x):
    """x: (B, T) -> (B, T) autocorrelation normalised by zero-lag (fp32)."""
    x = x.float()
    x = x - x.mean(dim=-1, keepdim=True)
    T = x.shape[-1]
    n_fft = 2 ** math.ceil(math.log2(2 * T - 1))
    X = torch.fft.rfft(x, n=n_fft)
    acf = torch.fft.irfft(X.real ** 2 + X.imag ** 2, n=n_fft)[:, :T]
    return acf / (acf[:, :1] + 1e-8)


class DifferentiableHRLoss(torch.nn.Module):
    """
    Target-lag autocorrelation HR loss.

    For target HR, read the ACF at the target RR lag L* = fs*60/HR (Gaussian
    window of ±rel_width) and require:
        ACF(L*)   high  -> signal repeats every L*        (rules out HR/2 and wrong HR)
        ACF(L*/2) low   -> signal does NOT repeat at L*/2  (rules out 2×HR)
    No argmax, so no harmonic bias. Verified on synthetic ECG: the minimum
    over candidate targets is the true HR at 50/75/110/150 bpm.

    Only samples with t < t_gate (x0 estimate is clean enough) and a valid
    target (hr_target > 0; CFG-dropped samples use -1) contribute.

    Returns (loss, hr_est) — hr_est is a detached estimate for logging only.
    """

    def __init__(self, fs=500.0, hr_min=30.0, hr_max=200.0, softmax_temp=None,
                 t_gate=0.2, rel_width=0.04):
        super().__init__()
        self.fs = fs
        self.hr_min = hr_min
        self.hr_max = hr_max
        self.t_gate = t_gate
        self.rel_width = rel_width
        self.lag_min = int(fs * 60.0 / hr_max)
        self.lag_max = int(fs * 60.0 / hr_min)

    def _window_mean(self, acf, center):
        T = acf.shape[-1]
        lags = torch.arange(T, device=acf.device, dtype=acf.dtype)[None, :]
        c = center[:, None]
        w = torch.exp(-0.5 * ((lags - c) / (self.rel_width * c)) ** 2)
        return (w * acf).sum(-1) / (w.sum(-1) + 1e-8)

    @torch.no_grad()
    def estimate_hr(self, ecg):
        """Highest ACF peak in the physiological range, corrected for the
        2×RR harmonic. Detached; for logging only."""
        acf = _normalised_acf(ecg.squeeze(1))
        T = acf.shape[-1]
        hi = min(self.lag_max, T - 1)
        lag = acf[:, self.lag_min:hi].argmax(dim=-1) + self.lag_min
        half = (lag // 2).clamp(min=self.lag_min)
        half_val = acf.gather(1, half[:, None]).squeeze(1)
        peak_val = acf.gather(1, lag[:, None]).squeeze(1)
        use_half = (lag // 2 >= self.lag_min) & (half_val > 0.8 * peak_val)
        lag = torch.where(use_half, half, lag)
        return (60.0 * self.fs / lag.float()).clamp(self.hr_min, self.hr_max)

    def forward(self, ecg, hr_target, t_normalized, weight=1.0):
        hr_target = hr_target.float()
        valid = (t_normalized.float() < self.t_gate) & (hr_target > 0)
        hr_est = self.estimate_hr(ecg)
        if not bool(valid.any()):
            return ecg.float().sum() * 0.0, hr_est

        acf = _normalised_acf(ecg.squeeze(1))
        L = self.fs * 60.0 / hr_target.clamp(self.hr_min, self.hr_max)
        per_sample = (1.0 - self._window_mean(acf, L)) + F.relu(self._window_mean(acf, L / 2))
        v = valid.float()
        loss = (per_sample * v).sum() / v.sum()
        return weight * loss, hr_est
