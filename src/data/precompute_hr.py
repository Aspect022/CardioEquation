"""
GPU-Batched HR Precomputation for CardioEquation
==================================================
Run once before training to add HR labels to all .npz files.

Usage:
    python src/data/precompute_hr.py

Pipeline:
    1. Pan-Tompkins preprocessing via GPU conv1d (bandpass → derivative → square → integrate)
    2. FFT autocorrelation for dominant lag detection
    3. Convert lag → bpm, clamp to physiological range [30, 200]

Throughput: ~20k-50k segments/sec on GPU (~5-10s for 75k total)

References:
    - Research_report.md Part 3: Fast HR Precomputation
    - Pan & Tompkins (1985): real-time QRS detection
"""

import torch
import torch.nn.functional as F
import numpy as np
import math
import os
from pathlib import Path
from tqdm import tqdm


class GPUBatchedHRExtractor:
    """
    Extract heart rate from ECG segments using GPU-accelerated pipeline.

    Steps:
        1. Bandpass filter (5-15 Hz) to isolate QRS energy
        2. Derivative (5-point) to enhance QRS slopes
        3. Square to make all values positive
        4. Moving average integration (150ms window)
        5. FFT autocorrelation to find dominant RR interval
        6. Convert dominant lag to bpm
    """

    def __init__(self, fs=500.0, batch_size=512, hr_min=30.0, hr_max=200.0):
        self.fs = fs
        self.batch_size = batch_size
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.hr_min = hr_min
        self.hr_max = hr_max
        self._build_filters()

    def _build_filters(self):
        """Pre-build convolution kernels for Pan-Tompkins preprocessing."""
        # Bandpass filter: 5–15 Hz via FIR (Hamming window)
        n_taps = 33
        fc_low = 5.0 / (self.fs / 2)
        fc_high = 15.0 / (self.fs / 2)
        t = torch.linspace(-(n_taps // 2), n_taps // 2, n_taps)

        # sinc bandpass
        h_high = torch.sinc(2 * fc_high * t) * 2 * fc_high
        h_low = torch.sinc(2 * fc_low * t) * 2 * fc_low
        h_bp = (h_high - h_low) * torch.hamming_window(n_taps)
        h_bp = h_bp / h_bp.abs().sum()

        # Moving average integration window (150ms)
        win_size = int(0.15 * self.fs)  # 75 samples at 500Hz

        self.bp_weight = h_bp.view(1, 1, -1).to(self.device)
        self.int_weight = (torch.ones(win_size) / win_size).view(1, 1, -1).to(self.device)
        self.n_taps = n_taps
        self.win_size = win_size

    @torch.no_grad()
    def _preprocess(self, x):
        """Pan-Tompkins preprocessing: bandpass → derivative → square → integrate."""
        B, T = x.shape
        x3 = x.unsqueeze(1)  # (B, 1, T)

        # Step 1: Bandpass filter (5–15 Hz)
        x_bp = F.conv1d(x3, self.bp_weight, padding=self.n_taps // 2)[:, 0, :T]

        # Step 2: 5-point derivative (Pan-Tompkins)
        dk = torch.tensor(
            [-1., -2., 0., 2., 1.], device=self.device
        ).view(1, 1, -1) * (self.fs / 8.0)
        x_diff = F.conv1d(x_bp.unsqueeze(1), dk, padding=2)[:, 0, :]

        # Step 3: Square
        x_sq = x_diff ** 2

        # Step 4: Moving average integration
        x_integ = F.conv1d(
            x_sq.unsqueeze(1), self.int_weight, padding=self.win_size // 2
        )[:, 0, :T]

        return x_integ

    @torch.no_grad()
    def _fft_hr(self, x_integ):
        """FFT autocorrelation → dominant lag → bpm."""
        B, T = x_integ.shape

        # Zero-mean
        x_n = x_integ - x_integ.mean(dim=-1, keepdim=True)

        # FFT autocorrelation (Wiener-Khinchin)
        n_fft = 2 ** math.ceil(math.log2(2 * T - 1))
        X = torch.fft.rfft(x_n, n=n_fft)
        acf = torch.fft.irfft(X.real**2 + X.imag**2, n=n_fft)[:, :T]

        # Normalize by zero-lag
        acf = acf / (acf[:, 0:1].abs() + 1e-8)

        # Find peak in physiological RR range
        lag_min = int(self.fs * 60.0 / self.hr_max)  # ~150 samples for 200 bpm
        lag_max = min(int(self.fs * 60.0 / self.hr_min), T - 1)  # ~1000 for 30 bpm

        peak_lags = acf[:, lag_min:lag_max].argmax(dim=-1) + lag_min

        # Harmonic correction: with irregular rhythms the 2×RR peak can beat the
        # 1×RR peak. If the ACF at half the chosen lag is nearly as high, the
        # true RR is the half lag (classic pitch-detection octave check).
        for _ in range(2):
            half = peak_lags // 2
            ok = half >= lag_min
            # search ±10% around the half lag for the local max
            lo = (half.float() * 0.9).long().clamp(min=lag_min)
            hi = (half.float() * 1.1).long().clamp(max=lag_max - 1)
            idx = torch.arange(acf.shape[1], device=acf.device)[None, :]
            in_win = (idx >= lo[:, None]) & (idx <= hi[:, None])
            win_acf = acf.masked_fill(~in_win, -1e9)
            half_val, half_lag = win_acf.max(dim=-1)
            peak_val = acf.gather(1, peak_lags[:, None]).squeeze(1)
            use_half = ok & (half_val > 0.7 * peak_val)
            peak_lags = torch.where(use_half, half_lag, peak_lags)

        # Convert lag → HR (bpm)
        hr = (60.0 * self.fs / peak_lags.float()).clamp(self.hr_min, self.hr_max)

        return hr.cpu()

    def extract_dataset(self, ecg_array):
        """
        Extract HR for entire dataset.

        Args:
            ecg_array: (N, T) numpy array of ECG segments

        Returns:
            hr_labels: (N,) numpy array of HR values in bpm
        """
        N = ecg_array.shape[0]
        hr_all = np.zeros(N, dtype=np.float32)

        for start in tqdm(range(0, N, self.batch_size), desc="Extracting HR (GPU)"):
            end = min(start + self.batch_size, N)
            x = torch.from_numpy(ecg_array[start:end]).float().to(self.device)
            x_integ = self._preprocess(x)
            hr_acf = self._fft_hr(x_integ)
            x_edge = x_integ.clone()
            x_edge[:, :50] = 0   # filter edge transients create spurious peaks
            x_edge[:, -50:] = 0
            hr_peak = self._peak_hr(x_edge, refractory_s=0.3)
            # Hybrid: ACF is very accurate on regular rhythms; when it reads
            # ~half the beat-count rate (bigeminy / irregular rhythms, where the
            # ACF period is 2 beats), trust beat counting instead.
            # Validated vs MIT-BIH cardiologist annotations (7 records, 2520 segs):
            #   ACF only:  MAE 3.33 bpm, 5.7% half/double errors
            #   hybrid:    MAE 2.40 bpm, 1.8% half/double errors
            ratio = hr_acf / hr_peak
            use_peak = torch.isfinite(hr_peak) & (ratio > 0.4) & (ratio < 0.65)
            hr_all[start:end] = torch.where(use_peak, hr_peak, hr_acf).numpy()

        return hr_all

    @torch.no_grad()
    def _peak_hr(self, x_integ, refractory_s=0.25, rel_thresh=0.3):
        """
        Beat counting on the Pan-Tompkins envelope (batched):
        local maxima above rel_thresh × the segment's 98th-percentile envelope,
        separated by ≥ refractory_s. HR = 60 · (n−1) / (t_last − t_first).
        Returns NaN where fewer than 3 beats are found.

        Validated on MIT-BIH vs cardiologist annotations (see final_run_changes.md).
        """
        B, T = x_integ.shape
        k = int(refractory_s * self.fs) | 1
        pooled = F.max_pool1d(x_integ.unsqueeze(1), k, stride=1, padding=k // 2).squeeze(1)[:, :T]
        ref = torch.quantile(x_integ, 0.98, dim=1, keepdim=True)
        is_peak = (x_integ == pooled) & (x_integ > rel_thresh * ref)
        idx = torch.arange(T, device=x_integ.device).expand(B, T)
        n = is_peak.sum(dim=1)
        first = torch.where(is_peak, idx, torch.full_like(idx, T)).min(dim=1).values
        last = torch.where(is_peak, idx, torch.full_like(idx, -1)).max(dim=1).values
        span = (last - first).float()
        hr = 60.0 * self.fs * (n - 1).float() / span.clamp(min=1)
        hr = torch.where((n >= 3) & (span > 0), hr, torch.full_like(hr, float('nan')))
        hr = torch.where(torch.isfinite(hr), hr.clamp(self.hr_min, self.hr_max), hr)
        return hr.cpu()


def _as_2d(x):
    x = x.astype(np.float32)
    if x.ndim == 3:
        x = x[:, 0, :] if x.shape[1] == 1 else x[:, :, 0]
    return x[:, :2500]


def process_npz_file(npz_path, extractor):
    """
    Add HR labels to a processed .npz and save it back.

    Format v2 (context/future): writes hr_future (label for the GENERATION
    TARGET), hr_context, and hr_labels (= hr_future, back-compat).
    Legacy files (signals only): writes hr_labels from signals.
    Only the first 5 s (2500 samples) — what the model sees — is used.
    """
    p = Path(npz_path)
    if not p.exists():
        print(f"  ⏭️  Skipping {npz_path} (not found)")
        return
    with np.load(npz_path, allow_pickle=False) as data:  # closed before the atomic replace
        if 'hr_future' in data.files and os.environ.get('FORCE_HR') != '1':
            print(f"  ✅ {npz_path} already has hr_future (set FORCE_HR=1 to recompute)")
            return
        out = {k: data[k] for k in data.files}
    if 'future' in out and 'context' in out:
        print(f"\n📊 {npz_path}: future {out['future'].shape}, context {out['context'].shape}")
        hr_f = extractor.extract_dataset(_as_2d(out['future']))
        hr_c = extractor.extract_dataset(_as_2d(out['context']))
        out['hr_future'], out['hr_context'], out['hr_labels'] = hr_f, hr_c, hr_f
        print(f"   future HR: mean={hr_f.mean():.1f}, std={hr_f.std():.1f}, "
              f"range=[{hr_f.min():.0f}, {hr_f.max():.0f}] | "
              f"|future-context| median={np.median(np.abs(hr_f - hr_c)):.1f} bpm")
    else:
        key = 'signals' if 'signals' in out else next(iter(out))
        hr = extractor.extract_dataset(_as_2d(out[key]))
        out['hr_labels'] = hr
        print(f"   legacy file — hr_labels from '{key}': mean={hr.mean():.1f}, std={hr.std():.1f}")
    tmp = str(p) + '.tmp.npz'
    np.savez(tmp, **out)          # uncompressed (large files, re-read every run); atomic replace
    os.replace(tmp, str(p))
    print(f"   ✅ Saved → {npz_path}")


def _legacy_process_npz_file(npz_path, extractor):
    """(old implementation, unused)"""
    p = Path(npz_path)
    if not p.exists():
        print(f"  ⏭️  Skipping {npz_path} (not found)")
        return

    data = np.load(npz_path, allow_pickle=True)
    keys = list(data.keys())

    # Find the ECG signal key
    ecg_key = None
    for candidate in ['signals', 'context', 'ecg', 'data']:
        if candidate in keys:
            ecg_key = candidate
            break
    if ecg_key is None:
        ecg_key = keys[0]

    ecg = data[ecg_key].astype(np.float32)

    # Handle channel dim: (N, C, T) → (N, T) by taking lead I
    if ecg.ndim == 3:
        if ecg.shape[1] == 1:
            ecg = ecg[:, 0, :]
        elif ecg.shape[-1] == 1:
            ecg = ecg[:, :, 0]
        else:
            ecg = ecg[:, 0, :]  # Lead I

    print(f"\n📊 Processing {npz_path}: {ecg.shape}")
    hr = extractor.extract_dataset(ecg)
    print(f"   HR stats: mean={hr.mean():.1f}, std={hr.std():.1f}, "
          f"range=[{hr.min():.1f}, {hr.max():.1f}] bpm")

    # Save new npz with hr_labels added
    out = dict(data)
    out["hr_labels"] = hr
    np.savez_compressed(str(p), **out)
    print(f"   ✅ Saved with hr_labels → {npz_path}")


if __name__ == "__main__":
    import sys as _sys
    print("=" * 60)
    print("CardioEquation — GPU HR Precompute")
    print("=" * 60)

    extractor = GPUBatchedHRExtractor(fs=500.0, batch_size=512)
    print(f"Device: {extractor.device}")

    # Process all dataset files
    npz_files = _sys.argv[1:] or [
        "data/mitbih_forecasting.npz",
        "data/ptbxl_processed.npz",
        "data/chapman_processed.npz",
        "data/mimic_iv_ecg_processed.npz",
    ]

    for path in npz_files:
        process_npz_file(path, extractor)

    print("\n✅ All HR labels precomputed!")
