"""
Unified ECG data loading + patient-disjoint splits
====================================================
Single source of truth used by train_dit.py, train_contrastive.py and
evaluate_dit.py, so all three agree on:

  * which samples exist and how they are normalised (per-segment z-score),
  * which samples belong to the same patient / recording (group ids),
  * the train / val split (deterministic, PATIENT-DISJOINT, hash-based —
    no split file needs to be shipped between machines).

Expected file format (format_version 3, written by download_all_datasets.py):
    context      (N, 2500) float16   first 5 s of a recording
    future       (N, 2500) float16   the following 5 s of the same recording
    patient_ids  (N,)      int       patient (PTB-XL/Chapman) or record (MIT-BIH)
    hr_future    (N,)      float32   HR of `future` (written by precompute_hr.py)
    hr_context   (N,)      float32   HR of `context`

Legacy files (Run 5/6: `signals` only, or MIT-BIH without ids) still load,
with loud warnings, so nothing breaks before the data is reprocessed.
"""

import hashlib
import os

import numpy as np

SIGNAL_LEN = 2500

SOURCES = [
    ('mitbih', 'data/mitbih_forecasting.npz'),
    ('ptbxl', 'data/ptbxl_processed.npz'),
    ('chapman', 'data/chapman_processed.npz'),
    ('mimic', 'data/mimic_iv_ecg_processed.npz'),
]

# Signals are held in memory as float16 (z-scored, so |x| < 25 and the
# relative error ~5e-4 is far below the ECG noise floor). With MIMIC-IV-ECG
# the full set is ~900k pairs: 9 GB in fp16 vs 18 GB in fp32 — per process.
# Cast to float32 on the GPU (`.float()`) before use.
STORAGE_DTYPE = np.float16


def _fix_shape(x):
    """(N, T) / (N, 1, T) / (N, T, 1) -> (N, SIGNAL_LEN) (dtype preserved)."""
    x = np.asarray(x)
    if x.ndim == 3:
        x = x[:, 0, :] if x.shape[1] == 1 else x[:, :, 0]
    if x.shape[1] > SIGNAL_LEN:
        x = x[:, :SIGNAL_LEN]
    elif x.shape[1] < SIGNAL_LEN:
        x = np.pad(x, ((0, 0), (0, SIGNAL_LEN - x.shape[1])))
    return x


def zscore(x, out_dtype=STORAGE_DTYPE, chunk=65536):
    """Per-segment z-normalisation (all sources treated identically).
    Computed in float32 in chunks, stored as out_dtype (bounded peak memory)."""
    out = np.empty(x.shape, dtype=out_dtype)
    for i in range(0, len(x), chunk):
        c = x[i:i + chunk].astype(np.float32)
        mu = c.mean(axis=-1, keepdims=True)
        sd = c.std(axis=-1, keepdims=True)
        out[i:i + chunk] = (c - mu) / (sd + 1e-6)
    return out


def _is_val_group(source, gid, val_frac):
    """Deterministic patient-level assignment via hashing (stable across machines)."""
    h = hashlib.md5(f'{source}:{int(gid)}'.encode()).hexdigest()
    return (int(h[:8], 16) % 10_000) < int(val_frac * 10_000)


def load_source(name, path, verbose=True):
    """Load one .npz -> dict(context, future, hr, groups, legacy flags) or None."""
    if not os.path.exists(path):
        if verbose:
            print(f'   ⏭️  {name}: {path} not found — skipping')
        return None
    d = np.load(path, allow_pickle=False)
    keys = set(d.files)

    if 'context' in keys and 'future' in keys:
        context, future = _fix_shape(d['context']), _fix_shape(d['future'])
        self_recon = False
    elif 'signals' in keys:
        sig = _fix_shape(d['signals'])
        context, future = sig, sig.copy()
        self_recon = True
        if verbose:
            print(f'   ⚠️  {name}: LEGACY format (context == future). The model will learn to '
                  f'reconstruct the conditioning segment. Re-run download_all_datasets.py --process.')
    else:
        raise KeyError(f'{path}: expected context/future or signals, found {sorted(keys)}')

    N = len(context)

    # ── group ids (patient / record) ──
    if 'patient_ids' in keys:
        groups = d['patient_ids'].astype(np.int64)
    elif 'record_ids' in keys:
        groups = d['record_ids'].astype(np.int64)
    elif name == 'mitbih':
        # Legacy MIT-BIH npz: records were written sequentially with equal
        # segment counts per record (all records are 30:05 min long).
        n_rec = 48
        per = max(1, N // n_rec)
        groups = np.minimum(np.arange(N) // per, n_rec - 1).astype(np.int64)
        if verbose:
            print(f'   ⚠️  {name}: no record ids — inferred {n_rec} contiguous record blocks')
    else:
        groups = np.arange(N, dtype=np.int64)

    # ── HR labels (must describe `future`, the generation target) ──
    hr_is_future = True
    if 'hr_future' in keys:
        hr = d['hr_future'].astype(np.float32)
    elif 'hr_labels' in keys:
        hr = d['hr_labels'].astype(np.float32)
        hr_is_future = self_recon  # legacy labels were computed on context
        if verbose and not hr_is_future:
            print(f'   ⚠️  {name}: legacy hr_labels describe CONTEXT, not the target. '
                  f'Run: python src/data/precompute_hr.py')
    else:
        hr = np.full(N, np.nan, dtype=np.float32)
        if verbose:
            print(f'   ⚠️  {name}: no HR labels. Run: python src/data/precompute_hr.py')

    # Format v3 is already z-scored float16 at processing time: use it as-is
    # (re-normalising would double peak RAM in every DDP process).
    v3 = 'format_version' in keys and int(d['format_version']) >= 3 and context.dtype == STORAGE_DTYPE
    if not v3:
        context, future = zscore(context), zscore(future)
    return dict(
        context=context, future=future, hr=hr, groups=groups,
        self_recon=self_recon, hr_is_future=hr_is_future, n=N,
    )


def load_all(sources=SOURCES, verbose=True, include=None):
    """
    Load and concatenate all available sources.

    Returns dict with:
        context, future: (N, 2500) float32
        hr:              (N,) float32 (NaN where unknown)
        groups:          (N,) int64 — globally unique patient/record ids
        source:          (N,) int8 — index into `source_names`
        group_keys:      list of (source_name, local_gid) per sample (via arrays)
        source_names:    list[str]
    """
    out = {k: [] for k in ('context', 'future', 'hr', 'groups', 'local_groups', 'source')}
    names = []
    offset = 0
    for si, (name, path) in enumerate(sources):
        if include is not None and name not in include:
            continue
        s = load_source(name, path, verbose=verbose)
        if s is None:
            continue
        names.append(name)
        out['context'].append(s['context'])
        out['future'].append(s['future'])
        out['hr'].append(s['hr'])
        out['local_groups'].append(s['groups'])
        out['groups'].append(s['groups'] - s['groups'].min() + offset)
        out['source'].append(np.full(s['n'], len(names) - 1, dtype=np.int8))
        offset = int(out['groups'][-1].max()) + 1
        if verbose:
            print(f'   + {name}: {s["n"]:,} segments, {len(np.unique(s["groups"])):,} patients/records'
                  f'{"  [self-recon]" if s["self_recon"] else ""}')
    if not names:
        raise FileNotFoundError('No dataset files found (run from the project root).')
    res = {}
    for k in list(out):  # concatenate one key at a time, freeing the parts (bounded peak RAM)
        res[k] = np.concatenate(out.pop(k))
    res['source_names'] = names
    if verbose:
        print(f'   = Total: {len(res["context"]):,} segments, {len(np.unique(res["groups"])):,} groups')
    return res


def patient_split(data, val_frac=0.1):
    """
    Patient-disjoint split. Returns (train_idx, val_idx) as int64 arrays.
    Deterministic: depends only on (source name, local patient id).
    """
    names = data['source_names']
    src = data['source']
    lg = data['local_groups']
    keys = np.stack([src.astype(np.int64), lg.astype(np.int64)], axis=1)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    val_u = np.array([_is_val_group(names[int(s)], int(g), val_frac) for s, g in uniq], dtype=bool)
    is_val = val_u[inv.reshape(-1)]
    return np.where(~is_val)[0], np.where(is_val)[0]


def fill_missing_hr(hr, default=75.0):
    """Replace NaN HR labels (unknown) with a neutral default."""
    hr = hr.copy()
    bad = ~np.isfinite(hr)
    if bad.any():
        hr[bad] = default
    return hr
