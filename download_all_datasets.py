"""
CardioEquation: Download + process all datasets (format v3)
============================================================
Run on the GPU server. Every step is idempotent: finished downloads and
up-to-date processed files are skipped.

Usage:
    python download_all_datasets.py                 # all sources (download + process)
    python download_all_datasets.py --mitbih        # MIT-BIH only
    python download_all_datasets.py --ptbxl         # PTB-XL only
    python download_all_datasets.py --chapman       # Chapman-Shaoxing / Ningbo only
    python download_all_datasets.py --mimic         # MIMIC-IV-ECG only
    python download_all_datasets.py --process       # process whatever is downloaded
    python download_all_datasets.py --no_mimic      # all sources except MIMIC-IV-ECG

Sources (all open access on PhysioNet, single-file zip downloads):
    MIT-BIH Arrhythmia   ~77 MB    48 records x 30 min, 360 Hz (MLII)
    PTB-XL 1.0.3         ~1.8 GB   21,799 records x 10 s, 500 Hz, 18,869 patients
    Chapman/Ningbo 1.0.0 ~2.5 GB   45,152 records x 10 s, 500 Hz (one per patient)
    MIMIC-IV-ECG 1.0     ~34 GB    ~800,000 records x 10 s, 500 Hz, ~160,000 patients
                                   (~90 GB extracted)

Format v3 (each processed .npz):
    context, future   (N, 2500) float16   seconds 0-5 and 5-10 of one recording
    patient_ids       (N,) int64
    format_version = 3, lead, fs = 500
Preprocessing (identical for every source): lead II (MLII for MIT-BIH),
polyphase resampling to 500 Hz, zero-phase 0.5-100 Hz band-pass + 50/60 Hz
notch, quality gate (NaN, flat-line, saturation, spikes), per-5 s z-score.
"""

import argparse
import os
import shutil
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np

# ─── Constants ──────────────────────────────────────────────────────

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
DL_DIR = os.path.join(DATA_DIR, '_downloads')

MITBIH_RECORDS = [
    '100', '101', '102', '103', '104', '105', '106', '107', '108', '109',
    '111', '112', '113', '114', '115', '116', '117', '118', '119', '121',
    '122', '123', '124', '200', '201', '202', '203', '205', '207', '208',
    '209', '210', '212', '213', '214', '215', '217', '219', '220', '221',
    '222', '223', '228', '230', '231', '232', '233', '234'
]

MITBIH_DIR = os.path.join(DATA_DIR, 'mitbih_raw')
PTBXL_DIR = os.path.join(DATA_DIR, 'ptbxl')
CHAPMAN_DIR = os.path.join(DATA_DIR, 'chapman_shaoxing')
MIMIC_DIR = os.path.join(DATA_DIR, 'mimic_iv_ecg')

PN = 'https://physionet.org/static/published-projects'
ZIPS = {
    'mitbih': f'{PN}/mitdb/mit-bih-arrhythmia-database-1.0.0.zip',
    'ptbxl': f'{PN}/ptb-xl/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip',
    'chapman': f'{PN}/ecg-arrhythmia/a-large-scale-12-lead-electrocardiogram-database-for-arrhythmia-study-1.0.0.zip',
    'mimic': f'{PN}/mimic-iv-ecg/mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0.zip',
}

# AWS Open Data mirror (much faster than physionet.org). MIMIC-IV-ECG is NOT mirrored there.
S3 = {
    'mitbih': ('s3://physionet-open/mitdb/1.0.0/', []),
    'ptbxl': ('s3://physionet-open/ptb-xl/1.0.3/',
              ['--exclude', '*', '--include', 'records500/*',
               '--include', 'ptbxl_database.csv', '--include', 'scp_statements.csv']),
    'chapman': ('s3://physionet-open/ecg-arrhythmia/1.0.0/', []),
}
DL_CONNECTIONS = int(os.environ.get('DL_CONNECTIONS', '8'))   # parallel HTTP range requests per zip

FORMAT_VERSION = 3
SEG = 2500           # 5 s at 500 Hz
TARGET_FS = 500


# ─── Download helpers ───────────────────────────────────────────────

def _s3_sync(name, out_dir):
    """Fast path: `aws s3 sync --no-sign-request` from the AWS Open Data mirror.
    Returns True when the sync finished; False means "use the PhysioNet zip instead"."""
    if name not in S3 or os.environ.get('NO_S3') == '1':
        return False
    aws = shutil.which('aws')
    if not aws:
        print("   ℹ️  AWS CLI not found (pip install awscli) — using the PhysioNet zip")
        return False
    src, filters = S3[name]
    os.makedirs(out_dir, exist_ok=True)
    # Private config file: 64 parallel requests without touching the user's ~/.aws/config
    os.makedirs(DL_DIR, exist_ok=True)
    cfg = os.path.join(DL_DIR, 'aws_config')
    with open(cfg, 'w') as f:
        f.write('[default]\ns3 =\n    max_concurrent_requests = 64\n')
    env = dict(os.environ, AWS_EC2_METADATA_DISABLED='true', AWS_CONFIG_FILE=cfg)
    print(f"   ⚡ aws s3 sync {src} -> {out_dir}")
    for attempt in range(3):   # sync is incremental: a retry only fetches what is missing
        rc = subprocess.run([aws, 's3', 'sync', '--no-sign-request', '--only-show-errors',
                             src, out_dir] + filters, env=env).returncode
        if rc == 0:
            return True
        print(f"      aws s3 sync exited {rc} (attempt {attempt + 1}/3)")
        time.sleep(10)
    print("   ⚠️  S3 sync failed — falling back to the PhysioNet zip")
    return False


def _parallel_download(url, part, n_conn):
    """Download `url` into `part` with n_conn parallel HTTP range requests.
    Resumable: finished 64 MB chunks are recorded in <part>.chunks. Returns True on success."""
    import threading
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor
    ua = {'User-Agent': 'Wget/1.21'}
    req = urllib.request.Request(url, method='HEAD', headers=ua)
    with urllib.request.urlopen(req, timeout=60) as r:
        final_url, size = r.geturl(), int(r.headers.get('Content-Length') or 0)
        ranges_ok = r.headers.get('Accept-Ranges', '').lower() == 'bytes'
    if not size or not ranges_ok or n_conn <= 1:
        return False
    chunk = 64 << 20
    n_chunks = (size + chunk - 1) // chunk
    state = part + '.chunks'
    done = set()
    if os.path.exists(part) and os.path.getsize(part) == size and os.path.exists(state):
        done = {int(x) for x in open(state).read().split()}
    else:
        with open(part, 'wb') as f:
            f.truncate(size)
        open(state, 'w').close()
    lock = threading.Lock()
    t0, got = time.time(), [0]

    def fetch(i):
        a, b = i * chunk, min(size, (i + 1) * chunk) - 1
        for attempt in range(20):
            try:
                rq = urllib.request.Request(final_url, headers=dict(ua, Range=f'bytes={a}-{b}'))
                with urllib.request.urlopen(rq, timeout=120) as r:
                    if r.status != 206:
                        raise IOError(f'HTTP {r.status} (range not honoured)')
                    data = r.read()
                if len(data) != b - a + 1:
                    raise IOError(f'short read {len(data)}/{b - a + 1}')
                with lock:
                    with open(part, 'r+b') as f:
                        f.seek(a)
                        f.write(data)
                    with open(state, 'a') as f:
                        f.write(f'{i}\n')
                    got[0] += len(data)
                    k = len(done) + got[0] // chunk
                    if k % 16 == 0:
                        rate = got[0] / max(time.time() - t0, 1e-6) / 1e6
                        print(f"      {k}/{n_chunks} chunks | {rate:.1f} MB/s | "
                              f"ETA {(size - (len(done) * chunk + got[0])) / max(rate * 1e6, 1) / 60:.0f} min",
                              flush=True)
                return True
            except Exception as e:
                time.sleep(min(60, 5 * (attempt + 1)))
                last = e
        print(f"      chunk {i} failed: {last}")
        return False

    todo = [i for i in range(n_chunks) if i not in done]
    print(f"      {size / 1e9:.1f} GB, {len(todo)}/{n_chunks} chunks to fetch, {n_conn} connections")
    with ThreadPoolExecutor(n_conn) as ex:
        ok = all(ex.map(fetch, todo))
    if ok:
        os.remove(state)
    return ok


def _download(url, dest):
    """Resumable download: parallel range requests, else wget -c / curl -C - / urllib. Returns True on success."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part = dest + '.part'
    if os.path.exists(dest):
        return True
    print(f"   ⬇️  {url}\n      -> {dest}")
    try:
        if _parallel_download(url, part, DL_CONNECTIONS):
            if zipfile.is_zipfile(part):
                os.replace(part, dest)
                return True
            print("      ❌ downloaded file is not a valid zip — deleting it")
            os.remove(part)
            return False
    except Exception as e:
        print(f"      parallel download error: {e}")
    if os.path.exists(part + '.chunks'):
        print("      parallel download incomplete — the next attempt resumes it")
        return False
    for _ in range(5):  # retries; each attempt resumes the partial file
        if shutil.which('wget'):
            rc = subprocess.run(['wget', '-c', '-q', '--show-progress', '--tries=20',
                                 '--retry-connrefused', '--waitretry=10', '-O', part, url]).returncode
        elif shutil.which('curl'):
            rc = subprocess.run(['curl', '-L', '-C', '-', '--retry', '20', '--retry-delay', '10',
                                 '-o', part, url]).returncode
        else:
            import urllib.request
            try:
                urllib.request.urlretrieve(url, part)
                rc = 0
            except Exception as e:
                print(f"      urllib error: {e}")
                rc = 1
        if rc == 0 and os.path.exists(part) and zipfile.is_zipfile(part):
            os.replace(part, dest)
            return True
        print(f"      retrying (exit {rc}) ...")
        time.sleep(10)
    print(f"   ❌ Download failed: {url}")
    return False


def _extract(zip_path, out_dir, keep=None):
    """Extract a PhysioNet zip into out_dir, stripping the zip's single top-level folder.
    keep(rel_path) -> bool filters members."""
    print(f"   📦 Extracting {os.path.basename(zip_path)} -> {out_dir}")
    os.makedirs(out_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        tops = {i.filename.split('/', 1)[0] for i in infos}
        strip = (tops.pop() + '/') if len(tops) == 1 and all('/' in i.filename for i in infos) else ''
        n = 0
        for k, info in enumerate(infos):
            rel = info.filename[len(strip):]
            if not rel or (keep is not None and not keep(rel)):
                continue
            dst = os.path.join(out_dir, rel)
            if os.path.exists(dst) and os.path.getsize(dst) == info.file_size:
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with zf.open(info) as src, open(dst, 'wb') as f:
                shutil.copyfileobj(src, f, 1 << 20)
            n += 1
            if (k + 1) % 50000 == 0:
                print(f"      {k + 1:,}/{len(infos):,} members")
    print(f"   ✅ Extracted {n:,} files")


def _fetch(name, out_dir, keep=None, keep_zip=False):
    """Download + extract a dataset zip once; a marker file records completion."""
    marker = os.path.join(out_dir, '.extracted_ok')
    if os.path.exists(marker):
        print(f"   ✅ {name} already downloaded/extracted ({out_dir}), skipping.")
        return True
    if _s3_sync(name, out_dir):
        open(marker, 'w').write(time.strftime('%Y-%m-%d %H:%M:%S') + ' (s3)')
        return True
    zip_path = os.path.join(DL_DIR, os.path.basename(ZIPS[name]))
    if not _download(ZIPS[name], zip_path):
        return False
    try:
        _extract(zip_path, out_dir, keep)
    except zipfile.BadZipFile as e:
        print(f"   ❌ Corrupt zip ({e}); deleting it so the next run re-downloads.")
        os.remove(zip_path)
        return False
    open(marker, 'w').write(time.strftime('%Y-%m-%d %H:%M:%S'))
    if not keep_zip:
        os.remove(zip_path)
    return True


def _count(directory, ext):
    n = 0
    for _, _, files in os.walk(directory):
        n += sum(1 for f in files if f.endswith(ext))
    return n


def download_mitbih(keep_zip=False):
    print("=" * 60 + "\n📥 MIT-BIH Arrhythmia Database\n" + "=" * 60)
    have = [r for r in MITBIH_RECORDS
            if os.path.exists(os.path.join(MITBIH_DIR, r + '.hea'))
            and os.path.exists(os.path.join(MITBIH_DIR, r + '.dat'))]
    if len(have) == len(MITBIH_RECORDS):
        print(f"   ✅ All {len(have)} records present, skipping.")
        return True
    ok = _fetch('mitbih', MITBIH_DIR, keep_zip=keep_zip)
    return ok and all(os.path.exists(os.path.join(MITBIH_DIR, r + '.dat')) for r in MITBIH_RECORDS)


def download_ptbxl(keep_zip=False):
    print("=" * 60 + "\n📥 PTB-XL 1.0.3 (records500 + metadata)\n" + "=" * 60)
    keep = lambda rel: rel.startswith('records500/') or rel in ('ptbxl_database.csv', 'scp_statements.csv')
    ok = _fetch('ptbxl', PTBXL_DIR, keep=keep, keep_zip=keep_zip)
    n = _count(os.path.join(PTBXL_DIR, 'records500'), '.hea')
    print(f"   records500 headers: {n:,}")
    return ok and n > 20000


def download_chapman(keep_zip=False):
    print("=" * 60 + "\n📥 Chapman-Shaoxing / Ningbo (ecg-arrhythmia 1.0.0)\n" + "=" * 60)
    # NOTE: this database stores signals in WFDB-compatible .mat files, not .dat
    ok = _fetch('chapman', CHAPMAN_DIR, keep_zip=keep_zip)
    n_hea, n_mat = _count(CHAPMAN_DIR, '.hea'), _count(CHAPMAN_DIR, '.mat')
    print(f"   {n_hea:,} headers, {n_mat:,} .mat signal files")
    return ok and n_hea > 40000 and n_mat > 40000


def download_mimic(keep_zip=False):
    print("=" * 60 + "\n📥 MIMIC-IV-ECG 1.0 (~34 GB zip, ~90 GB extracted)\n" + "=" * 60)
    done = os.path.join(DATA_DIR, 'mimic_iv_ecg_processed.npz')
    if os.path.exists(done) and not _needs_processing(done):
        print("   ✅ Processed file already present — raw download not needed.")
        return True
    keep =lambda rel: rel.startswith('files/') or rel == 'record_list.csv'
    ok = _fetch('mimic', MIMIC_DIR, keep=keep, keep_zip=keep_zip)
    return ok and os.path.exists(os.path.join(MIMIC_DIR, 'record_list.csv'))


# ─── Signal processing (format v3) ──────────────────────────────────

_FILTERS = {}


def _filters():
    if not _FILTERS:
        from scipy.signal import butter, iirnotch, tf2sos
        sos = [butter(2, [0.5, 100.0], btype='bandpass', fs=TARGET_FS, output='sos')]
        for f0 in (50.0, 60.0):
            b, a = iirnotch(f0, Q=30.0, fs=TARGET_FS)
            sos.append(tf2sos(b, a))
        _FILTERS['sos'] = np.concatenate(sos)
    return _FILTERS['sos']


def _clean(sig):
    """Zero-phase 0.5-100 Hz band-pass + 50/60 Hz notch on a 500 Hz signal."""
    from scipy.signal import sosfiltfilt
    return sosfiltfilt(_filters(), sig)


def _to_500hz(sig, fs):
    """Polyphase resampling (no FFT edge ringing)."""
    from math import gcd
    from scipy.signal import resample_poly
    fs = int(round(fs))
    if fs == TARGET_FS:
        return sig
    g = gcd(TARGET_FS, fs)
    return resample_poly(sig, TARGET_FS // g, fs // g)


def _fill_nan(sig, max_frac=0.01):
    """Linear-interpolate sparse NaNs; None if more than max_frac are missing."""
    bad = ~np.isfinite(sig)
    if not bad.any():
        return sig
    if bad.mean() > max_frac:
        return None
    x = np.arange(len(sig))
    sig = sig.copy()
    sig[bad] = np.interp(x[bad], x[~bad], sig[~bad])
    return sig


def _segment_ok_zscore(x):
    """Quality gate + z-score of one 5 s segment; None if unusable."""
    sd = x.std()
    if not np.isfinite(sd) or sd < 1e-6:
        return None
    if np.mean(np.diff(x) == 0) > 0.5:          # flat-line / saturation / lead-off
        return None
    z = (x - x.mean()) / sd
    if np.abs(z).max() > 25:                     # pacing spikes / electrode pops
        return None
    return z.astype(np.float16)


def _pair_from_clean(sig_500, start=0):
    if len(sig_500) < start + 2 * SEG:
        return None
    seg = sig_500[start:start + 2 * SEG]
    c, f = _segment_ok_zscore(seg[:SEG]), _segment_ok_zscore(seg[SEG:])
    if c is None or f is None:
        return None
    return c, f


def _pick_lead(record, preferred=('II', 'MLII')):
    names = [n.strip().upper() for n in record.sig_name]
    for want in preferred:
        if want in names:
            return names.index(want)
    return None


def _record_pair(rec_path):
    """Worker: one 10 s 12-lead record -> (context, future) float16 pair or None."""
    import wfdb
    try:
        record = wfdb.rdrecord(rec_path)
        lead = _pick_lead(record, ('II',))
        if lead is None:
            return None
        sig = record.p_signal[:, lead].astype(np.float64)
        sig = _fill_nan(sig)
        if sig is None:
            return None
        sig = _clean(_to_500hz(sig, record.fs))
        return _pair_from_clean(sig, 0)
    except Exception:
        return None


def _parallel_pairs(paths, pids, label):
    """Run _record_pair over many records in parallel; returns stacked arrays."""
    workers = max(1, min(64, (os.cpu_count() or 2) - 1))
    ctx, fut, out_pids = [], [], []
    failed = 0
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, (res, pid) in enumerate(zip(ex.map(_record_pair, paths, chunksize=256), pids)):
            if res is None:
                failed += 1
            else:
                ctx.append(res[0]); fut.append(res[1]); out_pids.append(pid)
            if (i + 1) % 50000 == 0:
                print(f"   {label}: {i + 1:,}/{len(paths):,} ({len(ctx):,} ok, {failed:,} rejected) "
                      f"{time.time() - t0:.0f}s")
    print(f"   {label}: {len(ctx):,} pairs kept, {failed:,} rejected/failed ({workers} workers)")
    return ctx, fut, out_pids


def _needs_processing(output_file):
    if not os.path.exists(output_file):
        return True
    try:
        d = np.load(output_file)
        if 'format_version' in d.files and int(d['format_version']) == FORMAT_VERSION:
            print(f"   ✅ {os.path.basename(output_file)} is up to date "
                  f"(v{FORMAT_VERSION}, {len(d['context']):,} pairs), skipping.")
            return False
    except Exception:
        pass
    print(f"   ♻️  {os.path.basename(output_file)} is an old format — reprocessing.")
    return True


def _save(output_file, ctx, fut, pids, lead):
    # Uncompressed: these files are large and are re-read every run.
    np.savez(output_file, context=np.stack(ctx), future=np.stack(fut),
             patient_ids=np.asarray(pids, dtype=np.int64),
             format_version=FORMAT_VERSION, lead=lead, fs=TARGET_FS)
    print(f"   💾 Saved {len(ctx):,} pairs from {len(set(pids)):,} patients → {output_file}")


def process_mitbih_forecasting(stride_sec=5):
    """MIT-BIH -> contiguous 5 s / 5 s pairs (MLII). 10 s windows, 5 s stride.
    Records without MLII (102, 104) are skipped for lead consistency."""
    import wfdb
    output_file = os.path.join(DATA_DIR, 'mitbih_forecasting.npz')
    print("=" * 60 + "\n⚙️  Processing MIT-BIH (MLII, 500 Hz)\n" + "=" * 60)
    if not _needs_processing(output_file):
        return True
    ctx, fut, rids = [], [], []
    stride = int(stride_sec * TARGET_FS)
    for rec in MITBIH_RECORDS:
        rec_path = os.path.join(MITBIH_DIR, rec)
        if not os.path.exists(rec_path + '.hea'):
            continue
        try:
            record = wfdb.rdrecord(rec_path)
            lead = _pick_lead(record, ('MLII',))
            if lead is None:
                print(f"   ⏭️  {rec}: no MLII lead ({record.sig_name}) — skipped")
                continue
            sig = _fill_nan(record.p_signal[:, lead].astype(np.float64), max_frac=0.05)
            sig = _clean(_to_500hz(sig, record.fs))   # filter the whole record (no edge effects)
            n0 = len(ctx)
            for st in range(0, len(sig) - 2 * SEG + 1, stride):
                pair = _pair_from_clean(sig, st)
                if pair is not None:
                    ctx.append(pair[0]); fut.append(pair[1]); rids.append(int(rec))
            print(f"   {rec}: {len(ctx) - n0} pairs")
        except Exception as e:
            print(f"   ⚠️  Error processing {rec}: {e}")
    if not ctx:
        print("   ❌ No MIT-BIH pairs produced.")
        return False
    _save(output_file, ctx, fut, rids, 'MLII')
    return True


def process_ptbxl():
    import pandas as pd
    output_file = os.path.join(DATA_DIR, 'ptbxl_processed.npz')
    print("=" * 60 + "\n⚙️  Processing PTB-XL (lead II, records500)\n" + "=" * 60)
    if not _needs_processing(output_file):
        return True
    csv_path = os.path.join(PTBXL_DIR, 'ptbxl_database.csv')
    if not os.path.exists(csv_path):
        print("   ❌ PTB-XL not downloaded yet.")
        return False
    df = pd.read_csv(csv_path)
    paths = [os.path.join(PTBXL_DIR, f) for f in df['filename_hr']]
    ctx, fut, pids = _parallel_pairs(paths, df['patient_id'].astype(int).tolist(), 'PTB-XL')
    if not ctx:
        return False
    _save(output_file, ctx, fut, pids, 'II')
    return True


def process_chapman():
    output_file = os.path.join(DATA_DIR, 'chapman_processed.npz')
    print("=" * 60 + "\n⚙️  Processing Chapman-Shaoxing / Ningbo (lead II)\n" + "=" * 60)
    if not _needs_processing(output_file):
        return True
    if not os.path.exists(CHAPMAN_DIR):
        print("   ❌ Chapman-Shaoxing not downloaded yet.")
        return False
    hea = sorted(os.path.join(r, f[:-4]) for r, _, fs in os.walk(CHAPMAN_DIR)
                 for f in fs if f.endswith('.hea'))
    print(f"   Found {len(hea):,} records")
    # One record per patient in this database -> record index is the patient id
    ctx, fut, pids = _parallel_pairs(hea, list(range(len(hea))), 'Chapman')
    if not ctx:
        return False
    _save(output_file, ctx, fut, pids, 'II')
    return True


def process_mimic(max_records=0):
    import pandas as pd
    output_file = os.path.join(DATA_DIR, 'mimic_iv_ecg_processed.npz')
    print("=" * 60 + "\n⚙️  Processing MIMIC-IV-ECG (lead II)\n" + "=" * 60)
    if not _needs_processing(output_file):
        return True
    csv_path = os.path.join(MIMIC_DIR, 'record_list.csv')
    if not os.path.exists(csv_path):
        print("   ❌ MIMIC-IV-ECG not downloaded yet.")
        return False
    df = pd.read_csv(csv_path, usecols=['subject_id', 'path'])
    if max_records:
        df = df.iloc[:max_records]
    print(f"   {len(df):,} records from {df['subject_id'].nunique():,} patients")
    paths = [os.path.join(MIMIC_DIR, p) for p in df['path']]
    ctx, fut, pids = _parallel_pairs(paths, df['subject_id'].astype(int).tolist(), 'MIMIC')
    if not ctx:
        return False
    _save(output_file, ctx, fut, pids, 'II')
    if os.environ.get('CLEAN_RAW') == '1':
        # ~90 GB of raw WFDB files are no longer needed once the .npz exists.
        # Removing the marker makes a later reprocess re-download them.
        print("   🧹 CLEAN_RAW=1: deleting extracted MIMIC raw files")
        shutil.rmtree(os.path.join(MIMIC_DIR, 'files'), ignore_errors=True)
        try:
            os.remove(os.path.join(MIMIC_DIR, '.extracted_ok'))
        except OSError:
            pass
    return True


def main():
    ap = argparse.ArgumentParser(description='Download + process CardioEquation datasets')
    ap.add_argument('--mitbih', action='store_true')
    ap.add_argument('--ptbxl', action='store_true')
    ap.add_argument('--chapman', action='store_true')
    ap.add_argument('--mimic', action='store_true')
    ap.add_argument('--no_mimic', action='store_true', help='Skip MIMIC-IV-ECG (34 GB)')
    ap.add_argument('--process', action='store_true', help='Only process (skip downloads)')
    ap.add_argument('--download_only', action='store_true',
                    help='Download + extract only (no processed .npz is written, so a running training is unaffected)')
    ap.add_argument('--keep_zips', action='store_true', help='Keep zip files after extraction')
    ap.add_argument('--mimic_max_records', type=int, default=0, help='Debug: cap MIMIC records (0 = all)')
    args = ap.parse_args()

    picked = [s for s in ('mitbih', 'ptbxl', 'chapman', 'mimic') if getattr(args, s)]
    sources = picked or ['mitbih', 'ptbxl', 'chapman'] + ([] if args.no_mimic else ['mimic'])
    os.makedirs(DATA_DIR, exist_ok=True)
    print(f"\n🫀 CardioEquation dataset pipeline (format v{FORMAT_VERSION}) — sources: {sources}")

    dl = {'mitbih': download_mitbih, 'ptbxl': download_ptbxl,
          'chapman': download_chapman, 'mimic': download_mimic}
    proc = {'mitbih': process_mitbih_forecasting, 'ptbxl': process_ptbxl, 'chapman': process_chapman,
            'mimic': lambda: process_mimic(args.mimic_max_records)}
    results = {}
    t0 = time.time()
    for s in sources:
        if not args.process:
            results[f'{s}_download'] = dl[s](keep_zip=args.keep_zips)
        if not args.download_only:
            results[f'{s}_process'] = proc[s]()

    print("\n" + "=" * 60 + f"\n📊 Summary ({time.time() - t0:.0f}s):")
    for k, ok in results.items():
        print(f"   {'✅' if ok else '❌'} {k}")
    if not all(results.values()):
        print("\n⚠️  Some steps failed — re-run the same command to resume.")
        sys.exit(1)
    print("\n✅ All requested datasets ready." + (" (download only — processing happens in the next run)" if args.download_only else " Next: python src/data/precompute_hr.py"))


if __name__ == '__main__':
    main()
