"""
CardioEquation V2: Download All Required Datasets
====================================================
Downloads and prepares all datasets needed for training.

Run this ONCE on the GPU server before starting training.
It will download everything to the data/ folder.

Usage:
    python download_all_datasets.py              # Download everything
    python download_all_datasets.py --mitbih      # Only MIT-BIH
    python download_all_datasets.py --ptbxl       # Only PTB-XL
    python download_all_datasets.py --chapman     # Only Chapman-Shaoxing
    python download_all_datasets.py --cpsc        # Only CPSC2018
    python download_all_datasets.py --process     # Only process (skip download)

Estimated Download Sizes:
    MIT-BIH:          ~100 MB  (48 records, 30 min each, 360 Hz, 2 leads)
    PTB-XL:           ~2.5 GB  (21,837 records, 10s each, 500 Hz, 12 leads)
    Chapman-Shaoxing: ~1.0 GB  (10,646 records, 10s each, 500 Hz, 12 leads)
    CPSC2018:         ~4.0 GB  (6,877 records, 10s each, 500 Hz, 12 leads)

Total: ~7.6 GB disk space needed
"""

import os
import sys
import argparse
import time
import numpy as np

# ─── Constants ──────────────────────────────────────────────────────

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')

# MIT-BIH: All 48 records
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
CPSC_DIR = os.path.join(DATA_DIR, 'cpsc2018')


def download_mitbih():
    """
    Download the full MIT-BIH Arrhythmia Database (48 records).
    Source: PhysioNet (physionet.org/content/mitdb/1.0.0/)
    """
    import wfdb

    os.makedirs(MITBIH_DIR, exist_ok=True)
    print("=" * 60)
    print("📥 Downloading MIT-BIH Arrhythmia Database")
    print(f"   Target: {MITBIH_DIR}")
    print(f"   Records: {len(MITBIH_RECORDS)}")
    print("=" * 60)

    downloaded = 0
    skipped = 0
    failed = []

    for rec in MITBIH_RECORDS:
        hea_file = os.path.join(MITBIH_DIR, f'{rec}.hea')
        dat_file = os.path.join(MITBIH_DIR, f'{rec}.dat')

        if os.path.exists(hea_file) and os.path.exists(dat_file):
            skipped += 1
            continue

        try:
            print(f"   Downloading record {rec}...", end=' ', flush=True)
            wfdb.dl_database('mitdb', MITBIH_DIR, records=[rec])
            downloaded += 1
            print("✅")
        except Exception as e:
            failed.append(rec)
            print(f"❌ ({e})")

    print(f"\n   Result: {downloaded} downloaded, {skipped} already existed, {len(failed)} failed")
    if failed:
        print(f"   ⚠️  Failed records: {failed}")
        print(f"   Try again or download manually from: https://physionet.org/content/mitdb/1.0.0/")

    return len(failed) == 0


def _count_hea_files(directory):
    """Count .hea files recursively in a directory."""
    count = 0
    if os.path.exists(directory):
        for root, dirs, files in os.walk(directory):
            count += sum(1 for f in files if f.endswith('.hea'))
    return count


def download_ptbxl():
    """
    Download PTB-XL dataset (21,837 12-lead ECGs, 18,885 patients).
    Source: PhysioNet (physionet.org/content/ptb-xl/1.0.3/)

    Uses wget (not wfdb) for reliable downloads. Only downloads:
    - ptbxl_database.csv (metadata)
    - records500/ (500 Hz records, ~2.6 GB). The 100 Hz set is NOT sufficient:
      a QRS complex is only ~10 samples at 100 Hz, so upsampled LR records
      have blurred QRS morphology.
    """
    import subprocess
    import urllib.request

    os.makedirs(PTBXL_DIR, exist_ok=True)
    print("=" * 60)
    print("📥 Downloading PTB-XL Dataset")
    print(f"   Target: {PTBXL_DIR}")
    print(f"   Size: ~2.6 GB (21,799 records, 12-lead, 500 Hz)")
    print("=" * 60)

    csv_path = os.path.join(PTBXL_DIR, 'ptbxl_database.csv')
    success = True

    # Step 1: Download CSV metadata
    if not os.path.exists(csv_path):
        print("   📝 Downloading ptbxl_database.csv...")
        csv_url = 'https://physionet.org/files/ptb-xl/1.0.3/ptbxl_database.csv'
        try:
            urllib.request.urlretrieve(csv_url, csv_path)
            print(f"   ✅ CSV downloaded ({os.path.getsize(csv_path) // 1024} KB)")
        except Exception as e:
            print(f"   ❌ CSV download failed: {e}")
            success = False
    else:
        print("   ✅ CSV already exists, skipping.")

    # Step 2: Download 500 Hz records via wget
    lr_dir = os.path.join(PTBXL_DIR, 'records500')
    existing_count = _count_hea_files(lr_dir)

    if existing_count > 20000:
        print(f"   ✅ 500 Hz records already downloaded ({existing_count} records), skipping.")
    else:
        print(f"   📦 Downloading 500 Hz records via wget... (found {existing_count} existing)")
        print(f"   This may take 30-60 minutes...")
        # wget -r: recursive, -N: timestamping, -c: continue partial,
        # -np: no parent, -nH: no host dir, --cut-dirs=3: skip physionet.org/files/ptb-xl/1.0.3/
        result = subprocess.run([
            'wget', '-r', '-N', '-c', '-np', '-nH',
            '--cut-dirs=3',
            '-P', PTBXL_DIR,
            '-e', 'robots=off',
            '--no-verbose',
            'https://physionet.org/files/ptb-xl/1.0.3/records500/'
        ])

        lr_count = _count_hea_files(lr_dir)
        if lr_count > 15000:
            print(f"   ✅ Downloaded {lr_count} 500 Hz records")
        else:
            print(f"   ❌ Only got {lr_count} records (wget exit: {result.returncode})")
            success = False

    return success


def download_chapman():
    """
    Download Chapman-Shaoxing 12-lead ECG database (10,646 records).
    Source: PhysioNet (physionet.org/content/ecg-arrhythmia/1.0.0/)

    Uses wget (not wfdb) for reliable downloads.
    """
    import subprocess

    os.makedirs(CHAPMAN_DIR, exist_ok=True)
    print("=" * 60)
    print("📥 Downloading Chapman-Shaoxing ECG Database")
    print(f"   Target: {CHAPMAN_DIR}")
    print(f"   Size: ~1 GB (10,646 records, 12-lead, 500Hz)")
    print("=" * 60)

    # Check if already downloaded — must have BOTH .hea AND .dat files
    existing_hea = _count_hea_files(CHAPMAN_DIR)
    existing_dat = 0
    if os.path.exists(CHAPMAN_DIR):
        for root, dirs, files in os.walk(CHAPMAN_DIR):
            existing_dat += sum(1 for f in files if f.endswith('.dat'))
    if existing_hea > 5000 and existing_dat > 5000:
        print(f"   ✅ Chapman already downloaded ({existing_hea} .hea, {existing_dat} .dat), skipping.")
        return True
    elif existing_hea > 5000 and existing_dat < 1000:
        print(f"   ⚠️  Found {existing_hea} .hea but only {existing_dat} .dat files!")
        print(f"   📦 Re-downloading to get .dat signal files...")

    print(f"   📦 Downloading via wget... (found {existing_hea} .hea, {existing_dat} .dat)")
    print(f"   This may take 10-30 minutes...")
    # wget -r: recursive, -N: timestamping, -c: continue partial,
    # -np: no parent, -nH: no host dir, --cut-dirs=3: skip physionet.org/files/ecg-arrhythmia/1.0.0/
    result = subprocess.run([
        'wget', '-r', '-N', '-c', '-np', '-nH',
        '--cut-dirs=3',
        '-P', CHAPMAN_DIR,
        '-e', 'robots=off',
        '--no-verbose',
        'https://physionet.org/files/ecg-arrhythmia/1.0.0/'
    ])

    final_count = _count_hea_files(CHAPMAN_DIR)
    if final_count > 5000:
        print(f"   ✅ Downloaded {final_count} Chapman records")
        return True
    else:
        print(f"   ❌ Only got {final_count} records (wget exit: {result.returncode})")
        print(f"   Manual: wget -r -c -np https://physionet.org/files/ecg-arrhythmia/1.0.0/")
        return False


def download_cpsc2018():
    """
    Download CPSC2018 dataset (6,877 12-lead ECGs, 9 arrhythmia classes).
    Source: http://2018.icbeb.org/Challenge.html

    Note: CPSC2018 is hosted differently from PhysioNet datasets.
    We'll try the PhysioNet mirror first.
    """
    os.makedirs(CPSC_DIR, exist_ok=True)
    print("=" * 60)
    print("📥 Downloading CPSC2018 Dataset")
    print(f"   Target: {CPSC_DIR}")
    print(f"   Size: ~4 GB (6,877 records, 12-lead)")
    print("=" * 60)

    # Check if already downloaded
    existing_mats = [f for f in os.listdir(CPSC_DIR) if f.endswith('.mat')] if os.path.exists(CPSC_DIR) else []
    if len(existing_mats) > 1000:
        print(f"   ✅ CPSC2018 already downloaded ({len(existing_mats)} files), skipping.")
        return True

    try:
        import wfdb
        print("   Attempting PhysioNet mirror download...")
        # PhysioNet slug for CPSC2018 is 'challenge-2018'
        try:
            wfdb.dl_database('challenge-2018', CPSC_DIR)
        except Exception:
            wfdb.dl_database('cpsc2018', CPSC_DIR)
        print("   ✅ CPSC2018 download complete!")
        return True
    except Exception as e:
        print(f"   ⚠️  PhysioNet mirror failed: {e}")
        print(f"   Manual download required:")
        print(f"   1. Go to: http://2018.icbeb.org/Challenge.html")
        print(f"   2. Download the training data")
        print(f"   3. Extract to: {CPSC_DIR}")
        return False


# ─── Processing (format_version 2) ──────────────────────────────────
#
# Every processed file holds CONTIGUOUS (context, future) pairs from one
# recording — context = seconds 0-5, future = seconds 5-10 — resampled to
# 500 Hz, lead II (MLII for MIT-BIH), each 5 s segment z-normalised.
#
# Run 5/6 files used context == future for PTB-XL/Chapman (the model was
# conditioned on its own target), 100 Hz PTB-XL, and lead I. Files without
# format_version == 2 are reprocessed automatically.

FORMAT_VERSION = 2
SEG = 2500           # 5 s at 500 Hz
TARGET_FS = 500


def _needs_processing(output_file):
    if not os.path.exists(output_file):
        return True
    try:
        d = np.load(output_file)
        if 'format_version' in d.files and int(d['format_version']) == FORMAT_VERSION:
            print(f"   ✅ {os.path.basename(output_file)} is up to date "
                  f"(v{FORMAT_VERSION}, {len(d['context'])} pairs), skipping.")
            return False
    except Exception:
        pass
    print(f"   ♻️  {os.path.basename(output_file)} is an old format — reprocessing.")
    return True


def _zscore(x):
    sd = x.std()
    if not np.isfinite(sd) or sd < 1e-6:
        return None
    return ((x - x.mean()) / sd).astype(np.float32)


def _to_500hz(sig, fs):
    """Polyphase resampling (no FFT edge ringing)."""
    from math import gcd
    from scipy.signal import resample_poly
    fs = int(round(fs))
    if fs == TARGET_FS:
        return sig
    g = gcd(TARGET_FS, fs)
    return resample_poly(sig, TARGET_FS // g, fs // g)


def _pick_lead(record, preferred=('II', 'MLII')):
    names = [n.strip().upper() for n in record.sig_name]
    for want in preferred:
        if want in names:
            return names.index(want)
    return None


def _pair_from_signal(sig_500, start=0):
    """Split [start, start+10 s) into z-normalised (context, future) or None."""
    if len(sig_500) < start + 2 * SEG:
        return None
    seg = sig_500[start:start + 2 * SEG]
    if np.isnan(seg).any():
        seg = np.nan_to_num(seg, nan=0.0)
    c, f = _zscore(seg[:SEG]), _zscore(seg[SEG:])
    if c is None or f is None:
        return None
    return c, f


def process_mitbih_forecasting(stride_sec=5):
    """
    MIT-BIH -> contiguous 5 s context / 5 s future pairs (MLII, 500 Hz).
    Windows of 10 s with a 5 s stride. Saves record_ids for patient-disjoint
    splitting. Records without MLII (102, 104) are skipped for lead consistency.
    """
    import wfdb

    output_file = os.path.join(DATA_DIR, 'mitbih_forecasting.npz')
    print("=" * 60)
    print("⚙️  Processing MIT-BIH (MLII, 500 Hz, 5 s → 5 s pairs)")
    print("=" * 60)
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
            sig = _to_500hz(record.p_signal[:, lead].astype(np.float64), record.fs)
            n_before = len(ctx)
            for st in range(0, len(sig) - 2 * SEG + 1, stride):
                pair = _pair_from_signal(sig, st)
                if pair is not None:
                    ctx.append(pair[0]); fut.append(pair[1]); rids.append(int(rec))
            print(f"   {rec}: {len(ctx) - n_before} pairs")
        except Exception as e:
            print(f"   ⚠️  Error processing {rec}: {e}")

    if not ctx:
        print("   ❌ No MIT-BIH pairs produced.")
        return False
    np.savez_compressed(output_file, context=np.stack(ctx), future=np.stack(fut),
                        patient_ids=np.array(rids, dtype=np.int64),
                        format_version=FORMAT_VERSION, lead='MLII', fs=TARGET_FS)
    print(f"   💾 Saved {len(ctx)} pairs from {len(set(rids))} records → {output_file}")
    return True


def process_ptbxl():
    """
    PTB-XL -> one (context, future) pair per 10 s record: lead II, 500 Hz
    (records500). Real patient_ids are kept for patient-disjoint splits and
    supervised contrastive pre-training.
    """
    import pandas as pd
    import wfdb

    output_file = os.path.join(DATA_DIR, 'ptbxl_processed.npz')
    print("=" * 60)
    print("⚙️  Processing PTB-XL (lead II, 500 Hz, 5 s → 5 s pairs)")
    print("=" * 60)
    if not _needs_processing(output_file):
        return True

    csv_path = os.path.join(PTBXL_DIR, 'ptbxl_database.csv')
    if not os.path.exists(csv_path):
        print("   ❌ PTB-XL not downloaded yet. Run download first.")
        return False

    df = pd.read_csv(csv_path)
    ctx, fut, pids = [], [], []
    failed = missing = 0
    for idx, row in enumerate(df.itertuples(index=False)):
        rec_path = os.path.join(PTBXL_DIR, row.filename_hr)
        if not os.path.exists(rec_path + '.hea'):
            missing += 1
            continue
        try:
            record = wfdb.rdrecord(rec_path)
            lead = _pick_lead(record, ('II',))
            if lead is None:
                failed += 1
                continue
            sig = _to_500hz(record.p_signal[:, lead].astype(np.float64), record.fs)
            pair = _pair_from_signal(sig, 0)
            if pair is None:
                failed += 1
                continue
            ctx.append(pair[0]); fut.append(pair[1]); pids.append(int(row.patient_id))
        except Exception:
            failed += 1
        if (idx + 1) % 5000 == 0:
            print(f"   {idx + 1}/{len(df)} ... ({len(ctx)} ok, {failed} failed, {missing} missing)")

    if missing > len(df) * 0.1:
        print(f"   ⚠️  {missing} records500 files missing — is the 500 Hz download complete?")
    if not ctx:
        print("   ❌ No PTB-XL records processed.")
        return False
    np.savez_compressed(output_file, context=np.stack(ctx), future=np.stack(fut),
                        patient_ids=np.array(pids, dtype=np.int64),
                        format_version=FORMAT_VERSION, lead='II', fs=TARGET_FS)
    print(f"   💾 Saved {len(ctx)} pairs from {len(set(pids))} patients "
          f"({failed} failed, {missing} missing) → {output_file}")
    return True


def process_chapman():
    """Chapman-Shaoxing -> one (context, future) pair per record (lead II, 500 Hz)."""
    import wfdb

    output_file = os.path.join(DATA_DIR, 'chapman_processed.npz')
    print("=" * 60)
    print("⚙️  Processing Chapman-Shaoxing (lead II, 500 Hz, 5 s → 5 s pairs)")
    print("=" * 60)
    if not _needs_processing(output_file):
        return True
    if not os.path.exists(CHAPMAN_DIR):
        print("   ❌ Chapman-Shaoxing not downloaded yet.")
        return False

    hea_files = sorted(os.path.join(r, f) for r, _, fs in os.walk(CHAPMAN_DIR)
                       for f in fs if f.endswith('.hea'))
    print(f"   Found {len(hea_files)} records")
    ctx, fut, pids = [], [], []
    failed = 0
    for i, hea in enumerate(hea_files):
        try:
            record = wfdb.rdrecord(hea[:-4])
            lead = _pick_lead(record, ('II',))
            if lead is None:
                failed += 1
                continue
            sig = _to_500hz(record.p_signal[:, lead].astype(np.float64), record.fs)
            pair = _pair_from_signal(sig, 0)
            if pair is None:
                failed += 1
                continue
            ctx.append(pair[0]); fut.append(pair[1]); pids.append(i)  # one record per patient
        except Exception as e:
            failed += 1
            if failed <= 5:
                print(f"   ⚠️  {os.path.basename(hea)}: {e}")
        if (i + 1) % 5000 == 0:
            print(f"   {i + 1}/{len(hea_files)} ... ({len(ctx)} ok, {failed} failed)")

    if not ctx:
        print("   ❌ No Chapman records processed.")
        return False
    np.savez_compressed(output_file, context=np.stack(ctx), future=np.stack(fut),
                        patient_ids=np.array(pids, dtype=np.int64),
                        format_version=FORMAT_VERSION, lead='II', fs=TARGET_FS)
    print(f"   💾 Saved {len(ctx)} pairs ({failed} failed) → {output_file}")
    return True


def main():
    parser = argparse.ArgumentParser(description='Download CardioEquation datasets')
    parser.add_argument('--mitbih', action='store_true', help='Download MIT-BIH only')
    parser.add_argument('--ptbxl', action='store_true', help='Download PTB-XL only')
    parser.add_argument('--chapman', action='store_true', help='Download Chapman-Shaoxing only')
    parser.add_argument('--cpsc', action='store_true', help='Download CPSC2018 only')
    parser.add_argument('--process', action='store_true', help='Only process (skip download)')
    parser.add_argument('--all', action='store_true', help='Download everything (default)')
    args = parser.parse_args()

    # If no specific flag, download all
    download_all = not (args.mitbih or args.ptbxl or args.chapman or args.cpsc or args.process)

    os.makedirs(DATA_DIR, exist_ok=True)

    print("\n🫀 CardioEquation V2: Dataset Downloader")
    print("=" * 60)

    results = {}
    start = time.time()

    # Downloads
    if not args.process:
        if download_all or args.mitbih:
            results['mitbih_download'] = download_mitbih()

        if download_all or args.ptbxl:
            results['ptbxl_download'] = download_ptbxl()

        if download_all or args.chapman:
            results['chapman_download'] = download_chapman()

        if download_all or args.cpsc:
            results['cpsc_download'] = download_cpsc2018()

    # Processing
    if download_all or args.mitbih or args.process:
        print()
        results['mitbih_process'] = process_mitbih_forecasting()

    if download_all or args.ptbxl or args.process:
        print()
        results['ptbxl_process'] = process_ptbxl()

    if download_all or args.chapman or args.process:
        print()
        results['chapman_process'] = process_chapman()

    # Summary
    elapsed = time.time() - start
    print("\n" + "=" * 60)
    print(f"📊 Summary (took {elapsed:.0f}s):")
    for key, success in results.items():
        status = "✅" if success else "❌"
        print(f"   {status} {key}")

    if all(results.values()):
        print("\n✅ All datasets ready! You can start training.")
    else:
        print("\n⚠️  Some downloads failed. Check errors above.")
        print("   You can retry individual datasets with --mitbih, --ptbxl, --chapman, --cpsc")

    print(f"\n   Next step: python verify_datasets.py")


if __name__ == '__main__':
    main()
