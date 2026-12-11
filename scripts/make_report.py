"""
Aggregate a training campaign into one Markdown report.

    python scripts/make_report.py <campaign_run_dir> <campaign_output_dir> [log_path]

Reads, per model size: <run_dir>/dit_<size>/{DONE.json,train_config.json,dit_ecg_best.pt}
and <output_dir>/<size>/clinical_results.json. Missing pieces are reported as such
(the report is written after every model, so a partial campaign still has one).
"""
import glob
import json
import os
import sys
import time


def load_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def fmt(v, nd=4):
    if v is None:
        return '—'
    if isinstance(v, float):
        return f'{v:.{nd}f}'
    return str(v)


def main():
    run_dir, out_dir = sys.argv[1], sys.argv[2]
    log = sys.argv[3] if len(sys.argv) > 3 else ''
    os.makedirs(out_dir, exist_ok=True)
    sizes = [os.path.basename(p)[4:] for p in sorted(glob.glob(os.path.join(run_dir, 'dit_*')))
             if os.path.isdir(p) and not p.endswith('preflight')]
    order = {'S': 0, 'B': 1, 'L': 2, 'XL': 3}
    sizes.sort(key=lambda s: order.get(s, 9))

    status = load_json(os.path.join(run_dir, 'status.json')) or {}
    enc = load_json(os.path.join(run_dir, 'encoder.json')) or {}

    lines = [f'# CardioEquation campaign report — {os.path.basename(run_dir)}', '',
             f'Updated {time.strftime("%Y-%m-%d %H:%M:%S")}' + (f' — log `{log}`' if log else ''), '']
    if status:
        lines += ['## Status', '', '| Stage | State | Note |', '|---|---|---|']
        for k, v in status.items():
            lines.append(f'| {k} | {v.get("state", "")} | {v.get("note", "")} |')
        lines.append('')
    if enc:
        lines += [f'Identity encoder: {enc}', '']

    lines += ['## Models', '',
              '| Model | Params | Epochs | Opt. steps | Micro × accum × GPUs | Best Val(EMA) | '
              'Re-ID top-1 | HR MAE (bpm) | HR within 5 bpm | HR corr | FFD (gen) | FFD (real baseline) |',
              '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for s in sizes:
        d = load_json(os.path.join(run_dir, f'dit_{s}', 'DONE.json')) or {}
        cfg = load_json(os.path.join(run_dir, f'dit_{s}', 'train_config.json')) or {}
        r = load_json(os.path.join(out_dir, s, 'clinical_results.json')) or {}
        params = f'{d["n_params"] / 1e6:.1f}M' if d.get('n_params') else '—'
        mb = (f'{d.get("micro_batch")} × {d.get("accum_steps")} × {d.get("world_size")}'
              if d else (f'{cfg.get("batch_size")} × {cfg.get("accum_steps")} × {cfg.get("world_size")}' if cfg else '—'))
        lines.append(f'| DiT-ECG-{s} | {params} | {fmt(d.get("epochs_trained"))} | {fmt(d.get("global_step"))} | {mb} | '
                     f'{fmt(d.get("best_val_loss"), 5)} | {fmt(r.get("ReID_top1"))} | {fmt(r.get("HR_MAE_per_sample"), 2)} | '
                     f'{fmt(r.get("HR_within_5bpm"))} | {fmt(r.get("HR_corr_target_vs_generated"))} | '
                     f'{fmt(r.get("FFD_gen_vs_real"), 2)} | {fmt(r.get("FFD_real_vs_real_baseline"), 2)} |')
    lines += ['', 'Re-ID chance level and real-data ceilings are in each model\'s `clinical_results.json`.',
              'Data split: patient-disjoint hash split (10% of patients held out), identical for every model.']
    out = os.path.join(out_dir, 'REPORT.md')
    with open(out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f'\nReport: {out}')


if __name__ == '__main__':
    main()
