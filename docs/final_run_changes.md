# Final Run — Changes and Rationale

These are the changes since the Run 6 draft. Each one was found by reading the code and confirmed with a numerical check on CPU. The regression tests are in `src/tests/test_final_run.py` (13 tests, CPU only):

```
python src/tests/test_final_run.py
```

## Bugs that would have sunk the run

| # | Problem (Run 6 draft) | Evidence | Fix |
|---|---|---|---|
| 1 | **Identity cross-attention could never learn.** The tokenizer's last layer and the gate were both zero-initialised, so the gate gradient was exactly 0. | All identity gradients were 0.0 at init and still 0.0 after 5 AdamW steps. | Only the gate is zero-initialised now (the IP-Adapter approach). `train_dit.py` logs `id-gate \|mean\|` every epoch and warns if it is still 0 after 5 epochs. |
| 2 | **The HR loss estimator under-read high heart rates.** The soft-argmax averaged the ACF peaks at RR, 2RR and 3RR. | Clean synthetic ECG read as 75→62, 110→77 and 160→86 bpm. Run 5b's generated HR mean was 54 bpm against 78 real. | Target-lag ACF loss: it requires a high ACF at the target RR lag and a low ACF at half that lag. Its minimum is the true HR at 50, 75, 110 and 150 bpm. |
| 3 | **`hr_variance_loss` had no gradient.** Its input was detached. | It added a constant of about 2.1 to Run 5b's train loss of 3.0. | Removed from training. |
| 4 | **The timestep and HR embeddings could barely tell inputs apart.** Values in [0,1] were fed to sinusoids designed for values up to about 1000. | t=0.10 vs 0.12 differed by 0.05 in L2 (9.9 when scaled). Only 17% of HR features changed noticeably between 30 and 200 bpm. | `t` and the normalised HR are multiplied by 1000 before embedding. |
| 5 | **Evaluation loaded the raw weights.** It read `ckpt['model']` and used `strict=False`. | | `load_dit_weights()` overlays the EMA shadow params and loads with `strict=True`. Used by `evaluate_dit.py` and `pipeline_v2.py`. |
| 6 | **CFG dropout corrupted the HR target.** It wrote 75 into `hr_batch`, and that same tensor was the HR loss target. The CFG "null" HR (75) was also identical to a real 75 bpm. | | The conditioning HR is now separate from the loss target. A learned null HR embedding (`hr = -1`) is used. Dropped samples are excluded from the HR and identity losses. |

## Data (format v2 — `download_all_datasets.py --process` reprocesses automatically)

- **PTB-XL and Chapman (about 89% of the data) used `context == future`.** The model was conditioned on its own target. v2 splits each 10 s record into a 5 s context and the following 5 s future.
- **PTB-XL was the 100 Hz version upsampled to 500 Hz**, so a QRS complex was only about 10 real samples. v2 uses `records500` (about 2.6 GB).
- **The leads were mixed.** MIT-BIH used MLII; PTB-XL and Chapman used lead I. v2 uses lead II, with MLII for MIT-BIH. Records 102 and 104 have no MLII and are skipped.
- **Normalisation is now per 5 s segment for every source.** MIT-BIH was previously normalised over the whole 30-minute record.
- **MIT-BIH resampling uses polyphase filtering** (no FFT edge ringing). Windows are 10 s with a 5 s stride, and record ids are saved.
- **HR labels now describe the future segment** (the generation target), not the context.
- **HR labelling uses a hybrid of ACF and beat counting.** Checked against the MIT-BIH cardiologist annotations (7 local records, 2520 segments):

| HR labelling | MAE | half/double-rate errors |
|---|---|---|
| ACF argmax (Run 5/6) | 3.33 bpm | 5.7% |
| Hybrid ACF + beat counting | **2.40 bpm** | **1.8%** |

  Most of the remaining errors are in record 106 (ventricular bigeminy).

## Training (`train_dit.py`)

- **Patient-disjoint split** via a deterministic hash of (source, patient id), shared by training, contrastive pretraining and evaluation (`src/data/ecg_sources.py`). The old split was by segment, so validation shared patients with training.
- **Validation uses EMA weights with fixed noise and timesteps**, so the result is deterministic. Model selection is based on the EMA model, which is the one that gets used.
- **Resume is complete:** the LR scheduler, best validation loss, patience counter and RNG state are all restored. `dit_ecg_last.pt` is written atomically every epoch, and `--resume auto` is the default.
- **Augmentation:**
  - Gain, noise and baseline wander are applied to the context only, because adding artifacts to the target teaches the generator to produce them.
  - The target gets a per-sample time warp, and its HR label is rescaled to match. The old version changed HR by up to ±10% without updating the label.
- **Logit-normal timestep sampling** (Esser et al. 2024, SD3) is the default. `--t_sampling uniform` is available for ablation.
- **Per-sample loss weighting by clarity `1 - t_i`.** The old weighting used the batch mean (always about 0.5). All losses are computed in fp32.
- **The output head runs in fp32**, because bf16 quantisation was larger than the sample-to-sample differences the derivative losses depend on.
- **Faster:**
  - Attention uses `need_weights=False`, which enables PyTorch's fused/flash attention.
  - `.item()` is no longer called on every micro-batch.
  - TF32 is enabled.
  - `torch.compile` is optional via `--compile`.
- **Soft-DTW is now the proper divergence**, and it is off by default (`--soft_dtw_weight 0`). It is untested at scale, so ablate it before turning it on.

## Identity encoder (`train_contrastive.py`)

- **SupCon with real patient ids.** The two views are the context and future of the same recording; previously the patient ids were never used.
- **Trains on the DiT training patients only**, and reports held-out Re-ID. The best encoder is saved.
- **Augmentation is batched on the GPU.**

## Evaluation (`evaluate_dit.py`)

- **Held-out patients only.** The identity comes from the context; the generated signal is compared with the real future segment.
- **Each sample is conditioned on its own HR**, and HR fidelity is reported per sample: MAE, share within 5 and 10 bpm, and the correlation between target and generated HR. The old "HR MAE" was |mean(real HR) − mean(generated HR)| with a fixed 82 bpm target.
- **Re-ID** asks each generated sample to retrieve its patient's real future segment. The real context→future ceiling is reported alongside.
- **FFD and MMD are reported with a real-vs-real baseline.** The default sample count is 1000, because 200 samples is too few for a 512-dimensional covariance.

## Before the long run

1. Run `./run_training.sh pilot` (25 DiT epochs on real data).
2. Check:
   - `id-gate |mean|` grows.
   - The validation flow loss falls.
   - `HR_corr_target_vs_generated` is above 0.
   - Re-ID is above chance.
   - Epoch time × 750 fits the GPU budget.
3. Then run `./run_training.sh dit` (or the full pipeline).

---

# Scale-up for the GPU cluster (format v3) — 2026-12-11

Goal changed from "fit the budget" to "best possible model". The cluster command is:

```bash
git clone https://github.com/Aspect022/CardioEquation.git && cd CardioEquation
cp .env.example .env      # add WANDB_API_KEY (optional)
bash run_all.sh           # setup → tests → smoke (DDP) → data → encoder → DiT → eval → report → local commit
```

`bash run_all.sh pilot` runs the same pipeline with 25 DiT epochs, and `bash run_all.sh smoke` runs setup, the tests, and a tiny synthetic DDP run. Every step resumes after a crash. The log goes to `logs/run_<mode>_<time>.log`, and the report goes to `outputs/eval_<mode>/REPORT.md`.

## Data (format v3; the files are re-processed automatically)

| Change | Why |
|---|---|
| **MIMIC-IV-ECG added** (open access, about 800k 10 s ECGs from about 160k patients) | About 10× more data. Patients have several ECGs, which gives real cross-session positives for SupCon and Re-ID. `USE_MIMIC=0` turns it off. |
| **Single-zip downloads** from PhysioNet (MIT-BIH, PTB-XL, Chapman, MIMIC) with wget/curl resume | The recursive wget made about 100k HTTP requests. |
| **Chapman "already downloaded" check fixed** | This database uses `.mat` signal files, not `.dat`, so the old check never passed and the full crawl ran on every run. The full 45,152 records are now used (the docs said 10,646). |
| **CPSC2018 removed from the default download** | It pointed at `challenge-2018`, which is the ~135 GB sleep database, not CPSC. |
| **Same filter for every source:** zero-phase 0.5–100 Hz band-pass plus 50/60 Hz notches | PTB-XL, Chapman and MIMIC are raw and carry baseline wander and mains hum. Without filtering, the generator spends capacity on artifacts. |
| **Quality gate:** more than 1% NaN, flat-line or saturation (more than 50% zero diffs), or \|z\| > 25 → rejected | Lead-off, pacer spikes and electrode pops. |
| **float16 storage, uncompressed `.npz`, parallel processing** | About 9 GB in RAM for the full set (instead of 18 GB) per DDP process. Data is cast to fp32 on the GPU. |

## Training

- **Multi-GPU DDP** (`torchrun`, chosen by `run_all.sh`). Each rank draws its own HR-balanced stream, gradient accumulation uses `no_sync`, validation is sharded and all-reduced, and checkpoints and W&B logging happen on rank 0 only.
- **Model sizes S/B/L/XL** and **`--patch_size`**. The default full run is DiT-ECG-L (about 460M parameters) with patch 5 (500 tokens): finer QRS detail, and the standard DiT scaling result that a smaller patch gives better samples.
- Defaults: global batch 1024, LR 1e-4, warmup 5k, at most 500 epochs, early-stopping patience 60, EMA 0.9999. The final evaluation uses 2000 held-out patients and the midpoint sampler.
- `HREmbedding` always routes through `torch.where`. Without that, the null embedding sometimes got no gradient, which crashes DDP, and the check caused a GPU sync.
- The contrastive encoder uses batch 1024. Re-ID is now **patient-level** (one recording per held-out patient), which matters once patients have several ECGs.

## Weights & Biases

- Set `WANDB_API_KEY` (plus optional `WANDB_ENTITY`/`WANDB_PROJECT`) in `.env`. It is never committed.
- All runs of one invocation share a W&B group: contrastive, DiT and evaluation.
- The DiT run id is saved in `<output_dir>/wandb_run_id.txt`, so a resumed run continues the same W&B run.
- With no key, W&B is disabled and TensorBoard still logs.

## HR labels — validation (kept as is)

| Labeller | MIT-BIH, all 46 records, vs cardiologist beats | MIMIC sample (393 ECGs) vs the machine's RR interval |
|---|---|---|
| ACF only | MAE 6.11, median 0.42 | MAE 3.91 |
| **Hybrid (in use)** | MAE 4.22, median 0.39, 84.8% within 5 bpm | **MAE 3.09**, 85.8% within 5 bpm |
| Beat counting only | **MAE 2.22**, 90.6% within 5 bpm | MAE 3.44 |

The errors are concentrated in arrhythmic MIT-BIH records (203, 208, 233, 232). Beat counting wins on MIT-BIH, but the hybrid wins on MIMIC, which is about 85% of the training data, so the hybrid is kept. Report HR metrics per source, and stratify by rhythm (sinus vs. not) in the paper.

---

# Unattended 4-day campaign (2026-12-11)

```bash
bash launch.sh          # detaches; asks for the .env.enc passphrase once; blocks system sleep
bash status.sh          # stage table, latest epoch per model, GPU/disk/RAM, last log lines
```

The campaign is a fresh identity encoder followed by DiT-ECG **B → L → XL**, one after another. Each model is evaluated on held-out patients and gets a report, plus a local git commit after every model.

| Failure | What happens |
|---|---|
| GPU out of memory | The micro batch is measured at start-up, counting optimizer, EMA and DDP memory. If an OOM still happens, the run restarts with half the micro batch and more accumulation, so the global batch stays 1024. |
| Host RAM exhausted (OOM-killer) | Restart with 60% of patients (deterministic), and data-loader workers set to 0. |
| Shared-memory / data-loader crash | Restart with `num_workers 0`. |
| Hung process (NCCL, deadlock) | A collective now times out after 30 min. A watchdog also kills any training that prints nothing for 3 h. Both cases resume from the last epoch. |
| NaN/Inf gradients | The step is skipped. After 200 skips the run restarts from the last checkpoint. |
| Any other crash | Up to 8 resumed attempts per model. If all fail, the campaign moves on to the next model. |
| Time | Each model gets a share of the remaining time, proportional to its FLOPs. Training measures its epoch time and fits the epoch count and cosine LR to its deadline. Unused time rolls over to the next model. |
| Disk | Periodic snapshots hold EMA weights only, and only the newest 3 are kept. A failed save warns and training continues. MIMIC raw files are deleted after processing. MIMIC is skipped if less than 180 GB is free. |
| MIMIC download slow or failing | Runs in the background with 3 retries and a 24 h cap; otherwise training goes ahead without it. The CAMPAIGN_HOURS budget starts only once the data is ready. |
| Encoder fails | Retries with batch 1024 → 512 → 256. If all fail, the DiTs train without identity conditioning (recorded in the status). |
| Multi-GPU fails in smoke | The campaign falls back to 1 GPU. |
| W&B down or no key | Logging failures are ignored; TensorBoard and local logs continue. |

The W&B key travels as `.env.enc` (AES-256-CBC, PBKDF2-SHA256, 600k iterations), created with `bash scripts/encrypt_env.sh` on the dev machine. Only the ciphertext is committed.
