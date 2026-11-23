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
