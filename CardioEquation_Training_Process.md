# CardioEquation V2 (Run 6) - Training Pipeline & Process Document

**Project:** CardioEquation
**Phase:** V2 (Run 6) - OT-CFM, Cross-Attention Identity, Soft-DTW
**Target Hardware:** NVIDIA A100 80GB Server

---

## 1. Overview
This document outlines the standard operating procedure for initializing, executing, and monitoring the generative AI pipeline for CardioEquation. The Run 6 architecture utilizes Optimal Transport Conditional Flow Matching (OT-CFM) alongside a generalized Identity Cross-Attention mechanism to synthesize highly accurate patient-specific ECG signals based on target heart rates.

## 2. Server Access & Navigation
Upon logging into the GPU server, navigate to the project directory containing the active codebase, and activate the dedicated Python virtual environment.

Execute the following commands to enter the workspace and activate the environment:
```bash
cd ~/Projects/Cardio/CardioEquation
source venv_v2/bin/activate
```
*(You should see `(venv_v2)` appear at the start of your terminal prompt indicating the environment is active).*

## 3. Pulling Latest Updates
Before starting the training, ensure the server has the latest optimizations and architectural updates synchronized from the central Git repository:

```bash
git pull origin main
```

## 4. Starting the Training Pipeline
The training process is orchestrated via an automated shell script that sequentially handles dataset verification, identity pre-training, and the main diffusion training.

To start the training as a persistent background process (so it continues running even if your SSH session disconnects), execute:

```bash
nohup ./run_training.sh > run6_training.log 2>&1 &
echo $! > run6_pid.txt
```

**What this does:**
1. `nohup ... &`: Runs the script in the background.
2. `> run6_training.log 2>&1`: Redirects all standard output and error messages to a highly-detailed log file.
3. `echo $! > run6_pid.txt`: Saves the Process ID (PID) of the training job so it can be cleanly terminated later if needed.

## 5. Monitoring the Training
Because the process runs in the background, you must monitor its output to ensure datasets are loading correctly and loss values are converging.

### A. Live Log Tracking
To view the live output of the training script in real-time, use the `tail` command. Press `Ctrl+C` to exit the live view (this will **not** stop the training).

```bash
tail -f run6_training.log
```

### B. Hardware (GPU) Monitoring
To verify that the NVIDIA A100 GPU is being properly utilized (aiming for healthy VRAM usage and volatile GPU-Util > 50% during the DiT phase), run the system management interface:

```bash
watch -n 2 nvidia-smi
```
*(Press `Ctrl+C` to exit).*

### C. Evaluation Metrics (Weights & Biases)
The deep learning pipeline is integrated with W&B. You can monitor the live loss curves, learning rates, and Soft-DTW temporal metrics via your web browser at your configured WandB project URL.

## 6. Pipeline Automatic Stages
Once started, the `run_training.sh` script autonomously manages three distinct stages over the course of several days:

*   **Stage 1: Dataset Orchestration.** Validates the presence of MIT-BIH, PTB-XL, and Chapman-Shaoxing datasets (totalling ~75,000 samples).
*   **Stage 2: Contrastive Pre-Training.** Pre-trains the Identity Encoder for ~200 epochs to map patient morphology into a robust latent space.
*   **Stage 3: Main DiT-ECG Training.** Kicks off the OT-CFM generative model training for 750 epochs using the extracted identities and HR labels.

## 7. Halting the Pipeline
Should you need to prematurely terminate the training job (e.g., to push an emergency code fix or change hyperparameters), run the following command to kill the tracked process:

```bash
kill $(cat run6_pid.txt)
```
