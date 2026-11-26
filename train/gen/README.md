# CAMEL: ST-KG Construction, Capability Diagnosis & Deficit-Guided Question Generation (`gen/`)

Supplementary code for **CAMEL** (the **Qwen3-VL-8B-Instruct** pipeline; Qwen3.5-9B/27B used a similar method with backbone-specific pools and configurations, not included here). Motif families are stored under long names (`detail`, `count_far`, `act_after`, …); `selfevo/family_mapping.json` is the mapping file that translates each code name to the abbreviation used in the paper (`det`, `wcnt`, `post`, …), with its tier and meaning. The file shipped at `data/selfevo_val.jsonl` is an example we include: 33 validation questions, three per motif family. It is not the full frozen diagnostic set. Running `run_build_val.sh` replaces it with the full set built from the videos passed with `LIST` (200 held-out videos in the paper).

This directory implements the closed-loop data engine over that diagnostic set and the disjoint unlabeled training videos passed to it (600 in the paper):

1. **`run_build_val.sh` (Build $\mathcal{D}_{\mathrm{val}}$, run once before Round 1)**: Constructs ST-KGs on the held-out validation videos given by the caller (`LIST=/path/to/val_videos.json`), samples and 0-frame blind-probes all 11 motif families, and exports the full frozen validation set to `data/selfevo_val.jsonl`, replacing the 33 shipped examples.
2. **`run_eval_val.sh` (Evaluate on $\mathcal{D}_{\mathrm{val}}$, run before each round $t$)**: Evaluates the current policy $\pi_{\theta}^{(t-1)}$ on `data/selfevo_val.jsonl` (`eval_selfevo_local.py`) to obtain per-family accuracies (`result_aligned.jsonl`), then invokes `selfevo.rsi_from_val` to compute 11-family deficit weights $w_f^{(t)} = \max(0.05,\, 1 - c_f^{(t-1)})$, per-video ST-KG extraction caps, and target round quotas $Q_f^{(t)}$ (`val_guidance.json`).
3. **`run_gen_train.sh` (Deficit-guided training synthesis, run each round $t$)**: Reads `val_guidance.json` *before* question generation to steer ST-KG subgraph extraction (`selfevo.run_smoke_parallel --rsi` and `selfevo.bench_gap --rsi`) on the training videos given by the caller (`LIST=/path/to/train_videos.json`), applies the 3-rollout 0-frame blind probe (`selfevo.filter_bench_gap --probe`), and compiles the quota-balanced training set `train.parquet` (`selfevo.build_o3_train`).

## Usage

All commands below are run from this `gen/` directory. `LIST` is required by Steps 1 and 3: a JSON file with a `videos` array whose entries carry `video_uid` and `video_path`. A vLLM server serving the current policy must be running at `API` (default `http://127.0.0.1:8000/v1`); for Step 3, `MODEL` must name that served pre-update policy (the base model in Round 1, the previous round's checkpoint afterwards).

```bash
# Step 1 (Run once): Build the frozen validation set D_val (data/selfevo_val.jsonl)
LIST=/path/to/val_videos.json bash run_build_val.sh

# Step 2 (Run before each round): Evaluate policy on D_val -> produce val_guidance.json
# Arguments: served_model_name, output_root, sample ("" = all), num_frames, num_processes, max_tokens
bash run_eval_val.sh Qwen3-VL-8B-Instruct ./outputs/results/r1 "" 32 250 65536

# Step 3 (Run each round): Generate val-guided training set (train.parquet)
LIST=/path/to/train_videos.json bash run_gen_train.sh 2 ./outputs/results/r1
```
