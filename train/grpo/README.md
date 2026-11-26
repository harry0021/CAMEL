# CAMEL: GRPO Policy Optimization (`grpo/`)

Supplementary code for **CAMEL** (the **Qwen3-VL-8B-Instruct** GRPO pipeline; Qwen3.5-9B/27B used a similar GRPO setup with backbone-specific configurations, not included here). `train_examples.jsonl` is an example we include: 55 training questions, five per motif family. It is not the full training set. Each round's full `train.parquet` is produced by `../gen/run_gen_train.sh`.

## Files

- `run_grpo_qwen3vl_8b.sh`: Two-node 8-GPU VERL GRPO launch script (`train_batch_size=8`, `rollout.n=8`, `lr=1e-6`, `clip_ratio=0.2`, `kl_coef=0.02`, `nframes=32`).
- `reward_mcq.py`: Format-verified reward (`compute_score_analyze_answer`). Returns 1 only when an `Analyze:` section appears before an `Answer:` line and the letter on that line matches the reference option; missing either part, the wrong order, or a wrong letter returns 0, with no fallback to a bare letter elsewhere.
- `train_examples.jsonl`: CAMEL example only. 55 training samples (5 per motif family), illustrating the schema of `train.parquet`. Not the full training set.

## Usage

```bash
ROUND=2 \
MODEL_PATH=/path/to/prev_round_ckpt \
GRPO_DATA=../gen/outputs/train/selfevo-vl8b-r2 \
bash run_grpo_qwen3vl_8b.sh
```
