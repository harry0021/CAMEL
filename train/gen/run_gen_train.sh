#!/usr/bin/env bash
# Step 3 (Run Each Round): Deficit-Guided Training Question Generation on the
# training videos given by the caller (LIST=/path/to/train_videos.json), strictly
# disjoint from the validation list.
#
# Cooperation with run_eval_val.sh (Deficit-Guided Motif Synthesis):
#   Instead of generating questions with static caps and filtering post-hoc,
#   this script reads the previous round's validation evaluation result
#   (result_aligned.jsonl / val_guidance.json) BEFORE question generation:
#
#   1/4  Capability Diagnosis -> Routing Plan (selfevo.rsi_from_val):
#        Computes 11-family deficit weights w_f = max(0.05, 1 - acc_f),
#        deficit-scaled per-video ST-KG extraction caps, and target quotas Q_f.
#   2/4  Two-Pass ST-KG Construction & Val-Guided Core Motif Extraction:
#        Runs selfevo.run_smoke_parallel with --rsi ${VAL_GUIDANCE}, dynamically
#        expanding subgraph extraction budgets for weak families and contracting
#        mastered families, followed by the 3-rollout 0-frame blind probe.
#   3/4  Val-Guided Gap Motif Extraction & 0-Frame Blind Probing:
#        Runs selfevo.bench_gap with --rsi ${VAL_GUIDANCE} and
#        selfevo.filter_bench_gap --probe --val ${VAL_GUIDANCE}.
#   4/4  Quota-Guided Compilation, Scarce-Family Redistribution & VERL Export:
#        Runs selfevo.build_o3_train --val ${VAL_GUIDANCE} to fulfill Q_f
#        under budget M (default 1312), rebalance A-D letters within each family,
#        shuffle, and export train.parquet / val.parquet / selected.jsonl.
#
# Usage:
#   # Pass round number + previous round's val eval output dir (or result_aligned.jsonl):
#   LIST=/path/to/train_videos.json bash run_gen_train.sh 2 ./outputs/results/r1
#
#   # Or let VAL_RESULT auto-resolve from RESULTS_ROOT:
#   LIST=/path/to/train_videos.json bash run_gen_train.sh 1   # uses ${RESULTS_ROOT}/base
#   LIST=/path/to/train_videos.json bash run_gen_train.sh 2   # uses ${RESULTS_ROOT}/r1
# LIST is required (same format as in run_build_val.sh). MODEL must name the
# served pre-update policy for this round (the base model in Round 1, the
# previous round's checkpoint afterwards) at API.
set -euo pipefail

SELF=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROUND=${1:-${ROUND:-}}
if [[ ! "${ROUND}" =~ ^[0-9]+$ ]] || [[ "${ROUND}" -lt 1 ]]; then
  echo "usage: bash $0 <round> [val_eval_dir_or_result_jsonl] [train_out_dir]" >&2
  exit 2
fi

RESULTS_ROOT=${RESULTS_ROOT:-${SELF}/outputs/results}
if [ "${ROUND}" -eq 1 ]; then
  DEFAULT_VAL="${RESULTS_ROOT}/base"
else
  PREV=$((ROUND - 1))
  DEFAULT_VAL="${RESULTS_ROOT}/r${PREV}"
fi

VAL_RESULT=${2:-${VAL_RESULT:-${DEFAULT_VAL}}}
API=${API:-http://127.0.0.1:8000/v1}
MODEL=${MODEL:-Qwen3-VL-8B-Instruct}
MODEL_DIR=${MODEL//\//_}
LIST=${LIST:?LIST is required: path to a training video-list JSON with a videos array of video_uid/video_path entries}
VAL_LIST=${VAL_LIST:-}
QA=${QA:-${SELF}/outputs/qa}
OUT=${OUT:-${QA}/train-graphs-r${ROUND}}
GAP=${GAP:-${QA}/train-gap-r${ROUND}}
TRAIN_ROOT=${TRAIN_ROOT:-${SELF}/outputs/train}
TRAIN_OUT=${3:-${TRAIN_OUT:-${TRAIN_ROOT}/selfevo-vl8b-r${ROUND}}}
TOTAL=${TOTAL:-1312}
VIDEOS=${VIDEOS:-600}
export SELFEVO_VIDEO_ROOT="${VIDEO_ROOT:-${SELFEVO_VIDEO_ROOT:-${SELF}/data/datasets}}"

cd "$SELF"
export PYTHONPATH="${SELF}${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "${OUT}" "${GAP}" "${TRAIN_OUT}"

if [ ! -f "${LIST}" ]; then
  echo "missing ${LIST}" >&2
  exit 1
fi
if [ ! -e "${VAL_RESULT}" ]; then
  echo "missing validation evaluation result: ${VAL_RESULT}" >&2
  echo "Run run_eval_val.sh first, or pass the val result path as arg 2." >&2
  exit 1
fi

MODELS_JSON=$(curl -sS --max-time 20 "${API}/models" || true)
if ! echo "${MODELS_JSON}" | grep -q "${MODEL}"; then
  echo "vLLM at ${API} does not list model ${MODEL}" >&2
  echo "got: ${MODELS_JSON}" >&2
  exit 1
fi

VAL_GUIDANCE="${OUT}/val_guidance.json"

echo "==== Round ${ROUND} | model ${MODEL} -> dir ${MODEL_DIR} ===="
echo "==== 1/4  Val Diagnosis -> 11-Family Deficit Routing Plan (${VAL_GUIDANCE}) ===="
python3 -m selfevo.rsi_from_val \
  --result "${VAL_RESULT}" \
  --total "${TOTAL}" \
  --n-videos "${VIDEOS}" \
  --output "${VAL_GUIDANCE}"

echo "==== 2/4  ST-KG Construction & Val-Guided 8-Family Motif Extraction on ${LIST} ===="
python3 -m selfevo.run_smoke_parallel \
  --smoke-list "${LIST}" \
  --video-root "${SELFEVO_VIDEO_ROOT}" \
  --rsi "${VAL_GUIDANCE}" \
  --api-base "${API}" \
  --model "${MODEL}" \
  --output-root "${OUT}" \
  --image-mode file --video-workers 30 --workers 20 --timeout 600 \
  --resume --no-answer --no-evolve \
  || echo "WARN: some videos failed; continuing with the ones that finished" >&2

echo "==== 3/4  Val-Guided count_far / between / act_after Extraction + 0-Frame Blind Probe ===="
python3 -m selfevo.bench_gap \
  --root "o3=${OUT}/${MODEL_DIR}" \
  --rsi "${VAL_GUIDANCE}" \
  --out "${GAP}/questions.jsonl"

python3 -m selfevo.filter_bench_gap --probe \
  --src "${GAP}/questions.jsonl" \
  --kept "${GAP}/accepted.jsonl" \
  --dropped "${GAP}/dropped.jsonl" \
  --cache "${GAP}/probe_cache" \
  --val "${VAL_GUIDANCE}" \
  --api-base "${API}" \
  --model "${MODEL}"

echo "==== 4/4  Quota-Guided Compilation, Deficit Redistribution & VERL Export ===="
python3 -m selfevo.build_o3_train \
  --train-list "${LIST}" \
  ${VAL_LIST:+--val-list "${VAL_LIST}"} \
  --graphs "${OUT}/${MODEL_DIR}" \
  --accepted "${GAP}/accepted.jsonl" \
  --val "${VAL_GUIDANCE}" \
  --out "${TRAIN_OUT}" \
  --round "${ROUND}" \
  --total "${TOTAL}"

echo "==== done ===="
echo "val guidance : ${VAL_GUIDANCE}"
echo "8 families   : ${OUT}/${MODEL_DIR}"
echo "3 gap types  : ${GAP}/accepted.jsonl"
echo "train parquet: ${TRAIN_OUT}/train.parquet"
echo "manifest     : ${TRAIN_OUT}/manifest.json"
