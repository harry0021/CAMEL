#!/usr/bin/env bash
# Step 1 (Run Once Before Round 1): Build the single frozen diagnostic validation
# set D_val (data/selfevo_val.jsonl) from a caller-supplied list of held-out
# unlabeled videos (LIST=/path/to/val_videos.json), disjoint from the training list.
#
# Pipeline:
#   1/4  Build two-pass ST-KGs and sample 8 core motif families (uniform caps) + 0-frame blind probe
#   2/4  Sample count_far / between / act_after motifs from the ST-KGs
#   3/4  Local structural filter + 3-rollout 0-frame blind probe
#   4/4  Export 1 item per (video, family), leveled across all 11 families, A-D balanced, shuffled
#
# Usage:
#   LIST=/path/to/val_videos.json bash run_build_val.sh
#   LIST=/path/to/val_videos.json API=http://127.0.0.1:8000/v1 VIDEO_ROOT=/path/to/datasets bash run_build_val.sh
# LIST is required: a JSON file with a "videos" array whose entries carry
# "video_uid" and "video_path". A policy server must be running at API.
set -euo pipefail

SELF=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
API=${API:-http://127.0.0.1:8000/v1}
MODEL=${MODEL:-Qwen3-VL-8B-Instruct}
MODEL_DIR=${MODEL//\//_}
LIST=${LIST:?LIST is required: path to a validation video-list JSON with a videos array of video_uid/video_path entries}
TRAIN_LIST=${TRAIN_LIST:-}
QA=${QA:-${SELF}/outputs/qa}
OUT=${OUT:-${QA}/val-graphs}
GAP=${GAP:-${QA}/val-gap}
VAL_JSONL=${VAL_JSONL:-${SELF}/data/selfevo_val.jsonl}
export SELFEVO_VIDEO_ROOT="${VIDEO_ROOT:-${SELFEVO_VIDEO_ROOT:-${SELF}/data/datasets}}"

cd "$SELF"
export PYTHONPATH="${SELF}${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "${OUT}" "${GAP}" "$(dirname "${VAL_JSONL}")"

if [ ! -f "${LIST}" ]; then
  echo "missing ${LIST}" >&2
  exit 1
fi
MODELS_JSON=$(curl -sS --max-time 20 "${API}/models" || true)
if ! echo "${MODELS_JSON}" | grep -q "${MODEL}"; then
  echo "vLLM at ${API} does not list model ${MODEL}" >&2
  echo "got: ${MODELS_JSON}" >&2
  exit 1
fi

echo "==== model ${MODEL} -> dir ${MODEL_DIR} ===="
echo "==== 1/4  Build ST-KGs + 8 core families on ${LIST} (uniform caps) ===="
python3 -m selfevo.run_smoke_parallel \
  --smoke-list "${LIST}" \
  --video-root "${SELFEVO_VIDEO_ROOT}" \
  --api-base "${API}" \
  --model "${MODEL}" \
  --output-root "${OUT}" \
  --image-mode file --video-workers 20 --workers 15 --timeout 600 \
  --resume --no-answer --no-evolve \
  || echo "WARN: some videos failed; continuing with the ones that finished" >&2

echo "==== 2/4  Extract count_far / between / act_after from ST-KGs ===="
python3 -m selfevo.bench_gap \
  --split val \
  --root "o3=${OUT}/${MODEL_DIR}" \
  --out "${GAP}/questions.jsonl"

echo "==== 3/4  Local filter + 3-rollout 0-frame blind probe ===="
python3 -m selfevo.filter_bench_gap --probe \
  --src "${GAP}/questions.jsonl" \
  --kept "${GAP}/accepted.jsonl" \
  --dropped "${GAP}/dropped.jsonl" \
  --cache "${GAP}/probe_cache" \
  --api-base "${API}" \
  --model "${MODEL}"

echo "==== 4/4  Export frozen D_val jsonl: 1 per video-family, leveled across 11 families, A-D balanced, shuffled ===="
python3 -m selfevo.export_o3_val \
  --val-list "${LIST}" \
  ${TRAIN_LIST:+--train-list "${TRAIN_LIST}"} \
  --graphs "${OUT}/${MODEL_DIR}" \
  --gap "${GAP}/accepted.jsonl" \
  --out "${VAL_JSONL}"

echo "==== done ===="
echo "graphs   : ${OUT}/${MODEL_DIR}"
echo "new types: ${GAP}/accepted.jsonl"
echo "val set  : ${VAL_JSONL}"
echo "next     : bash ${SELF}/run_eval_val.sh ${MODEL} ./outputs/results/r1 \"\" 32 250 65536"
