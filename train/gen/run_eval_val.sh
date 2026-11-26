#!/usr/bin/env bash
# Step 2 (Run Before Each Training Round): Evaluate the current policy on the
# frozen validation set D_val (data/selfevo_val.jsonl) across all 11 motif
# families and generate the deficit-guided question generation plan
# (val_guidance.json) for the next training round.
#
# Usage:
#   bash run_eval_val.sh \
#     Qwen3-VL-8B-Instruct \
#     ./outputs/results/r1 \
#     "" 32 250 65536
# Positional arguments, in order: served_model_name, output_root,
# sample (empty = all items), num_frames, num_processes, max_tokens.
#
# Outputs:
#   ${OUT}/result_aligned.jsonl   Per-family empirical accuracy c_f on D_val
#   ${OUT}/val_guidance.json      11-family deficit weights w_f, per-video ST-KG
#                                 extraction caps, and target training quotas Q_f
set -euo pipefail

SERVED=${1:?Requires served_model_name}
OUTROOT=${2:?Requires output_root}
SAMPLE=${3:-}
FRAMES=${4:-32}
PROCS=${5:-32}
MAX_TOKENS=${6:-2048}
NO_THINK=${7:-}
SAMPLING=${8:-${SAMPLING:-}}
TRAIN_TOTAL=${TRAIN_TOTAL:-1312}

SELF=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$SELF"
export PYTHONPATH="${SELF}${PYTHONPATH:+:$PYTHONPATH}"

JSONL="${SELFEVO_VAL_JSONL:-${SELF}/data/selfevo_val.jsonl}"

export SELFEVO_VIDEO_ROOT="${VIDEO_ROOT:-${SELFEVO_VIDEO_ROOT:-${SELF}/data/datasets}}"
export OPENAI_API_BASE="${OPENAI_API_BASE:-http://localhost:8000/v1}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-no}"
export VERIFY_MODEL="${SERVED}"

echo "=================================================================="
echo " Step 2: Capability Diagnosis on Frozen D_val (11 motif families)"
echo " served : ${SERVED}"
echo " api    : ${OPENAI_API_BASE}"
echo " out    : ${OUTROOT}"
echo " jsonl  : ${JSONL}"
echo " frames : ${FRAMES}   procs : ${PROCS}   sample : ${SAMPLE:-all}   max_tokens : ${MAX_TOKENS}"
if [ "${SAMPLING}" = "official" ]; then
  echo " sampling: official | temperature=0.7 top_p=0.8 top_k=20 presence_penalty=1.5 seed=1234"
else
  echo " sampling: greedy | temperature=0.0 top_p=1.0"
fi
echo "=================================================================="

if [ ! -f "${JSONL}" ]; then
  echo "    Missing ${JSONL}" >&2
  echo "    Run bash ${SELF}/run_build_val.sh first." >&2
  exit 1
fi

MODELS_JSON=$(curl -s --max-time 20 "${OPENAI_API_BASE}/models" || true)
if [ -z "${MODELS_JSON}" ]; then
  echo "    Cannot connect to ${OPENAI_API_BASE}" >&2
  exit 1
fi
if ! echo "${MODELS_JSON}" | grep -q "${SERVED}"; then
  echo "    Model '${SERVED}' not found on server" >&2
  exit 1
fi

if [ "${SAMPLING}" = "official" ]; then
  OUT="${OUTROOT}/aligned-official-${FRAMES}-selfevo_val_o3"
else
  OUT="${OUTROOT}/aligned-${FRAMES}-selfevo_val_o3"
fi
ARGS=(--dataset selfevo_val --jsonl "${JSONL}" --model "${SERVED}"
      --video-root "${SELFEVO_VIDEO_ROOT}"
      --num-frames "${FRAMES}" --num-processes "${PROCS}"
      --output-dir "${OUT}" --max-tokens "${MAX_TOKENS}")
[ "${SAMPLING}" = "official" ] && ARGS+=(--official)
[ "${NO_THINK}" = "no_think" ] && ARGS+=(--no-think)
[ -n "${SAMPLE}" ] && ARGS+=(--sample "${SAMPLE}")

python3 "${SELF}/eval_selfevo_local.py" "${ARGS[@]}"

R="${OUT}/result_aligned.jsonl"
GUIDANCE="${OUT}/val_guidance.json"
if [ -f "${R}" ]; then
  echo ""
  echo "==== Generating Val-Guided Question Generation Plan (${GUIDANCE}) ===="
  python3 -m selfevo.rsi_from_val \
    --result "${R}" \
    --jsonl "${JSONL}" \
    --total "${TRAIN_TOTAL}" \
    --output "${GUIDANCE}"
  echo ""
  echo "==== Next Step: Val-Guided Training Question Generation ===="
  echo "  bash ${SELF}/run_gen_train.sh <next_round> ${OUTROOT}"
fi
