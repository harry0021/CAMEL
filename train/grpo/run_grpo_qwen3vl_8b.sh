#!/usr/bin/env bash
# Two-node 8-GPU GRPO policy optimization (Qwen3-VL-8B-Instruct)
#
# Usage:
#   ROUND=1 MODEL_PATH=/path/to/base_or_prev_ckpt bash run_grpo_qwen3vl_8b.sh
#   ROUND=2 MODEL_PATH=/path/to/r1_ckpt bash run_grpo_qwen3vl_8b.sh
set -euo pipefail

SELF=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROUND=${ROUND:-1}
VERL_DIR=${VERL_DIR:-"${SELF}/../../verl"}

MODEL_PATH=${MODEL_PATH:-"Qwen/Qwen3-VL-8B-Instruct"}
GRPO_DATA=${GRPO_DATA:-"${SELF}/../gen/outputs/train/selfevo-vl8b-r${ROUND}"}
OUTPUT_DIR=${OUTPUT_DIR:-"${SELF}/outputs/checkpoints/qwen3vl_8b_r${ROUND}"}
REWARD_PATH=${REWARD_PATH:-"${SELF}/reward_mcq.py"}
REWARD_FN_NAME=${REWARD_FN_NAME:-"compute_score_analyze_answer"}

PROJECT_NAME=${PROJECT_NAME:-"selfevo_grpo"}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-"qwen3vl_8b_r${ROUND}_$(date +%m%d_%H%M)"}

TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-8}
PPO_MINI_BATCH=${PPO_MINI_BATCH:-8}
ROLLOUT_N=${ROLLOUT_N:-8}
ACTOR_LR=${ACTOR_LR:-1e-6}
MAX_PROMPT_LEN=${MAX_PROMPT_LEN:-32768}
MAX_RESPONSE_LEN=${MAX_RESPONSE_LEN:-4096}
PPO_MAX_TOK_PER_GPU=${PPO_MAX_TOK_PER_GPU:-24576}
NFRAMES=${NFRAMES:-32}

USE_KL_LOSS=${USE_KL_LOSS:-True}
KL_COEF=${KL_COEF:-0.02}
ENTROPY_COEFF=${ENTROPY_COEFF:-0.0}
KL_LOSS_TYPE=${KL_LOSS_TYPE:-kl}
POLICY_LOSS_MODE=${POLICY_LOSS_MODE:-vanilla}
LOSS_AGG_MODE=${LOSS_AGG_MODE:-token-mean}
CLIP_RATIO=${CLIP_RATIO:-0.2}

FILTER_WORKERS=${FILTER_WORKERS:-16}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-1}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-}
SAVE_FREQ=${SAVE_FREQ:-30}
TEST_FREQ=${TEST_FREQ:-99999}
VAL_BATCH_SIZE=${VAL_BATCH_SIZE:-30}

export PYTHONPATH="${VERL_DIR}:${SELF}:${PYTHONPATH:-}"
export VLLM_SKIP_VLLM_CUSTOM_CONFIG_REGISTRATION=1
export VLLM_MM_INPUT_CACHE_GIB=0

export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-eth0}
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-eth0}
export NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-1}
export NCCL_DEBUG=WARN
export NCCL_TIMEOUT=1800
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NCCL_PROTO=Simple
export NCCL_ALGO=Ring
export NCCL_NSOCKS_PERTHREAD=4
export NCCL_SOCKET_NTHREADS=2
export NCCL_BUFFSIZE=4194304
export NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
unset PYTORCH_CUDA_ALLOC_CONF
unset TORCH_DISTRIBUTED_BACKEND

export RAY_ADDRESS=auto

NGPUS_PER_NODE=${NGPUS_PER_NODE:-4}
NNODES=${NNODES:-2}
ROLLOUT_TP=${ROLLOUT_TP:-2}

mkdir -p "${OUTPUT_DIR}" "${OUTPUT_DIR}/hydra"
OUTPUT_DIR=$(cd "${OUTPUT_DIR}" && pwd)
[ -d "${VERL_DIR}" ] && VERL_DIR=$(cd "${VERL_DIR}" && pwd)
[ -d "${GRPO_DATA}" ] && GRPO_DATA=$(cd "${GRPO_DATA}" && pwd)
[ -d "${MODEL_PATH}" ] && MODEL_PATH=$(cd "${MODEL_PATH}" && pwd)
if [ -f "${REWARD_PATH}" ]; then
    REWARD_PATH="$(cd "$(dirname "${REWARD_PATH}")" && pwd)/$(basename "${REWARD_PATH}")"
fi
export PYTHONPATH="${VERL_DIR}:${SELF}:${PYTHONPATH:-}"

DATA=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    data.train_files="${GRPO_DATA}/train.parquet"
    data.val_files="${GRPO_DATA}/val.parquet"
    data.train_batch_size=${TRAIN_BATCH_SIZE}
    data.val_batch_size=${VAL_BATCH_SIZE}
    data.max_prompt_length=${MAX_PROMPT_LEN}
    data.max_response_length=${MAX_RESPONSE_LEN}
    data.filter_overlong_prompts=True
    data.filter_overlong_prompts_workers=${FILTER_WORKERS}
    data.truncation=error
    data.video_key=videos
    +data.mm_processor_kwargs.nframes=${NFRAMES}
)

MODEL=(
    actor_rollout_ref.model.path="${MODEL_PATH}"
    +actor_rollout_ref.model.override_config.attn_implementation=sdpa
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=True
    actor_rollout_ref.model.enable_activation_offload=False
    actor_rollout_ref.model.use_fused_kernels=False
)

ACTOR=(
    actor_rollout_ref.actor.strategy=fsdp2
    actor_rollout_ref.actor.optim.lr=${ACTOR_LR}
    actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH}
    actor_rollout_ref.actor.use_dynamic_bsz=True
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${PPO_MAX_TOK_PER_GPU}
    actor_rollout_ref.actor.policy_loss.loss_mode=${POLICY_LOSS_MODE}
    actor_rollout_ref.actor.loss_agg_mode=${LOSS_AGG_MODE}
    actor_rollout_ref.actor.clip_ratio=${CLIP_RATIO}
    actor_rollout_ref.actor.clip_ratio_low=${CLIP_RATIO}
    actor_rollout_ref.actor.clip_ratio_high=${CLIP_RATIO}
    actor_rollout_ref.actor.use_kl_loss=${USE_KL_LOSS}
    actor_rollout_ref.actor.kl_loss_coef=${KL_COEF}
    actor_rollout_ref.actor.kl_loss_type=${KL_LOSS_TYPE}
    actor_rollout_ref.actor.entropy_coeff=${ENTROPY_COEFF}
    actor_rollout_ref.actor.freeze_vision_tower=True
    actor_rollout_ref.actor.fsdp_config.offload_policy=False
    actor_rollout_ref.actor.fsdp_config.param_offload=True
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
)

ROLLOUT=(
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.tensor_model_parallel_size=${ROLLOUT_TP}
    actor_rollout_ref.rollout.gpu_memory_utilization=0.45
    actor_rollout_ref.rollout.max_model_len=36864
    actor_rollout_ref.rollout.enable_prefix_caching=False
    actor_rollout_ref.rollout.calculate_log_probs=False
    actor_rollout_ref.rollout.n=${ROLLOUT_N}
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${PPO_MAX_TOK_PER_GPU}
    actor_rollout_ref.rollout.enforce_eager=${ENFORCE_EAGER:-True}
    actor_rollout_ref.rollout.free_cache_engine=True
    actor_rollout_ref.rollout.multi_turn.enable=False
    actor_rollout_ref.rollout.agent.default_agent_loop=single_turn_agent
)

REF=(
    actor_rollout_ref.ref.fsdp_config.param_offload=True
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${PPO_MAX_TOK_PER_GPU}
)

RESUME_MODE=${RESUME_MODE:-"disable"}
RESUME_PATH=${RESUME_PATH:-""}

if [ ! -f "${GRPO_DATA}/train.parquet" ]; then
    echo "train parquet not found: ${GRPO_DATA}/train.parquet" >&2; exit 1
fi
if [ ! -f "${REWARD_PATH}" ]; then
    echo "reward file not found: ${REWARD_PATH}" >&2; exit 1
fi

REWARD=(
    reward.custom_reward_function.path="${REWARD_PATH}"
    reward.custom_reward_function.name=${REWARD_FN_NAME}
)

TRAINER=(
    trainer.balance_batch=True
    trainer.logger='["console"]'
    trainer.project_name=${PROJECT_NAME}
    trainer.experiment_name=${EXPERIMENT_NAME}
    trainer.n_gpus_per_node=${NGPUS_PER_NODE}
    trainer.nnodes=${NNODES}
    trainer.save_freq=${SAVE_FREQ}
    trainer.test_freq=${TEST_FREQ}
    trainer.total_epochs=${TOTAL_EPOCHS}
    trainer.val_before_train=False
    trainer.default_local_dir="${OUTPUT_DIR}"
    trainer.resume_mode=${RESUME_MODE}
    trainer.resume_from_path="${RESUME_PATH}"
    hydra.run.dir="${OUTPUT_DIR}/hydra"
    hydra.job.chdir=false
)

if [ -n "${TOTAL_TRAINING_STEPS}" ]; then
    TRAINER+=(trainer.total_training_steps=${TOTAL_TRAINING_STEPS})
fi

cd "${OUTPUT_DIR}"

python3 -m verl.trainer.main_ppo \
    "${DATA[@]}"    \
    "${MODEL[@]}"   \
    "${ACTOR[@]}"   \
    "${ROLLOUT[@]}" \
    "${REF[@]}"     \
    "${REWARD[@]}"  \
    "${TRAINER[@]}" \
    "$@"
