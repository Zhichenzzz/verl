#!/usr/bin/env bash
set -xeuo pipefail
export NCCL_DEBUG=WARN

# -------------------------
# Experiment naming
# -------------------------
project_name='DAPO_SRT'
exp_name='DAPO-Qwen3-8b-fully-async-vllm-4t4r'

# -------------------------
# Algo (DAPO/GRPO style knobs)
# -------------------------
adv_estimator=grpo

use_kl_in_reward=False
kl_coef=0.0
use_kl_loss=False
kl_loss_coef=0.0

clip_ratio_low=0.2
clip_ratio_high=0.28

loss_agg_mode="token-mean"

# -------------------------
# Length / overlong buffer
# -------------------------
max_prompt_length=$((1024 * 2))
max_response_length=$((1024 * 8))
enable_overlong_buffer=True
overlong_buffer_len=$((1024 * 4))
overlong_penalty_factor=1.0

# -------------------------
# Data / paths (keep yours)
# -------------------------
MODEL_PATH="/mnt/hdfs/__MERLIN_USER_DIR__/verl/Qwen3-8B-Base"
CKPTS_DIR="/mnt/hdfs/__MERLIN_USER_DIR__/verl/ckpts/${project_name}/${exp_name}"
TRAIN_FILE="/mnt/hdfs/__MERLIN_USER_DIR__/verl/data/dapo-math-17k.parquet"
TEST_FILE="/mnt/hdfs/__MERLIN_USER_DIR__/verl/data/aime-2024.parquet"
ROLLOUT_DATA_DIR="${CKPTS_DIR}/rollout_data"

# -------------------------
# Physical machine: 1 node, 8 GPUs
# Split: 4 trainer + 4 rollout
# -------------------------
NNODES_TRAIN=${NNODES_TRAIN:-1}
NNODES_ROLLOUT=${NNODES_ROLLOUT:-1}

TRAIN_GPUS_PER_NODE=${TRAIN_GPUS_PER_NODE:-4}
ROLLOUT_GPUS_PER_NODE=${ROLLOUT_GPUS_PER_NODE:-4}

# -------------------------
# Perf related
# -------------------------
sp_size=1
use_dynamic_bsz=True
offload=True

# trainer-side token len limits (per GPU)
actor_ppo_max_token_len=$(((max_prompt_length + max_response_length) * 2))
infer_ppo_max_token_len=$(((max_prompt_length + max_response_length) * 3))

# rollout side
gen_tp=1                          # vLLM TP (must be <= ROLLOUT_GPUS_PER_NODE)
temperature=1.0
top_p=1.0
top_k=-1
val_top_p=0.7

# FSDP group size should match trainer GPU count here
fsdp_size=${TRAIN_GPUS_PER_NODE}

export VLLM_TORCH_PROFILER_DIR=/opt/tiger/open_verl/outputs/vllm_profile

# -------------------------
# Fully-async specific knobs
# -------------------------
rollout_mode="async"
rollout_name="vllm"   # sglang or vllm

return_raw_chat="False"
if [ "${rollout_mode}" = "async" ]; then
  # required by verl fully-async vLLM async server path
  export VLLM_USE_V1=1
  return_raw_chat="True"
fi

# In fully async, data.train_batch_size is not effective; keep 0
train_prompt_bsz=0
gen_prompt_bsz=1

n_resp_per_prompt=16
train_prompt_mini_bsz=32  # global ppo_mini_batch_size

total_rollout_steps=$((512 * 400))
test_freq=10

# On-policy-ish mode:
# staleness_threshold=0 => no stale samples allowed (sync freshness)
staleness_threshold=0

# How many local updates between syncs.
trigger_parameter_sync_step=16

# Streaming trainer fetch size multiplier (doc name: require_batches)
# Trainer trains after fetching require_batches * ppo_mini_batch_size samples
require_batches=2

# partial_rollout only takes effect when staleness_threshold>0; keep False here
partial_rollout=False

# rollout memory safety
gpu_mem_util=${GPU_MEM_UTIL:-0.80}

mkdir -p "${CKPTS_DIR}" "${ROLLOUT_DATA_DIR}"

python -m recipe.fully_async_policy.fully_async_main \
  data.train_files="${TRAIN_FILE}" \
  data.val_files="${TEST_FILE}" \
  data.prompt_key=prompt \
  data.truncation='left' \
  data.max_prompt_length=${max_prompt_length} \
  data.max_response_length=${max_response_length} \
  data.train_batch_size=${train_prompt_bsz} \
  data.gen_batch_size=${gen_prompt_bsz} \
  data.return_raw_chat=${return_raw_chat} \
  \
  actor_rollout_ref.model.path="${MODEL_PATH}" \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.model.use_remove_padding=True \
  \
  actor_rollout_ref.rollout.name=${rollout_name} \
  actor_rollout_ref.rollout.mode=${rollout_mode} \
  actor_rollout_ref.rollout.n=${n_resp_per_prompt} \
  actor_rollout_ref.rollout.calculate_log_probs=True \
  actor_rollout_ref.rollout.gpu_memory_utilization=${gpu_mem_util} \
  actor_rollout_ref.rollout.disable_log_stats=False \
  actor_rollout_ref.rollout.tensor_model_parallel_size=${gen_tp} \
  actor_rollout_ref.rollout.enable_chunked_prefill=True \
  actor_rollout_ref.rollout.max_num_batched_tokens=$((max_prompt_length + max_response_length)) \
  actor_rollout_ref.rollout.temperature=${temperature} \
  actor_rollout_ref.rollout.top_p=${top_p} \
  actor_rollout_ref.rollout.top_k=${top_k} \
  actor_rollout_ref.rollout.val_kwargs.temperature=${temperature} \
  actor_rollout_ref.rollout.val_kwargs.top_p=${val_top_p} \
  actor_rollout_ref.rollout.val_kwargs.top_k=${top_k} \
  actor_rollout_ref.rollout.val_kwargs.do_sample=True \
  actor_rollout_ref.rollout.val_kwargs.n=1 \
  \
  actor_rollout_ref.actor.strategy=fsdp2 \
  critic.strategy=fsdp2 \
  actor_rollout_ref.hybrid_engine=False \
  actor_rollout_ref.actor.use_dynamic_bsz=${use_dynamic_bsz} \
  actor_rollout_ref.ref.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
  \
  actor_rollout_ref.actor.ppo_mini_batch_size=${train_prompt_mini_bsz} \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${actor_ppo_max_token_len} \
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${infer_ppo_max_token_len} \
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${infer_ppo_max_token_len} \
  \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.optim.lr_warmup_steps=10 \
  actor_rollout_ref.actor.optim.weight_decay=0.1 \
  actor_rollout_ref.actor.clip_ratio_low=${clip_ratio_low} \
  actor_rollout_ref.actor.clip_ratio_high=${clip_ratio_high} \
  actor_rollout_ref.actor.clip_ratio_c=10.0 \
  actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.actor.grad_clip=1.0 \
  actor_rollout_ref.actor.loss_agg_mode=${loss_agg_mode} \
  actor_rollout_ref.actor.ulysses_sequence_parallel_size=${sp_size} \
  actor_rollout_ref.actor.fsdp_config.fsdp_size=${fsdp_size} \
  actor_rollout_ref.actor.fsdp_config.param_offload=${offload} \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=${offload} \
  actor_rollout_ref.ref.fsdp_config.param_offload=${offload} \
  actor_rollout_ref.ref.ulysses_sequence_parallel_size=${sp_size} \
  \
  algorithm.adv_estimator=${adv_estimator} \
  algorithm.use_kl_in_reward=${use_kl_in_reward} \
  algorithm.kl_ctrl.kl_coef=${kl_coef} \
  actor_rollout_ref.actor.use_kl_loss=${use_kl_loss} \
  actor_rollout_ref.actor.kl_loss_coef=${kl_loss_coef} \
  \
  reward_model.reward_manager=dapo \
  +reward_model.reward_kwargs.overlong_buffer_cfg.enable=${enable_overlong_buffer} \
  +reward_model.reward_kwargs.overlong_buffer_cfg.len=${overlong_buffer_len} \
  +reward_model.reward_kwargs.overlong_buffer_cfg.penalty_factor=${overlong_penalty_factor} \
  +reward_model.reward_kwargs.overlong_buffer_cfg.log=False \
  +reward_model.reward_kwargs.max_resp_len=${max_response_length} \
  \
  trainer.logger='["console","wandb"]' \
  trainer.project_name="${project_name}" \
  trainer.experiment_name="${exp_name}" \
  trainer.nnodes="${NNODES_TRAIN}" \
  trainer.n_gpus_per_node="${TRAIN_GPUS_PER_NODE}" \
  trainer.default_local_dir="${CKPTS_DIR}" \
  trainer.rollout_data_dir="${ROLLOUT_DATA_DIR}" \
  \
  rollout.nnodes="${NNODES_ROLLOUT}" \
  rollout.n_gpus_per_node="${ROLLOUT_GPUS_PER_NODE}" \
  rollout.total_rollout_steps="${total_rollout_steps}" \
  rollout.test_freq="${test_freq}" \
  \
  async_training.require_batches="${require_batches}" \
  async_training.staleness_threshold="${staleness_threshold}" \
  async_training.trigger_parameter_sync_step="${trigger_parameter_sync_step}" \
  async_training.partial_rollout="${partial_rollout}" \
  async_training.use_rollout_log_probs=True \
  async_training.compute_prox_log_prob=False
