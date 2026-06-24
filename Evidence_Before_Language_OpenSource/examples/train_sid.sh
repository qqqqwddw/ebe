#!/usr/bin/env bash
set -euo pipefail

deepSpeed_bin="${DEEPSPEED_BIN:-deepspeed}"
GPU_INCLUDE="${GPU_INCLUDE:-localhost:0}"
MASTER_PORT="${MASTER_PORT:-24999}"

"${deepSpeed_bin}" --include "${GPU_INCLUDE}" --master_port="${MASTER_PORT}" train_SIDA_clip.py \
  --version "${CLIP_MODEL:-openai/clip-vit-large-patch14}" \
  --dataset_dir "${SID_SET_DIR:-/path/to/SID_Set}" \
  --vision_pretrained "${SAM_CKPT:-/path/to/sam_vit_h_4b8939.pth}" \
  --prompt_cfg ./configs/clip_prompts.json \
  --val_dataset "${SID_VAL_SPLIT:-validation}" \
  --batch_size "${BATCH_SIZE:-2}" \
  --exp_name "${EXP_NAME:-evidence_before_language_sid}" \
  --epochs "${EPOCHS:-10}" \
  --steps_per_epoch "${STEPS_PER_EPOCH:-1000}" \
  --lr "${LR:-0.0001}" \
  --use_svd_residual \
  --svd_residual_rank "${SVD_RANK:-8}"
