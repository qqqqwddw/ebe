#!/usr/bin/env bash
set -euo pipefail

deepSpeed_bin="${DEEPSPEED_BIN:-deepspeed}"
GPU_INCLUDE="${GPU_INCLUDE:-localhost:0}"
MASTER_PORT="${MASTER_PORT:-24999}"

"${deepSpeed_bin}" --include "${GPU_INCLUDE}" --master_port="${MASTER_PORT}" test_clip.py \
  --version "${CLIP_MODEL:-openai/clip-vit-large-patch14}" \
  --dataset_dir "${SID_SET_DIR:-/path/to/SID_Set}" \
  --vision_pretrained "${SAM_CKPT:-/path/to/sam_vit_h_4b8939.pth}" \
  --resume "${CHECKPOINT:-/path/to/checkpoint_or_ckpt_model}" \
  --prompt_cfg ./configs/clip_prompts.json \
  --test_dataset "${SID_TEST_SPLIT:-test}" \
  --test_batch_size "${TEST_BATCH_SIZE:-1}" \
  --exp_name "${EXP_NAME:-evidence_before_language_sid_eval}" \
  --test_only \
  --enable_explanation \
  --explain_prompt_cfg ./configs/explain_prompts.json
