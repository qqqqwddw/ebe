#!/usr/bin/env bash
set -euo pipefail

python infer_clip.py \
  --clip_model "${CLIP_MODEL:-openai/clip-vit-large-patch14}" \
  --vision_pretrained "${SAM_CKPT:-/path/to/sam_vit_h_4b8939.pth}" \
  --weight "${CHECKPOINT:-/path/to/model_state_dict.pth}" \
  --vis_save_path "${OUT_DIR:-./vis_output}" \
  --enable_explanation \
  --explain_prompt_cfg ./configs/explain_prompts.json

# infer_clip.py will prompt: Please input image path (or 'exit'):
