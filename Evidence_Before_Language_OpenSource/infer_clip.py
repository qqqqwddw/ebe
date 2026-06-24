import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoTokenizer, CLIPImageProcessor

from model.SIDA_clip import SIDAClipForensics
from model.segment_anything.utils.transforms import ResizeLongestSide
from utils.caption_provider import build_captioner
from utils.forensic_explainer import ForensicExplainer


def parse_args(args):
    parser = argparse.ArgumentParser(description="Infer with CLIP-based SIDA")
    parser.add_argument(
        "--clip_model",
        "--version",
        "--vision-tower",
        dest="clip_model",
        default="openai/clip-vit-large-patch14",
        type=str,
    )
    parser.add_argument("--prompt_cfg", default="./configs/clip_prompts.json", type=str)
    parser.add_argument("--vision_pretrained", default="PATH_TO_SAM_ViT-H", type=str)
    parser.add_argument("--weight", default="", type=str, help="path to full model state_dict")
    parser.add_argument("--precision", default="fp16", choices=["fp32", "bf16", "fp16"])
    parser.add_argument("--image_size", default=1024, type=int)
    parser.add_argument("--out_dim", default=256, type=int)
    parser.add_argument("--vis_save_path", default="./vis_output", type=str)
    parser.add_argument("--topk_ratio", default=0.1, type=float)
    parser.add_argument("--local_fusion_weight", default=1.0, type=float)
    parser.add_argument("--patch_pos_threshold", default=0.1, type=float)
    parser.add_argument("--use_svd_residual", action="store_true", default=False)
    parser.add_argument("--svd_residual_rank", default=8, type=int)
    parser.add_argument("--svd_target_modules", default="q_proj,v_proj", type=str)
    parser.add_argument("--use_text_lora", action="store_true", default=False)
    parser.add_argument("--freeze_clip_text", action="store_true", default=True)
    parser.add_argument("--unfreeze_clip_text", action="store_false", dest="freeze_clip_text")
    parser.add_argument("--text_lora_rank", default=8, type=int)
    parser.add_argument("--text_lora_alpha", default=16.0, type=float)
    parser.add_argument("--text_lora_dropout", default=0.05, type=float)
    parser.add_argument("--text_lora_target_modules", default="q_proj,k_proj,v_proj,out_proj", type=str)
    parser.add_argument("--no_text_lora_projection", action="store_false", dest="text_lora_train_projection")
    parser.set_defaults(text_lora_train_projection=True)
    parser.add_argument("--lga_loss_weight", default=0.0, type=float)
    parser.add_argument("--lga_beta", default=0.5, type=float)
    parser.add_argument("--lga_tau", default=1.0, type=float)
    parser.add_argument("--lga_patch_temp", default=1.0, type=float)
    parser.add_argument("--lga_context_tokens", default=8, type=int)
    parser.add_argument("--lga_prompt_init", default="x", type=str)
    parser.add_argument("--enable_explanation", action="store_true", default=False)
    parser.add_argument("--explain_prompt_cfg", default="./configs/explain_prompts.json", type=str)
    parser.add_argument("--explain_output_json", default="", type=str)
    parser.add_argument("--explain_region_pad_ratio", default=0.15, type=float)
    parser.add_argument("--explain_style", default="natural", choices=["natural", "structured"])
    parser.add_argument("--enable_caption", action="store_true", default=False)
    parser.add_argument("--caption_model", default="Salesforce/blip-image-captioning-base", type=str)
    parser.add_argument("--caption_device", default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--caption_max_new_tokens", default=24, type=int)
    parser.add_argument("--caption_local_files_only", action="store_true", default=False)
    return parser.parse_args(args)


def preprocess(
    x,
    pixel_mean=torch.Tensor([123.675, 116.28, 103.53]).view(-1, 1, 1),
    pixel_std=torch.Tensor([58.395, 57.12, 57.375]).view(-1, 1, 1),
    img_size=1024,
):
    x = (x - pixel_mean) / pixel_std
    h, w = x.shape[-2:]
    padh = img_size - h
    padw = img_size - w
    x = F.pad(x, (0, padw, 0, padh))
    return x


def main(args):
    args = parse_args(args)
    os.makedirs(args.vis_save_path, exist_ok=True)

    with open(args.prompt_cfg, "r", encoding="utf-8") as f:
        prompt_config = json.load(f)

    model = SIDAClipForensics(
        clip_model_name=args.clip_model,
        vision_pretrained=args.vision_pretrained,
        prompt_config=prompt_config,
        out_dim=args.out_dim,
        topk_ratio=args.topk_ratio,
        local_fusion_weight=args.local_fusion_weight,
        patch_pos_threshold=args.patch_pos_threshold,
        use_svd_residual=args.use_svd_residual,
        svd_residual_rank=args.svd_residual_rank,
        svd_target_modules=args.svd_target_modules,
        use_text_lora=args.use_text_lora,
        freeze_clip_text=args.freeze_clip_text,
        text_lora_rank=args.text_lora_rank,
        text_lora_alpha=args.text_lora_alpha,
        text_lora_dropout=args.text_lora_dropout,
        text_lora_target_modules=args.text_lora_target_modules,
        text_lora_train_projection=args.text_lora_train_projection,
        lga_loss_weight=args.lga_loss_weight,
        lga_beta=args.lga_beta,
        lga_tau=args.lga_tau,
        lga_patch_temp=args.lga_patch_temp,
        lga_context_tokens=args.lga_context_tokens,
        lga_prompt_init=args.lga_prompt_init,
    )

    if args.weight:
        state_dict = torch.load(args.weight, map_location="cpu")
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        print(f"Loaded weight from {args.weight}")
        if len(missing) > 0:
            print(f"Missing keys: {len(missing)}")
        if len(unexpected) > 0:
            print(f"Unexpected keys: {len(unexpected)}")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for inference in this script.")

    dtype = torch.float32
    if args.precision == "fp16":
        dtype = torch.float16
    elif args.precision == "bf16":
        dtype = torch.bfloat16
    model = model.cuda().to(dtype=dtype)
    model.eval()

    clip_image_processor = CLIPImageProcessor.from_pretrained(args.clip_model)
    explainer = None
    captioner = None
    if args.enable_explanation:
        clip_tokenizer = AutoTokenizer.from_pretrained(args.clip_model, use_fast=False)
        explainer = ForensicExplainer.from_files(
            clip_model=model.clip_model,
            clip_image_processor=clip_image_processor,
            tokenizer=clip_tokenizer,
            prompt_cfg_path=args.explain_prompt_cfg,
            device=torch.device("cuda"),
            region_pad_ratio=args.explain_region_pad_ratio,
            style=args.explain_style,
        )
        captioner = build_captioner(
            enable_caption=args.enable_caption,
            caption_model=args.caption_model,
            caption_device=args.caption_device,
            caption_max_new_tokens=args.caption_max_new_tokens,
            caption_local_files_only=args.caption_local_files_only,
        )
    transform = ResizeLongestSide(args.image_size)
    class_names = prompt_config["class_names"]

    while True:
        image_path = input("Please input image path (or 'exit'): ").strip()
        if image_path.lower() == "exit":
            break
        if not os.path.exists(image_path):
            print(f"File not found: {image_path}")
            continue
        image_caption = captioner.generate(image_path) if captioner is not None else None

        image_np = cv2.imread(image_path)
        if image_np is None:
            print(f"Failed to read image: {image_path}")
            continue
        image_np = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
        original_size = image_np.shape[:2]

        clip_output = clip_image_processor(
            images=Image.fromarray(image_np), return_tensors=None
        )
        image_clip = torch.tensor(
            clip_output["pixel_values"][0], dtype=torch.float32
        ).unsqueeze(0).cuda()
        image = transform.apply_image(image_np)
        resize = image.shape[:2]
        image = (
            preprocess(
                torch.tensor(image, dtype=torch.float32).permute(2, 0, 1).contiguous(),
                img_size=args.image_size,
            )
            .unsqueeze(0)
            .cuda()
        )

        if args.precision == "fp16":
            image = image.half()
            image_clip = image_clip.half()
        elif args.precision == "bf16":
            image = image.bfloat16()
            image_clip = image_clip.bfloat16()
        else:
            image = image.float()
            image_clip = image_clip.float()

        with torch.no_grad():
            output_dict = model(
                images=image,
                images_clip=image_clip,
                resize_list=[resize],
                original_size_list=[original_size],
                inference=True,
            )

        logits = output_dict["logits"]
        probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        pred_class = int(output_dict["pred_classes"][0].item())
        print(f"Predicted class: {class_names[pred_class]} (id={pred_class})")
        print(
            "Probabilities: "
            + ", ".join([f"{name}={probs[i]:.4f}" for i, name in enumerate(class_names)])
        )

        pred_masks = output_dict["pred_masks"]
        explanation_payload = None
        if explainer is not None:
            patch_scores = output_dict.get("patch_scores")
            topk_idx = output_dict.get("topk_idx")
            noise_patch_scores = output_dict.get("noise_patch_scores")
            sample_patch_scores = patch_scores[0:1] if torch.is_tensor(patch_scores) else None
            sample_topk_idx = topk_idx[0] if torch.is_tensor(topk_idx) else None
            sample_noise_scores = noise_patch_scores[0:1] if torch.is_tensor(noise_patch_scores) else None
            explain_mask = pred_masks[0] if len(pred_masks) > 0 else None
            region_caption = (
                captioner.generate_region(image_path, explain_mask) if captioner is not None else None
            )
            explanation_payload = explainer.describe(
                image_path=image_path,
                class_name=class_names[pred_class],
                pred_mask=explain_mask,
                topk_idx=sample_topk_idx,
                patch_scores=sample_patch_scores,
                noise_scores=sample_noise_scores,
                pred_prob=float(probs[pred_class]),
                image_caption=image_caption,
                region_caption=region_caption,
            ).to_dict()
            print("Explanation:", explanation_payload["explanation"])
            print("Keywords:", ", ".join(explanation_payload["keywords"]))
            if args.explain_output_json:
                os.makedirs(os.path.dirname(args.explain_output_json) or ".", exist_ok=True)
                with open(args.explain_output_json, "a", encoding="utf-8") as f:
                    f.write(json.dumps(explanation_payload, ensure_ascii=False) + "\n")

        if len(pred_masks) == 0:
            print("No tampered mask predicted.")
            continue

        pred_mask = pred_masks[0].detach().cpu().numpy()[0] > 0
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        mask_save_path = os.path.join(args.vis_save_path, f"{base_name}_mask.jpg")
        cv2.imwrite(mask_save_path, (pred_mask * 255).astype(np.uint8))
        print(f"Saved mask to: {mask_save_path}")

        overlay = image_np.copy()
        overlay[pred_mask] = (
            image_np * 0.5
            + pred_mask[:, :, None].astype(np.uint8) * np.array([255, 0, 0]) * 0.5
        )[pred_mask]
        overlay = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
        overlay_save_path = os.path.join(args.vis_save_path, f"{base_name}_overlay.jpg")
        cv2.imwrite(overlay_save_path, overlay)
        print(f"Saved overlay to: {overlay_save_path}")


if __name__ == "__main__":
    main(sys.argv[1:])
