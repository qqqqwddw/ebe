import argparse
import json
import os
import sys

import deepspeed
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import tqdm
from torch.utils.tensorboard import SummaryWriter
from transformers import AutoTokenizer, CLIPImageProcessor

from model.SIDA_clip import SIDAClipForensics
from utils.caption_provider import build_captioner
from utils.experiment_io import save_evidence_visuals, save_mask_visuals, write_single_row_csv
from utils.explanation_perturbations import build_explanation_variant_inputs, parse_explanation_perturbations
from utils.forensic_explainer import ForensicExplainer
from utils.SID_Set_clip import CustomDataset, collate_fn
from utils.batch_sampler import BatchSampler
from utils.utils import AverageMeter, Summary, dict_to_cuda, intersectionAndUnionGPU


def parse_args(args):
    parser = argparse.ArgumentParser(description="Test CLIP-based SIDA")
    parser.add_argument("--local_rank", "--local-rank", dest="local_rank", default=0, type=int)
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
    parser.add_argument("--precision", default="fp16", choices=["fp32", "bf16", "fp16"])
    parser.add_argument("--vis_save_path", default="./vis_output", type=str)
    parser.add_argument("--image_size", default=1024, type=int)
    parser.add_argument("--model_max_length", default=512, type=int)
    parser.add_argument("--out_dim", default=256, type=int)
    parser.add_argument("--test_dataset", default="test", type=str)
    parser.add_argument("--dataset_dir", default="./dataset", type=str)
    parser.add_argument("--log_base_dir", default="./runs", type=str)
    parser.add_argument("--exp_name", default="sida_clip_test", type=str)
    parser.add_argument("--batch_size", default=1, type=int)
    parser.add_argument("--test_batch_size", default=1, type=int)
    parser.add_argument("--max_samples", default=0, type=int)
    parser.add_argument("--epochs", default=10, type=int)
    parser.add_argument("--steps_per_epoch", default=500, type=int)
    parser.add_argument("--grad_accumulation_steps", default=10, type=int)
    parser.add_argument("--lr", default=0.00001, type=float)
    parser.add_argument("--num_classes", type=int, default=3)
    parser.add_argument("--use_stage1_cls", action="store_true", default=True)
    parser.add_argument("--ce_loss_weight", default=1.0, type=float)
    parser.add_argument("--workers", default=4, type=int)
    parser.add_argument("--resume", default="", type=str)
    parser.add_argument("--auto_resume", action="store_true", default=True)
    parser.add_argument("--no_test", action="store_true", default=False)
    parser.add_argument("--test_only", action="store_true", default=True)
    parser.add_argument("--cls_loss_weight", default=1.0, type=float)
    parser.add_argument("--mask_loss_weight", default=1.0, type=float)
    parser.add_argument("--bce_loss_weight", default=1.0, type=float)
    parser.add_argument("--dice_loss_weight", default=1.0, type=float)
    parser.add_argument("--lora_r", default=8, type=int)
    parser.add_argument("--lora_alpha", default=16, type=int)
    parser.add_argument("--lora_dropout", default=0.05, type=float)
    parser.add_argument("--lora_target_modules", default="q_proj,v_proj", type=str)
    parser.add_argument("--load_in_8bit", action="store_true", default=False)
    parser.add_argument("--load_in_4bit", action="store_true", default=False)
    parser.add_argument("--explanatory", default=0.1, type=float)
    parser.add_argument("--beta1", default=0.9, type=float)
    parser.add_argument("--beta2", default=0.95, type=float)
    parser.add_argument("--num_classes_per_sample", default=3, type=int)
    parser.add_argument("--print_freq", default=1, type=int)
    parser.add_argument("--start_epoch", default=0, type=int)
    parser.add_argument("--gradient_checkpointing", action="store_true", default=True)
    parser.add_argument("--train_mask_decoder", action="store_true", default=True)
    parser.add_argument("--no_train_mask_decoder", action="store_false", dest="train_mask_decoder")
    parser.add_argument("--freeze_clip_text", action="store_true", default=True)
    parser.add_argument("--unfreeze_clip_text", action="store_false", dest="freeze_clip_text")
    parser.add_argument("--use_mm_start_end", action="store_true", default=True)
    parser.add_argument("--conv_type", default="llava_v1", type=str)
    parser.add_argument("--topk_ratio", default=0.1, type=float)
    parser.add_argument("--local_fusion_weight", default=1.0, type=float)
    parser.add_argument("--local_loss_weight", default=1.0, type=float)
    parser.add_argument("--local_image_loss_weight", default=1.0, type=float)
    parser.add_argument("--local_patch_loss_weight", default=1.0, type=float)
    parser.add_argument("--local_reg_loss_weight", default=0.05, type=float)
    parser.add_argument("--patch_pos_threshold", default=0.1, type=float)
    parser.add_argument("--use_svd_residual", action="store_true", default=False)
    parser.add_argument("--svd_residual_rank", default=8, type=int)
    parser.add_argument("--svd_target_modules", default="q_proj,v_proj", type=str)
    parser.add_argument("--use_text_lora", action="store_true", default=False)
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
    parser.add_argument("--sam_prompt_mode", default="text", choices=["text", "box", "text_box"])
    parser.add_argument("--sam_box_expand_ratio", default=0.10, type=float)
    parser.add_argument("--use_dense_patch_loss", action="store_true", default=False)
    parser.add_argument("--patch_heatmap_loss_weight", default=0.0, type=float)
    parser.add_argument("--patch_focal_gamma", default=2.0, type=float)
    parser.add_argument("--patch_focal_alpha", default=0.75, type=float)
    parser.add_argument("--use_noise_prior", action="store_true", default=False)
    parser.add_argument("--noise_prior_weight", default=0.0, type=float)
    parser.add_argument("--noise_prior_loss_weight", default=0.0, type=float)
    parser.add_argument("--noise_prior_hidden_dim", default=32, type=int)
    parser.add_argument("--noise_prior_source", default="clip", choices=["clip", "sam"])
    parser.add_argument("--noise_prior_max_size", default=0, type=int)
    parser.add_argument("--use_direct_mask_decoder", action="store_true", default=False)
    parser.add_argument("--direct_mask_loss_weight", default=0.0, type=float)
    parser.add_argument("--direct_mask_hidden_dim", default=128, type=int)
    parser.add_argument("--direct_mask_fusion_weight", default=0.5, type=float)
    parser.add_argument("--direct_mask_decoder_type", default="plain", choices=["plain", "v2"])
    parser.add_argument("--mask_output_mode", default="sam", choices=["sam", "direct", "fuse"])
    parser.add_argument("--tversky_loss_weight", default=0.0, type=float)
    parser.add_argument("--tversky_alpha", default=0.7, type=float)
    parser.add_argument("--tversky_beta", default=0.3, type=float)
    parser.add_argument("--tversky_gamma", default=0.75, type=float)
    parser.add_argument("--boundary_loss_weight", default=0.0, type=float)
    parser.add_argument("--boundary_kernel", default=3, type=int)
    parser.add_argument("--mask_threshold", default=0.5, type=float)
    parser.add_argument("--official_auc_bins", default=4096, type=int)
    parser.add_argument("--mask_postprocess", action="store_true", default=False)
    parser.add_argument("--min_mask_area_ratio", default=0.001, type=float)
    parser.add_argument("--morph_kernel", default=3, type=int)
    parser.add_argument("--output_json", default="", type=str)
    parser.add_argument("--output_csv", default="", type=str)
    parser.add_argument("--analysis_output_json", default="", type=str)
    parser.add_argument("--save_visual_samples", default=0, type=int)
    parser.add_argument("--visual_output_dir", default="", type=str)
    parser.add_argument("--perturbation", default="none", choices=["none", "clean", "jpeg", "blur", "noise", "resize"])
    parser.add_argument("--jpeg_quality", default=75, type=int)
    parser.add_argument("--blur_sigma", default=1.0, type=float)
    parser.add_argument("--noise_sigma", default=5.0, type=float)
    parser.add_argument("--resize_scale", default=0.5, type=float)
    parser.add_argument("--noise_seed", default=0, type=int)
    parser.add_argument("--enable_explanation", action="store_true", default=False)
    parser.add_argument("--explain_prompt_cfg", default="./configs/explain_prompts.json", type=str)
    parser.add_argument("--explain_output_json", default="", type=str)
    parser.add_argument("--explain_region_pad_ratio", default=0.15, type=float)
    parser.add_argument("--explain_style", default="natural", choices=["natural", "structured"])
    parser.add_argument(
        "--explain_structured_visual_cues",
        action="store_true",
        default=False,
        help="When using structured explanations, render Visual Inconsistencies from the top-3 forensic cue keys.",
    )
    parser.add_argument(
        "--explanation_perturbations",
        default="predicted",
        type=str,
        help="Comma-separated explanation evidence variants: predicted,random_mask,dilated_mask,eroded_mask,random_topk.",
    )
    parser.add_argument("--enable_caption", action="store_true", default=False)
    parser.add_argument("--caption_model", default="Salesforce/blip-image-captioning-base", type=str)
    parser.add_argument("--caption_device", default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--caption_max_new_tokens", default=24, type=int)
    parser.add_argument("--caption_local_files_only", action="store_true", default=False)
    return parser.parse_args(args)


def _to_precision(input_dict, precision):
    if precision == "fp16":
        input_dict["images"] = input_dict["images"].half()
        input_dict["images_clip"] = input_dict["images_clip"].half()
    elif precision == "bf16":
        input_dict["images"] = input_dict["images"].bfloat16()
        input_dict["images_clip"] = input_dict["images_clip"].bfloat16()
    else:
        input_dict["images"] = input_dict["images"].float()
        input_dict["images_clip"] = input_dict["images_clip"].float()
    return input_dict


def _binarize_masks(mask_logits, args):
    mask_probs = torch.sigmoid(mask_logits.float())
    mask_bin = (mask_probs > args.mask_threshold).int()
    if not args.mask_postprocess:
        return mask_bin

    processed = []
    kernel_size = max(1, int(args.morph_kernel))
    kernel = None
    if kernel_size > 1:
        kernel = np.ones((kernel_size, kernel_size), np.uint8)

    for mask in mask_bin:
        mask_np = mask.detach().cpu().numpy().astype(np.uint8)
        if kernel is not None:
            mask_np = cv2.morphologyEx(mask_np, cv2.MORPH_CLOSE, kernel)

        min_area = int(args.min_mask_area_ratio * mask_np.shape[0] * mask_np.shape[1])
        if min_area > 0:
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_np, connectivity=8)
            keep = np.zeros_like(mask_np)
            for label_id in range(1, num_labels):
                if stats[label_id, cv2.CC_STAT_AREA] >= min_area:
                    keep[labels == label_id] = 1
            mask_np = keep

        processed.append(torch.tensor(mask_np, device=mask_bin.device, dtype=torch.int32))
    return torch.stack(processed, dim=0)


def _rank_output_path(path, rank, world_size):
    if world_size <= 1:
        return path
    root, ext = os.path.splitext(path)
    if not ext:
        ext = ".jsonl"
    return f"{root}_rank{rank}{ext}"


def _write_jsonl(path, payload):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _as_metric_array(value):
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        return arr.reshape(1)
    return arr


def _update_auc_histograms(mask_scores, gt_mask, pos_hist, neg_hist):
    """Approximate pixel ROC-AUC without storing every pixel score."""
    if mask_scores.numel() == 0 or gt_mask.numel() == 0:
        return
    bins = pos_hist.numel()
    scores = mask_scores.float().reshape(-1).clamp(0.0, 1.0)
    targets = gt_mask.reshape(-1).long()
    valid = targets != 255
    if not torch.any(valid):
        return
    scores = scores[valid]
    targets = targets[valid]
    bin_idx = torch.clamp((scores * (bins - 1)).long(), min=0, max=bins - 1)
    pos_idx = bin_idx[targets == 1]
    neg_idx = bin_idx[targets == 0]
    if pos_idx.numel() > 0:
        pos_hist += torch.bincount(pos_idx, minlength=bins).to(dtype=pos_hist.dtype, device=pos_hist.device)
    if neg_idx.numel() > 0:
        neg_hist += torch.bincount(neg_idx, minlength=bins).to(dtype=neg_hist.dtype, device=neg_hist.device)


def _auc_from_histograms(pos_hist, neg_hist):
    pos_total = float(pos_hist.sum().item())
    neg_total = float(neg_hist.sum().item())
    if pos_total <= 0.0 or neg_total <= 0.0:
        return 0.0
    neg_below = torch.cumsum(neg_hist, dim=0) - neg_hist
    correct_pairs = (pos_hist * neg_below).sum() + 0.5 * (pos_hist * neg_hist).sum()
    return float((correct_pairs / (pos_total * neg_total + 1e-10)).item())


def main(args):
    args = parse_args(args)
    deepspeed.init_distributed()
    log_dir = os.path.join(args.log_base_dir, args.exp_name)
    if args.local_rank == 0:
        os.makedirs(log_dir, exist_ok=True)
        writer = SummaryWriter(log_dir)
    else:
        writer = None
    if args.analysis_output_json:
        args.analysis_output_json = _rank_output_path(
            args.analysis_output_json,
            args.local_rank,
            torch.cuda.device_count(),
        )
        if args.local_rank == 0:
            os.makedirs(os.path.dirname(args.analysis_output_json) or ".", exist_ok=True)
        if os.path.exists(args.analysis_output_json):
            os.remove(args.analysis_output_json)

    with open(args.prompt_cfg, "r", encoding="utf-8") as f:
        prompt_config = json.load(f)
    args.class_names = prompt_config["class_names"]
    args.num_classes = len(args.class_names)
    args.forgery_class_name = prompt_config.get("forgery_class", args.class_names[-1])
    args.forgery_class_index = args.class_names.index(args.forgery_class_name)

    model = SIDAClipForensics(
        clip_model_name=args.clip_model,
        vision_pretrained=args.vision_pretrained,
        prompt_config=prompt_config,
        out_dim=args.out_dim,
        cls_loss_weight=args.cls_loss_weight,
        mask_loss_weight=args.mask_loss_weight,
        bce_loss_weight=args.bce_loss_weight,
        dice_loss_weight=args.dice_loss_weight,
        train_mask_decoder=args.train_mask_decoder,
        topk_ratio=args.topk_ratio,
        local_fusion_weight=args.local_fusion_weight,
        local_loss_weight=args.local_loss_weight,
        local_image_loss_weight=args.local_image_loss_weight,
        local_patch_loss_weight=args.local_patch_loss_weight,
        local_reg_loss_weight=args.local_reg_loss_weight,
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
        sam_prompt_mode=args.sam_prompt_mode,
        sam_box_expand_ratio=args.sam_box_expand_ratio,
        use_dense_patch_loss=args.use_dense_patch_loss,
        patch_heatmap_loss_weight=args.patch_heatmap_loss_weight,
        patch_focal_gamma=args.patch_focal_gamma,
        patch_focal_alpha=args.patch_focal_alpha,
        use_noise_prior=args.use_noise_prior,
        noise_prior_weight=args.noise_prior_weight,
        noise_prior_loss_weight=args.noise_prior_loss_weight,
        noise_prior_hidden_dim=args.noise_prior_hidden_dim,
        noise_prior_source=args.noise_prior_source,
        noise_prior_max_size=args.noise_prior_max_size,
        use_direct_mask_decoder=args.use_direct_mask_decoder,
        direct_mask_loss_weight=args.direct_mask_loss_weight,
        direct_mask_hidden_dim=args.direct_mask_hidden_dim,
        direct_mask_fusion_weight=args.direct_mask_fusion_weight,
        direct_mask_decoder_type=args.direct_mask_decoder_type,
        mask_output_mode=args.mask_output_mode,
        tversky_loss_weight=args.tversky_loss_weight,
        tversky_alpha=args.tversky_alpha,
        tversky_beta=args.tversky_beta,
        tversky_gamma=args.tversky_gamma,
        boundary_loss_weight=args.boundary_loss_weight,
        boundary_kernel=args.boundary_kernel,
    )

    ds_config = {
        "train_micro_batch_size_per_gpu": args.test_batch_size,
        "gradient_accumulation_steps": 1,
        "fp16": {"enabled": args.precision == "fp16"},
        "bf16": {"enabled": args.precision == "bf16"},
        "zero_optimization": {"stage": 0},
    }

    model_engine, _, _, _ = deepspeed.initialize(
        model=model,
        model_parameters=[p for p in model.parameters() if p.requires_grad],
        config=ds_config,
        training_data=None,
    )
    if args.auto_resume and len(args.resume) == 0:
        resume = os.path.join(log_dir, "ckpt_model")
        if os.path.exists(resume):
            args.resume = resume
    if args.resume:
        model_engine.load_checkpoint(
            args.resume,
            load_optimizer_states=False,
            load_lr_scheduler_states=False,
        )
        if args.local_rank == 0:
            print(f"Loaded checkpoint from: {args.resume}")
    elif args.local_rank == 0:
        print("No checkpoint provided; evaluating the base CLIP-initialized model.")

    if args.no_test:
        if args.local_rank == 0:
            print("`--no_test` is set. Exiting without evaluation.")
        return

    test_split = args.test_dataset if args.test_dataset in ["test", "validation", "val", "train"] else "test"
    if test_split == "val":
        test_split = "validation"
    test_dataset = CustomDataset(
        base_image_dir=args.dataset_dir,
        vision_tower=args.clip_model,
        split=test_split,
        image_size=args.image_size,
        max_samples=args.max_samples,
        perturbation=args.perturbation,
        jpeg_quality=args.jpeg_quality,
        blur_sigma=args.blur_sigma,
        noise_sigma=args.noise_sigma,
        resize_scale=args.resize_scale,
        noise_seed=args.noise_seed,
    )
    test_sampler = BatchSampler(
        dataset=test_dataset,
        batch_size=args.test_batch_size,
        world_size=torch.cuda.device_count(),
        rank=args.local_rank,
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_sampler=test_sampler,
        num_workers=args.workers,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    explainer = None
    captioner = None
    if args.enable_explanation:
        output_json = args.explain_output_json or os.path.join(
            log_dir,
            f"{args.exp_name}_{test_split}_explanations.jsonl",
        )
        args.explain_output_json = _rank_output_path(output_json, args.local_rank, torch.cuda.device_count())
        if os.path.exists(args.explain_output_json):
            os.remove(args.explain_output_json)
        base_model = model_engine.module if hasattr(model_engine, "module") else model_engine
        clip_image_processor = CLIPImageProcessor.from_pretrained(args.clip_model)
        clip_tokenizer = AutoTokenizer.from_pretrained(args.clip_model, use_fast=False)
        explainer = ForensicExplainer.from_files(
            clip_model=base_model.clip_model,
            clip_image_processor=clip_image_processor,
            tokenizer=clip_tokenizer,
            prompt_cfg_path=args.explain_prompt_cfg,
            device=torch.device("cuda", args.local_rank),
            region_pad_ratio=args.explain_region_pad_ratio,
            style=args.explain_style,
            structured_visual_cues=args.explain_structured_visual_cues,
        )
        captioner = build_captioner(
            enable_caption=args.enable_caption,
            caption_model=args.caption_model,
            caption_device=args.caption_device,
            caption_max_new_tokens=args.caption_max_new_tokens,
            caption_local_files_only=args.caption_local_files_only,
        )
        if args.local_rank == 0:
            print(f"Explanation output: {args.explain_output_json}")

    test(model_engine, test_loader, writer, args, explainer=explainer, captioner=captioner)


def test(model_engine, test_loader, writer, args, explainer=None, captioner=None):
    model_engine.eval()
    correct = 0
    total = 0
    num_classes = int(getattr(args, "num_classes", 3))
    forgery_class_index = int(getattr(args, "forgery_class_index", num_classes - 1))
    confusion_matrix = torch.zeros(num_classes, num_classes, device="cuda")
    intersection_meter = AverageMeter("Intersec", ":6.3f", Summary.SUM)
    union_meter = AverageMeter("Union", ":6.3f", Summary.SUM)
    acc_iou_meter = AverageMeter("gIoU", ":6.3f", Summary.SUM)
    pred_area_meter = AverageMeter("PredArea", ":6.3f", Summary.SUM)
    gt_area_meter = AverageMeter("GtArea", ":6.3f", Summary.SUM)
    mask_eval_meter = AverageMeter("MaskEval", ":6.3f", Summary.SUM)
    auc_bins = max(16, int(getattr(args, "official_auc_bins", 4096)))
    auc_pos_hist = torch.zeros(auc_bins, dtype=torch.float64, device="cuda")
    auc_neg_hist = torch.zeros(auc_bins, dtype=torch.float64, device="cuda")
    visual_saved = 0

    for input_dict in tqdm.tqdm(test_loader):
        input_dict = dict_to_cuda(input_dict)
        input_dict = _to_precision(input_dict, args.precision)
        input_dict["inference"] = True
        with torch.no_grad():
            output_dict = model_engine(**input_dict)

        logits = output_dict["logits"]
        probs = F.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)
        cls_labels = input_dict["cls_labels"]
        correct += (preds == cls_labels).sum().item()
        total += cls_labels.size(0)
        for t, p in zip(cls_labels, preds):
            confusion_matrix[t.long(), p.long()] += 1

        pred_masks = output_dict["pred_masks"]
        gt_masks = output_dict["gt_masks"]
        forged_batch_indices = [
            idx for idx, label in enumerate(cls_labels.detach().cpu().tolist()) if int(label) == forgery_class_index
        ]
        mask_by_batch = {
            batch_idx: pred_masks[forged_order]
            for forged_order, batch_idx in enumerate(forged_batch_indices)
            if len(pred_masks) > forged_order
        }
        image_paths = input_dict.get("image_paths", [])
        analysis_records = []
        if args.analysis_output_json:
            for sample_idx, image_path in enumerate(image_paths):
                pred_id = int(preds[sample_idx].item())
                analysis_records.append(
                    {
                        "dataset": "SIDA",
                        "split": args.test_dataset,
                        "image_path": image_path,
                        "gt_class_id": int(cls_labels[sample_idx].detach().cpu().item()),
                        "gt_class": args.class_names[int(cls_labels[sample_idx].detach().cpu().item())],
                        "pred_class_id": pred_id,
                        "pred_class": args.class_names[pred_id],
                        "pred_prob": float(probs[sample_idx, pred_id].detach().cpu().item()),
                        "probs": {
                            args.class_names[i]: float(probs[sample_idx, i].detach().cpu().item())
                            for i in range(num_classes)
                        },
                        "perturbation": args.perturbation,
                        "mask_threshold": args.mask_threshold,
                    }
                )
        if explainer is not None:
            patch_scores = output_dict.get("patch_scores")
            topk_idx = output_dict.get("topk_idx")
            noise_patch_scores = output_dict.get("noise_patch_scores")
            explanation_variants = parse_explanation_perturbations(args.explanation_perturbations)
            for sample_idx, image_path in enumerate(image_paths):
                pred_id = int(preds[sample_idx].item())
                class_name = args.class_names[pred_id]
                sample_patch_scores = (
                    patch_scores[sample_idx : sample_idx + 1] if torch.is_tensor(patch_scores) else None
                )
                sample_topk_idx = topk_idx[sample_idx] if torch.is_tensor(topk_idx) else None
                sample_noise_scores = (
                    noise_patch_scores[sample_idx : sample_idx + 1]
                    if torch.is_tensor(noise_patch_scores)
                    else None
                )
                image_caption = captioner.generate(image_path) if captioner is not None else None
                explain_mask = mask_by_batch.get(sample_idx)
                for explain_variant in explanation_variants:
                    variant_mask, variant_topk = build_explanation_variant_inputs(
                        pred_mask=explain_mask,
                        topk_idx=sample_topk_idx,
                        patch_scores=sample_patch_scores,
                        variant=explain_variant,
                        seed_key=f"{image_path}|{sample_idx}",
                    )
                    region_caption = (
                        captioner.generate_region(image_path, variant_mask) if captioner is not None else None
                    )
                    result = explainer.describe(
                        image_path=image_path,
                        class_name=class_name,
                        pred_mask=variant_mask,
                        topk_idx=variant_topk,
                        patch_scores=sample_patch_scores,
                        noise_scores=sample_noise_scores,
                        pred_prob=float(probs[sample_idx, pred_id].detach().cpu().item()),
                        image_caption=image_caption,
                        region_caption=region_caption,
                    ).to_dict()
                    result.update(
                        {
                            "explanation_perturbation": explain_variant,
                            "pred_class": class_name,
                            "pred_class_id": pred_id,
                            "gt_class_id": int(cls_labels[sample_idx].detach().cpu().item()),
                            "probs": {
                                args.class_names[i]: float(probs[sample_idx, i].detach().cpu().item())
                                for i in range(num_classes)
                            },
                        }
                    )
                    _write_jsonl(args.explain_output_json, result)

        for forged_order, batch_idx in enumerate(forged_batch_indices):
            gt_mask = gt_masks[forged_order] if len(gt_masks) > forged_order else input_dict["masks_list"][batch_idx]
            gt_mask = gt_mask.int()
            if len(pred_masks) <= forged_order:
                pred_mask = torch.zeros_like(gt_mask).int()
                pred_score = torch.zeros_like(gt_mask, dtype=torch.float32)
            else:
                pred_score = torch.sigmoid(pred_masks[forged_order].float())
                pred_mask = _binarize_masks(pred_masks[forged_order], args)
            _update_auc_histograms(pred_score, gt_mask, auc_pos_hist, auc_neg_hist)

            intersection, union, acc_iou = 0.0, 0.0, 0.0
            pred_area, gt_area = 0.0, 0.0
            for mask_i, output_i in zip(gt_mask, pred_mask):
                intersection_i, union_i, _ = intersectionAndUnionGPU(
                    output_i.contiguous().clone(),
                    mask_i.contiguous(),
                    2,
                    ignore_index=255,
                )
                intersection += intersection_i
                union += union_i
                acc_iou += intersection_i / (union_i + 1e-5)
                acc_iou[union_i == 0] += 1.0
                pred_area += (output_i == 1).sum().float()
                gt_area += (mask_i == 1).sum().float()
            intersection, union = intersection.cpu().numpy(), union.cpu().numpy()
            acc_iou_np = acc_iou.cpu().numpy() / max(gt_mask.shape[0], 1)
            intersection_meter.update(intersection)
            union_meter.update(union)
            acc_iou_meter.update(acc_iou_np, n=gt_mask.shape[0])
            pred_area_meter.update(float(pred_area.item()), n=1)
            gt_area_meter.update(float(gt_area.item()), n=1)
            mask_eval_meter.update(1, n=1)
            if analysis_records:
                record = analysis_records[batch_idx]
                record.update(
                    {
                        "mask_iou": float(acc_iou_np[1]) if len(acc_iou_np) > 1 else 0.0,
                        "gt_mask_area": float(gt_area.item()),
                        "pred_mask_area": float(pred_area.item()),
                        "gt_mask_area_ratio": float(gt_area.item() / max(gt_mask.numel(), 1)),
                        "pred_mask_area_ratio": float(pred_area.item() / max(pred_mask.numel(), 1)),
                    }
                )
            if (
                args.save_visual_samples > 0
                and visual_saved < args.save_visual_samples
                and batch_idx < len(image_paths)
            ):
                visual_dir = args.visual_output_dir or os.path.join(args.log_base_dir, args.exp_name, "visual_samples")
                prefix = f"sida_{visual_saved:05d}_{os.path.splitext(os.path.basename(image_paths[batch_idx]))[0]}"
                sample_topk = topk_idx[batch_idx] if torch.is_tensor(topk_idx) else None
                sample_patch_scores = (
                    patch_scores[batch_idx : batch_idx + 1] if torch.is_tensor(patch_scores) else None
                )
                paths = save_evidence_visuals(
                    image_path=image_paths[batch_idx],
                    pred_mask=pred_mask,
                    gt_mask=gt_mask,
                    output_dir=visual_dir,
                    prefix=prefix,
                    topk_idx=sample_topk,
                    patch_scores=sample_patch_scores,
                )
                if not paths:
                    paths = save_mask_visuals(image_paths[batch_idx], pred_mask, visual_dir, prefix)
                if analysis_records:
                    analysis_records[batch_idx].update(paths)
                visual_saved += 1

        if args.analysis_output_json and analysis_records:
            for record in analysis_records:
                _write_jsonl(args.analysis_output_json, record)

    intersection_meter.all_reduce()
    union_meter.all_reduce()
    acc_iou_meter.all_reduce()
    pred_area_meter.all_reduce()
    gt_area_meter.all_reduce()
    mask_eval_meter.all_reduce()
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(auc_pos_hist, op=torch.distributed.ReduceOp.SUM)
        torch.distributed.all_reduce(auc_neg_hist, op=torch.distributed.ReduceOp.SUM)
        count_tensor = torch.tensor([correct, total], dtype=torch.float64, device="cuda")
        torch.distributed.all_reduce(count_tensor, op=torch.distributed.ReduceOp.SUM)
        correct = int(count_tensor[0].item())
        total = int(count_tensor[1].item())
        torch.distributed.all_reduce(confusion_matrix, op=torch.distributed.ReduceOp.SUM)

    intersection_sum = _as_metric_array(intersection_meter.sum)
    union_sum = _as_metric_array(union_meter.sum)
    acc_iou_avg = _as_metric_array(acc_iou_meter.avg)
    iou_class = intersection_sum / (union_sum + 1e-10)
    ciou = float(iou_class[1]) if iou_class.size > 1 else 0.0
    giou = float(acc_iou_avg[1]) if acc_iou_avg.size > 1 else 0.0
    fg_intersection = float(intersection_sum[1]) if intersection_sum.size > 1 else 0.0
    pixel_precision = fg_intersection / (float(pred_area_meter.sum) + 1e-10)
    pixel_recall = fg_intersection / (float(gt_area_meter.sum) + 1e-10)
    pixel_f1 = 2.0 * pixel_precision * pixel_recall / (pixel_precision + pixel_recall + 1e-10)
    localization_auc = _auc_from_histograms(auc_pos_hist, auc_neg_hist)
    accuracy = correct / max(total, 1) * 100.0
    confusion_cpu = confusion_matrix.detach().cpu()
    per_class = {}
    per_class_official = {}
    macro_f1_values = []
    macro_acc_values = []
    for class_idx, class_name in enumerate(args.class_names):
        tp = float(confusion_cpu[class_idx, class_idx].item())
        fp = float(confusion_cpu[:, class_idx].sum().item() - tp)
        fn = float(confusion_cpu[class_idx, :].sum().item() - tp)
        class_precision = tp / max(tp + fp, 1.0)
        class_recall = tp / max(tp + fn, 1.0)
        class_f1 = 2.0 * class_precision * class_recall / max(class_precision + class_recall, 1e-10)
        macro_f1_values.append(class_f1)
        macro_acc_values.append(class_recall)
        per_class[class_name] = {
            "precision": class_precision,
            "recall": class_recall,
            "f1": class_f1,
        }
        per_class_official[class_name] = {
            "acc": class_recall,
            "f1": class_f1,
        }
    macro_f1 = float(sum(macro_f1_values) / max(len(macro_f1_values), 1))
    official_overall_acc = float(sum(macro_acc_values) / max(len(macro_acc_values), 1))
    official_overall_f1 = macro_f1
    result_row = {
        "dataset": "SIDA",
        "split": args.test_dataset,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "giou": float(giou),
        "ciou": float(ciou),
        "pixel_precision": float(pixel_precision),
        "pixel_recall": float(pixel_recall),
        "pixel_f1": float(pixel_f1),
        "official_overall_acc": official_overall_acc,
        "official_overall_f1": official_overall_f1,
        "official_localization_auc": localization_auc,
        "official_localization_f1": float(pixel_f1),
        "official_localization_iou": float(ciou),
        "official_mean_iou": float(giou),
        "mask_eval_count": int(mask_eval_meter.sum),
        "mask_threshold": float(args.mask_threshold),
        "perturbation": args.perturbation,
    }
    for class_name, metrics in per_class_official.items():
        key = class_name.lower().replace(" ", "_").replace("-", "_")
        result_row[f"{key}_acc"] = float(metrics["acc"])
        result_row[f"{key}_f1"] = float(metrics["f1"])

    if args.local_rank == 0:
        print(f"\nTest Results")
        print(f"accuracy={accuracy:.4f}, macro_f1={macro_f1:.4f}, giou={giou:.4f}, ciou={ciou:.4f}")
        print(
            f"fg_mean_iou={giou:.4f}, fg_global_iou={ciou:.4f}, "
            f"pixel_precision={pixel_precision:.4f}, pixel_recall={pixel_recall:.4f}, "
            f"pixel_f1={pixel_f1:.4f}, mask_eval_count={int(mask_eval_meter.sum)}"
        )
        print(
            f"official_sida: overall_acc={official_overall_acc:.4f}, "
            f"overall_f1={official_overall_f1:.4f}, loc_auc={localization_auc:.4f}, "
            f"loc_f1={pixel_f1:.4f}, loc_iou={ciou:.4f}"
        )
        print("Confusion matrix:")
        print(confusion_cpu)
        if args.output_json:
            os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)
            with open(args.output_json, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        **result_row,
                        "per_class": per_class,
                        "official_per_class": per_class_official,
                        "confusion_matrix": confusion_cpu.tolist(),
                    },
                    f,
                    ensure_ascii=False,
                    indent=2,
                )
            print(f"Saved JSON: {args.output_json}")
        if args.output_csv:
            write_single_row_csv(args.output_csv, result_row)
            print(f"Saved CSV: {args.output_csv}")
        if writer is not None:
            writer.add_scalar("test/accuracy", accuracy, 0)
            writer.add_scalar("test/macro_f1", macro_f1, 0)
            writer.add_scalar("test/giou", giou, 0)
            writer.add_scalar("test/ciou", ciou, 0)
            writer.add_scalar("test/fg_mean_iou", giou, 0)
            writer.add_scalar("test/fg_global_iou", ciou, 0)
            writer.add_scalar("test/pixel_precision", pixel_precision, 0)
            writer.add_scalar("test/pixel_recall", pixel_recall, 0)
            writer.add_scalar("test/pixel_f1", pixel_f1, 0)
            writer.add_scalar("test/official_localization_auc", localization_auc, 0)
            writer.add_scalar("test/official_localization_iou", ciou, 0)


if __name__ == "__main__":
    main(sys.argv[1:])
