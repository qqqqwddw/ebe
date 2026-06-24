import argparse
import csv
import json
import os
import sys

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import cv2
import deepspeed
import numpy as np
import torch
import torch.nn.functional as F
import tqdm
from torch.utils.tensorboard import SummaryWriter
from transformers import AutoTokenizer, CLIPImageProcessor

from model.SIDA_clip import SIDAClipForensics
from utils.BRGenDataset_clip import BRGenDataset, collate_fn
from utils.caption_provider import build_captioner
from utils.explanation_perturbations import build_explanation_variant_inputs, parse_explanation_perturbations
from utils.experiment_io import save_mask_visuals
from utils.forensic_explainer import ForensicExplainer
from utils.utils import AverageMeter, Summary, dict_to_cuda, intersectionAndUnionGPU


def parse_args(args):
    parser = argparse.ArgumentParser(description="Test SIDA-CLIP on BR-Gen official JSON protocol")
    parser.add_argument("--local_rank", "--local-rank", dest="local_rank", default=0, type=int)
    parser.add_argument(
        "--clip_model",
        "--version",
        "--vision-tower",
        dest="clip_model",
        default="openai/clip-vit-large-patch14",
        type=str,
    )
    parser.add_argument("--prompt_cfg", default="./configs/brgen_clip_prompts.json", type=str)
    parser.add_argument("--vision_pretrained", default="PATH_TO_SAM_ViT-H", type=str)
    parser.add_argument("--precision", default="fp16", choices=["fp32", "bf16", "fp16"])
    parser.add_argument("--image_size", default=1024, type=int)
    parser.add_argument("--out_dim", default=256, type=int)
    parser.add_argument("--brgen_root", default="/path/to/BR-Gen", type=str)
    parser.add_argument("--json_dir", default="/path/to/brgen_jsons", type=str)
    parser.add_argument("--real_json", default="", type=str)
    parser.add_argument("--eval_splits", default="mani,gan,diffusion,background,stuff", type=str)
    parser.add_argument("--log_base_dir", default="./runs", type=str)
    parser.add_argument("--exp_name", default="sida_clip_brgen_test", type=str)
    parser.add_argument("--test_batch_size", default=1, type=int)
    parser.add_argument("--workers", default=4, type=int)
    parser.add_argument("--resume", default="", type=str)
    parser.add_argument("--auto_resume", action="store_true", default=True)
    parser.add_argument("--cls_loss_weight", default=1.0, type=float)
    parser.add_argument("--mask_loss_weight", default=1.0, type=float)
    parser.add_argument("--bce_loss_weight", default=1.0, type=float)
    parser.add_argument("--dice_loss_weight", default=1.0, type=float)
    parser.add_argument("--train_mask_decoder", action="store_true", default=True)
    parser.add_argument("--no_train_mask_decoder", action="store_false", dest="train_mask_decoder")
    parser.add_argument("--freeze_clip_text", action="store_true", default=True)
    parser.add_argument("--unfreeze_clip_text", action="store_false", dest="freeze_clip_text")
    parser.add_argument("--use_gt_cls_for_seg_train", action="store_true", default=True)
    parser.add_argument("--no_gt_cls_for_seg_train", action="store_false", dest="use_gt_cls_for_seg_train")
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
    parser.add_argument("--score_threshold", default=0.5, type=float)
    parser.add_argument("--mask_postprocess", action="store_true", default=False)
    parser.add_argument("--min_mask_area_ratio", default=0.001, type=float)
    parser.add_argument("--morph_kernel", default=3, type=int)
    parser.add_argument("--max_samples", default=0, type=int)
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


def _split_to_json(args, split):
    split = split.strip().lower()
    mapping = {
        "mani": "mani_val.json",
        "manipulated": "mani_val.json",
        "gan": "gan_val.json",
        "diffusion": "diffusion_val.json",
        "background": "background_val.json",
        "stuff": "stuff_val.json",
    }
    if split not in mapping:
        raise ValueError(f"Unsupported BR-Gen split={split}. Use one of: {', '.join(mapping)}")
    return split, os.path.join(args.json_dir, mapping[split])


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
    kernel = np.ones((kernel_size, kernel_size), np.uint8) if kernel_size > 1 else None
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


def _auc_roc(labels, scores):
    labels = np.asarray(labels).astype(np.int64)
    scores = np.asarray(scores).astype(np.float64)
    pos_count = int((labels == 1).sum())
    neg_count = int((labels == 0).sum())
    if pos_count == 0 or neg_count == 0:
        return 0.0
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    return float((ranks[labels == 1].sum() - pos_count * (pos_count + 1) / 2.0) / (pos_count * neg_count))


def _binary_metrics(labels, scores, threshold):
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    preds = (scores >= threshold).astype(np.int64)
    tp = int(((labels == 1) & (preds == 1)).sum())
    fp = int(((labels == 0) & (preds == 1)).sum())
    tn = int(((labels == 0) & (preds == 0)).sum())
    fn = int(((labels == 1) & (preds == 0)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    real_recall = tn / max(tn + fp, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-10)
    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "real_recall": real_recall,
        "f1": f1,
        "auc": _auc_roc(labels, scores),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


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


def build_model(args, prompt_config):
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
        use_gt_cls_for_seg_train=args.use_gt_cls_for_seg_train,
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
    torch_dtype = torch.float32
    if args.precision == "bf16":
        torch_dtype = torch.bfloat16
    elif args.precision == "fp16":
        torch_dtype = torch.float16
    return model.to(dtype=torch_dtype, device=torch.device("cuda", args.local_rank))


def main(argv):
    args = parse_args(argv)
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

    model = build_model(args, prompt_config)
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
        resume = os.path.join(args.log_base_dir, args.exp_name, "ckpt_model")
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
        print("No checkpoint provided; evaluating base CLIP-initialized model.")

    explainer = None
    captioner = None
    if args.enable_explanation:
        output_json = args.explain_output_json or os.path.join(
            log_dir,
            f"{args.exp_name}_brgen_explanations.jsonl",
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

    real_json = args.real_json or os.path.join(args.json_dir, "real_val.json")
    split_names = [item.strip() for item in args.eval_splits.split(",") if item.strip()]
    rows = []
    for raw_split in split_names:
        split, split_json = _split_to_json(args, raw_split)
        dataset = BRGenDataset(
            root_dir=args.brgen_root,
            json_files=[real_json, split_json],
            vision_tower=args.clip_model,
            image_size=args.image_size,
            inference=True,
            max_samples=args.max_samples,
            perturbation=args.perturbation,
            jpeg_quality=args.jpeg_quality,
            blur_sigma=args.blur_sigma,
            noise_sigma=args.noise_sigma,
            resize_scale=args.resize_scale,
            noise_seed=args.noise_seed,
        )
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=args.test_batch_size,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=True,
            collate_fn=collate_fn,
            drop_last=False,
        )
        metrics = test_one_split(model_engine, loader, args, split, explainer=explainer, captioner=captioner)
        rows.append(metrics)
        if writer is not None and args.local_rank == 0:
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    writer.add_scalar(f"{split}/{key}", value, 0)

    if args.local_rank == 0:
        print("\nBR-Gen Protocol Summary")
        header = [
            "Split",
            "RealRecall@50",
            "F1",
            "AUC",
            "Recall@50",
            "IoU",
            "GANR@50",
            "DiffusionR@50",
            "BackgroundR@50",
            "StuffR@50",
        ]
        print("\t".join(header))
        for row in rows:
            print(
                "\t".join(
                    [
                        row["Split"],
                        f"{row['RealRecall@50']:.4f}",
                        f"{row['F1']:.4f}",
                        f"{row['AUC']:.4f}",
                        f"{row['Recall@50']:.4f}",
                        f"{row['IoU']:.4f}",
                        f"{row['GANR@50']:.4f}",
                        f"{row['DiffusionR@50']:.4f}",
                        f"{row['BackgroundR@50']:.4f}",
                        f"{row['StuffR@50']:.4f}",
                    ]
                )
            )

        output_csv = args.output_csv or os.path.join(log_dir, "brgen_protocol_results.csv")
        with open(output_csv, "w", newline="", encoding="utf-8") as f:
            writer_csv = csv.DictWriter(f, fieldnames=header)
            writer_csv.writeheader()
            writer_csv.writerows([{key: row[key] for key in header} for row in rows])
        print(f"Saved CSV: {output_csv}")


def _subtype_recall(labels, preds, metadata, predicate):
    indices = [
        idx
        for idx, (label, meta) in enumerate(zip(labels, metadata))
        if int(label) == 1 and predicate(meta)
    ]
    if not indices:
        return 0.0
    hits = sum(1 for idx in indices if int(preds[idx]) == 1)
    return hits / len(indices)


def test_one_split(model_engine, loader, args, split, explainer=None, captioner=None):
    model_engine.eval()
    labels = []
    scores = []
    metadata = []
    intersection_meter = AverageMeter("Intersec", ":6.3f", Summary.SUM)
    union_meter = AverageMeter("Union", ":6.3f", Summary.SUM)
    mean_iou_meter = AverageMeter("gIoU", ":6.3f", Summary.SUM)
    pred_area_meter = AverageMeter("PredArea", ":6.3f", Summary.SUM)
    gt_area_meter = AverageMeter("GtArea", ":6.3f", Summary.SUM)
    mask_eval_meter = AverageMeter("MaskEval", ":6.3f", Summary.SUM)
    visual_saved = 0

    for input_dict in tqdm.tqdm(loader, desc=f"BR-Gen/{split}"):
        input_dict = dict_to_cuda(input_dict)
        _to_precision(input_dict, args.precision)
        input_dict["inference"] = True
        with torch.no_grad():
            output_dict = model_engine(**input_dict)

        probs = F.softmax(output_dict["logits"], dim=1)
        forged_scores = probs[:, args.forgery_class_index]
        cls_labels = input_dict["cls_labels"]
        labels.extend(cls_labels.detach().cpu().tolist())
        scores.extend(forged_scores.detach().cpu().tolist())
        metadata.extend(input_dict.get("metadata", [{} for _ in range(cls_labels.size(0))]))

        forged_batch_indices = [
            idx for idx, label in enumerate(cls_labels.detach().cpu().tolist()) if int(label) == args.forgery_class_index
        ]
        pred_masks = output_dict["pred_masks"]
        gt_masks = output_dict["gt_masks"]
        mask_by_batch = {
            batch_idx: pred_masks[forged_order]
            for forged_order, batch_idx in enumerate(forged_batch_indices)
            if len(pred_masks) > forged_order
        }
        image_paths = input_dict.get("image_paths", [])
        batch_metadata = input_dict.get("metadata", [{} for _ in range(cls_labels.size(0))])
        pred_ids = (forged_scores >= args.score_threshold).long()
        analysis_records = []
        if args.analysis_output_json:
            for sample_idx, image_path in enumerate(image_paths):
                pred_id = int(pred_ids[sample_idx].item())
                gt_id = int(cls_labels[sample_idx].detach().cpu().item())
                analysis_records.append(
                    {
                        "dataset": "BR-Gen",
                        "split": split,
                        "image_path": image_path,
                        "gt_class_id": gt_id,
                        "gt_class": args.class_names[gt_id],
                        "pred_class_id": pred_id,
                        "pred_class": args.class_names[pred_id],
                        "pred_prob": float(probs[sample_idx, pred_id].detach().cpu().item()),
                        "forged_score": float(forged_scores[sample_idx].detach().cpu().item()),
                        "score_threshold": float(args.score_threshold),
                        "mask_threshold": float(args.mask_threshold),
                        "perturbation": args.perturbation,
                        "probs": {
                            args.class_names[i]: float(probs[sample_idx, i].detach().cpu().item())
                            for i in range(args.num_classes)
                        },
                        "metadata": batch_metadata[sample_idx] if sample_idx < len(batch_metadata) else {},
                    }
                )
        if explainer is not None:
            patch_scores = output_dict.get("patch_scores")
            topk_idx = output_dict.get("topk_idx")
            noise_patch_scores = output_dict.get("noise_patch_scores")
            explanation_variants = parse_explanation_perturbations(args.explanation_perturbations)
            for sample_idx, image_path in enumerate(image_paths):
                pred_id = int(pred_ids[sample_idx].item())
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
                        seed_key=f"{split}|{image_path}|{sample_idx}",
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
                            "split": split,
                            "pred_class": class_name,
                            "pred_class_id": pred_id,
                            "gt_class_id": int(cls_labels[sample_idx].detach().cpu().item()),
                            "forged_score": float(forged_scores[sample_idx].detach().cpu().item()),
                            "probs": {
                                args.class_names[i]: float(probs[sample_idx, i].detach().cpu().item())
                                for i in range(args.num_classes)
                            },
                            "metadata": batch_metadata[sample_idx] if sample_idx < len(batch_metadata) else {},
                        }
                    )
                    _write_jsonl(args.explain_output_json, result)

        for forged_order, batch_idx in enumerate(forged_batch_indices):
            gt_mask = gt_masks[forged_order] if len(gt_masks) > forged_order else input_dict["masks_list"][batch_idx]
            gt_mask = gt_mask.int()
            if len(pred_masks) <= forged_order:
                pred_mask = torch.zeros_like(gt_mask).int()
            else:
                pred_mask = _binarize_masks(pred_masks[forged_order], args)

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

            intersection_meter.update(intersection.cpu().numpy())
            union_meter.update(union.cpu().numpy())
            acc_iou_np = acc_iou.cpu().numpy() / max(gt_mask.shape[0], 1)
            mean_iou_meter.update(acc_iou_np, n=gt_mask.shape[0])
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
                base = os.path.splitext(os.path.basename(image_paths[batch_idx]))[0]
                prefix = f"brgen_{split}_{visual_saved:05d}_{base}"
                paths = save_mask_visuals(image_paths[batch_idx], pred_mask, visual_dir, prefix)
                if analysis_records:
                    analysis_records[batch_idx].update(paths)
                visual_saved += 1

        if args.analysis_output_json and analysis_records:
            for record in analysis_records:
                _write_jsonl(args.analysis_output_json, record)

    intersection_meter.all_reduce()
    union_meter.all_reduce()
    mean_iou_meter.all_reduce()
    pred_area_meter.all_reduce()
    gt_area_meter.all_reduce()
    mask_eval_meter.all_reduce()

    base = _binary_metrics(labels, scores, threshold=args.score_threshold)
    preds = (np.asarray(scores) >= args.score_threshold).astype(np.int64).tolist()
    intersection_sum = _as_metric_array(intersection_meter.sum)
    union_sum = _as_metric_array(union_meter.sum)
    mean_iou_avg = _as_metric_array(mean_iou_meter.avg)
    iou_class = intersection_sum / (union_sum + 1e-10)
    global_iou = float(iou_class[1]) if iou_class.size > 1 else 0.0
    mean_iou = float(mean_iou_avg[1]) if mean_iou_avg.size > 1 else 0.0
    fg_intersection = float(intersection_sum[1]) if intersection_sum.size > 1 else 0.0
    pixel_precision = fg_intersection / (float(pred_area_meter.sum) + 1e-10)
    pixel_recall = fg_intersection / (float(gt_area_meter.sum) + 1e-10)
    pixel_f1 = 2.0 * pixel_precision * pixel_recall / (pixel_precision + pixel_recall + 1e-10)

    row = {
        "Split": split,
        "RealRecall@50": base["real_recall"],
        "F1": base["f1"],
        "AUC": base["auc"],
        "Recall@50": base["recall"],
        "IoU": global_iou,
        "GANR@50": _subtype_recall(
            labels, preds, metadata, lambda meta: str(meta.get("generation_type", "")).lower() == "gan"
        ),
        "DiffusionR@50": _subtype_recall(
            labels, preds, metadata, lambda meta: str(meta.get("generation_type", "")).lower() == "diffusion"
        ),
        "BackgroundR@50": _subtype_recall(
            labels, preds, metadata, lambda meta: str(meta.get("mask_type", "")).lower() == "background"
        ),
        "StuffR@50": _subtype_recall(
            labels, preds, metadata, lambda meta: str(meta.get("mask_type", "")).lower() == "stuff"
        ),
    }
    if args.local_rank == 0:
        print(f"\nBR-Gen/{split} Results")
        print(
            f"RealRecall@50={row['RealRecall@50']:.4f}, F1={row['F1']:.4f}, "
            f"AUC={row['AUC']:.4f}, Recall@50={row['Recall@50']:.4f}, IoU={row['IoU']:.4f}"
        )
        print(
            f"GANR@50={row['GANR@50']:.4f}, DiffusionR@50={row['DiffusionR@50']:.4f}, "
            f"BackgroundR@50={row['BackgroundR@50']:.4f}, StuffR@50={row['StuffR@50']:.4f}"
        )
        print(
            f"fg_mean_iou={mean_iou:.4f}, fg_global_iou={global_iou:.4f}, "
            f"pixel_precision={pixel_precision:.4f}, pixel_recall={pixel_recall:.4f}, "
            f"pixel_f1={pixel_f1:.4f}, mask_eval_count={int(mask_eval_meter.sum)}"
        )
        print(f"confusion: tp={base['tp']}, fp={base['fp']}, tn={base['tn']}, fn={base['fn']}")
    return row


if __name__ == "__main__":
    main(sys.argv[1:])

