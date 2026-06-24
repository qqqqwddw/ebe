import argparse
import json
import os
import shutil
import sys
import time
from itertools import islice
from functools import partial

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import deepspeed
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import tqdm
from torch.utils.tensorboard import SummaryWriter

from model.SIDA_clip import SIDAClipForensics
from utils.SID_Set_clip import CustomDataset, collate_fn
from utils.batch_sampler import BatchSampler
from utils.utils import (
    AverageMeter,
    ProgressMeter,
    Summary,
    dict_to_cuda,
    intersectionAndUnionGPU,
)


def parse_args(args):
    parser = argparse.ArgumentParser(description="Train CLIP-based SIDA")
    parser.add_argument("--local_rank", "--local-rank", dest="local_rank", default=0, type=int, help="node rank")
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
    parser.add_argument("--dataset_dir", default="./dataset", type=str)
    parser.add_argument("--val_dataset", default="val", type=str)
    parser.add_argument("--log_base_dir", default="./runs", type=str)
    parser.add_argument("--exp_name", default="sida_clip", type=str)
    parser.add_argument("--epochs", default=10, type=int)
    parser.add_argument("--steps_per_epoch", default=500, type=int)
    parser.add_argument("--batch_size", default=2, type=int)
    parser.add_argument("--grad_accumulation_steps", default=10, type=int)
    parser.add_argument("--val_batch_size", default=1, type=int)
    parser.add_argument("--workers", default=4, type=int)
    parser.add_argument("--val_workers", default=-1, type=int)
    parser.add_argument("--prefetch_factor", default=2, type=int)
    parser.add_argument("--persistent_workers", default=1, type=int)
    parser.add_argument("--cudnn_benchmark", default=1, type=int)
    parser.add_argument("--lr", default=1e-4, type=float)
    parser.add_argument("--beta1", default=0.9, type=float)
    parser.add_argument("--beta2", default=0.95, type=float)
    parser.add_argument("--num_classes", type=int, default=3)
    parser.add_argument("--use_stage1_cls", action="store_true", default=True)
    parser.add_argument("--ce_loss_weight", default=1.0, type=float)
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
    parser.add_argument("--num_classes_per_sample", default=3, type=int)
    parser.add_argument("--exclude_val", action="store_true", default=False)
    parser.add_argument("--freeze_clip_vision", action="store_true", default=False)
    parser.add_argument("--freeze_clip_text", action="store_true", default=True)
    parser.add_argument("--unfreeze_clip_text", action="store_false", dest="freeze_clip_text")
    parser.add_argument("--train_mask_decoder", action="store_true", default=True)
    parser.add_argument("--gradient_checkpointing", action="store_true", default=True)
    parser.add_argument("--use_mm_start_end", action="store_true", default=True)
    parser.add_argument("--conv_type", default="llava_v1", type=str)
    parser.add_argument("--use_gt_cls_for_seg_train", action="store_true", default=True)
    parser.add_argument("--no_gt_cls_for_seg_train", action="store_false", dest="use_gt_cls_for_seg_train")
    parser.add_argument("--no_train_mask_decoder", action="store_false", dest="train_mask_decoder")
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
    parser.add_argument("--lga_loss_weight", default=0.3, type=float)
    parser.add_argument("--lga_beta", default=0.5, type=float)
    parser.add_argument("--lga_tau", default=1.0, type=float)
    parser.add_argument("--lga_patch_temp", default=1.0, type=float)
    parser.add_argument("--lga_context_tokens", default=8, type=int)
    parser.add_argument("--lga_prompt_init", default="x", type=str)
    parser.add_argument("--lga_warmup_epochs", default=2.0, type=float)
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
    parser.add_argument("--mask_postprocess", action="store_true", default=False)
    parser.add_argument("--min_mask_area_ratio", default=0.001, type=float)
    parser.add_argument("--morph_kernel", default=3, type=int)
    parser.add_argument("--no_eval", action="store_true", default=False)
    parser.add_argument("--eval_only", action="store_true", default=False)
    parser.add_argument("--resume", default="", type=str)
    parser.add_argument("--auto_resume", action="store_true", default=True)
    parser.add_argument("--print_freq", default=1, type=int)
    parser.add_argument("--start_epoch", default=0, type=int)
    parser.add_argument("--validation_epochs", default="1,3,5,7,10", type=str)
    parser.add_argument(
        "--fast_val_ratio",
        default=0.1,
        type=float,
        help="Fraction of validation batches to run during training. Set to 1.0 for full validation.",
    )
    parser.add_argument(
        "--run_final_test",
        action="store_true",
        default=False,
        help="Run a full test pass on the best checkpoint after training finishes.",
    )
    parser.add_argument("--final_test_dataset", default="test", type=str)
    return parser.parse_args(args)


def _write_best_checkpoint_info(args, epoch, acc, giou, ciou, pixel_f1, save_dir):
    if args.local_rank == 0:
        payload = {
            "best_epoch": int(epoch + 1),
            "checkpoint_dir": save_dir,
            "selection_order": ["pixel_f1", "ciou", "giou", "accuracy"],
            "accuracy": float(acc),
            "giou": float(giou),
            "ciou": float(ciou),
            "pixel_f1": float(pixel_f1),
        }
        output_path = os.path.join(args.log_dir, "best_checkpoint_info.json")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)


def _dataloader_worker_kwargs(num_workers, prefetch_factor, persistent_workers):
    kwargs = {"num_workers": num_workers, "pin_memory": True}
    if num_workers > 0:
        kwargs["prefetch_factor"] = max(1, int(prefetch_factor))
        kwargs["persistent_workers"] = bool(persistent_workers)
    return kwargs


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


def main(args):
    args = parse_args(args)
    deepspeed.init_distributed()
    if args.cudnn_benchmark:
        torch.backends.cudnn.benchmark = True
    args.log_dir = os.path.join(args.log_base_dir, args.exp_name)
    if args.local_rank == 0:
        os.makedirs(args.log_dir, exist_ok=True)
        writer = SummaryWriter(args.log_dir)
    else:
        writer = None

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

    if args.freeze_clip_vision:
        if args.use_svd_residual and args.local_rank == 0:
            print("`freeze_clip_vision` is ignored because `use_svd_residual` is enabled.")
        else:
            for p in model.clip_model.vision_model.parameters():
                p.requires_grad = False
            for p in model.clip_model.visual_projection.parameters():
                p.requires_grad = False
    if args.freeze_clip_text:
        if args.use_text_lora and args.local_rank == 0:
            print("`freeze_clip_text` is ignored because `use_text_lora` already freezes base text weights.")
        else:
            for p in model.clip_model.text_model.parameters():
                p.requires_grad = False
            for p in model.clip_model.text_projection.parameters():
                p.requires_grad = False

    torch_dtype = torch.float32
    if args.precision == "bf16":
        torch_dtype = torch.bfloat16
    elif args.precision == "fp16":
        torch_dtype = torch.float16
    model = model.to(dtype=torch_dtype, device=torch.device("cuda", args.local_rank))

    train_dataset = CustomDataset(
        base_image_dir=args.dataset_dir,
        vision_tower=args.clip_model,
        split="train",
        image_size=args.image_size,
    )
    val_split = args.val_dataset if args.val_dataset in ["validation", "val", "test", "train"] else "validation"
    if val_split == "val":
        val_split = "validation"
    if not args.no_eval:
        val_dataset = CustomDataset(
            base_image_dir=args.dataset_dir,
            vision_tower=args.clip_model,
            split=val_split,
            image_size=args.image_size,
        )
    else:
        val_dataset = None

    ds_config = {
        "train_micro_batch_size_per_gpu": args.batch_size,
        "gradient_accumulation_steps": args.grad_accumulation_steps,
        "optimizer": {
            "type": "AdamW",
            "params": {
                "lr": args.lr,
                "weight_decay": 0.0,
                "betas": (args.beta1, args.beta2),
            },
        },
        "scheduler": {
            "type": "WarmupDecayLR",
            "params": {
                "total_num_steps": args.epochs * args.steps_per_epoch,
                "warmup_min_lr": 0,
                "warmup_max_lr": args.lr,
                "warmup_num_steps": 100,
                "warmup_type": "linear",
            },
        },
        "fp16": {"enabled": args.precision == "fp16"},
        "bf16": {"enabled": args.precision == "bf16"},
        "gradient_clipping": 1.0,
        "zero_optimization": {
            "stage": 2,
            "contiguous_gradients": True,
            "overlap_comm": True,
            "reduce_scatter": True,
            "reduce_bucket_size": 5e8,
            "allgather_bucket_size": 5e8,
        },
    }

    train_sampler = BatchSampler(
        dataset=train_dataset,
        batch_size=args.batch_size,
        world_size=torch.cuda.device_count(),
        rank=args.local_rank,
    )
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        collate_fn=collate_fn,
        **_dataloader_worker_kwargs(args.workers, args.prefetch_factor, args.persistent_workers),
    )

    model_engine, optimizer, _, scheduler = deepspeed.initialize(
        model=model,
        model_parameters=[p for p in model.parameters() if p.requires_grad],
        config=ds_config,
        training_data=None,
    )

    if args.auto_resume and len(args.resume) == 0:
        resume = os.path.join(args.log_dir, "ckpt_model")
        if os.path.exists(resume):
            args.resume = resume

    if args.resume:
        model_engine.load_checkpoint(args.resume)
        with open(os.path.join(args.resume, "latest"), "r", encoding="utf-8") as f:
            ckpt_dir = f.readlines()[0].strip()
        args.start_epoch = int(ckpt_dir.replace("global_step", "")) // args.steps_per_epoch
        if args.local_rank == 0:
            print(f"Resume training from {args.resume}, start epoch {args.start_epoch}")

    if val_dataset is not None:
        val_workers = args.workers if args.val_workers < 0 else args.val_workers
        val_sampler = BatchSampler(
            dataset=val_dataset,
            batch_size=args.val_batch_size,
            world_size=torch.cuda.device_count(),
            rank=args.local_rank,
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset,
            batch_sampler=val_sampler,
            collate_fn=collate_fn,
            **_dataloader_worker_kwargs(val_workers, args.prefetch_factor, args.persistent_workers),
        )

    if args.eval_only:
        validate(val_loader, model_engine, 0, writer, args)
        return

    validation_epochs = [int(x.strip()) for x in args.validation_epochs.split(",") if x.strip()]
    train_iter = iter(train_loader)
    best_acc = 0.0
    best_giou = 0.0
    best_ciou = 0.0
    best_pixel_f1 = 0.0
    best_score = (-1.0, -1.0, -1.0, -1.0)

    for epoch in range(args.start_epoch, args.epochs):
        train_iter = train(
            train_loader=train_loader,
            model=model_engine,
            epoch=epoch,
            scheduler=scheduler,
            writer=writer,
            train_iter=train_iter,
            args=args,
        )
        if (epoch + 1) in validation_epochs and not args.no_eval:
            fast_val_ratio = args.fast_val_ratio if 0 < args.fast_val_ratio < 1.0 else None
            acc, giou, ciou, pixel_f1, _ = validate(
                val_loader,
                model_engine,
                epoch,
                writer,
                args,
                sample_ratio=fast_val_ratio,
            )
            score = (pixel_f1, ciou, giou, acc)
            is_best = score > best_score
            best_score = max(best_score, score)
            best_acc = max(best_acc, acc)
            best_giou = max(best_giou, giou)
            best_ciou = max(best_ciou, ciou)
            best_pixel_f1 = max(best_pixel_f1, pixel_f1)
            if args.local_rank == 0:
                print(
                    f"Epoch {epoch + 1}: acc={acc:.4f}, giou={giou:.4f}, ciou={ciou:.4f}, "
                    f"pixel_f1={pixel_f1:.4f}, best_acc={best_acc:.4f}, "
                    f"best_giou={best_giou:.4f}, best_ciou={best_ciou:.4f}, "
                    f"best_pixel_f1={best_pixel_f1:.4f}"
                )
            if is_best:
                save_dir = os.path.join(args.log_dir, "ckpt_model")
                if args.local_rank == 0 and os.path.exists(save_dir):
                    shutil.rmtree(save_dir)
                torch.distributed.barrier()
                model_engine.save_checkpoint(save_dir)
                _write_best_checkpoint_info(args, epoch, acc, giou, ciou, pixel_f1, save_dir)
        if epoch == args.epochs - 1:
            save_dir = os.path.join(args.log_dir, "final_checkpoint")
            if args.local_rank == 0 and os.path.exists(save_dir):
                shutil.rmtree(save_dir)
            torch.distributed.barrier()
            model_engine.save_checkpoint(save_dir)

    if args.run_final_test:
        test_split = args.final_test_dataset if args.final_test_dataset in ["validation", "val", "test", "train"] else "test"
        if test_split == "val":
            test_split = "validation"
        if args.local_rank == 0:
            print(f"Running full final test on split={test_split} with best checkpoint.")

        test_dataset = CustomDataset(
            base_image_dir=args.dataset_dir,
            vision_tower=args.clip_model,
            split=test_split,
            image_size=args.image_size,
        )
        test_workers = args.workers if args.val_workers < 0 else args.val_workers
        test_sampler = BatchSampler(
            dataset=test_dataset,
            batch_size=args.val_batch_size,
            world_size=torch.cuda.device_count(),
            rank=args.local_rank,
        )
        test_loader = torch.utils.data.DataLoader(
            test_dataset,
            batch_sampler=test_sampler,
            collate_fn=collate_fn,
            **_dataloader_worker_kwargs(test_workers, args.prefetch_factor, args.persistent_workers),
        )

        best_ckpt_dir = os.path.join(args.log_dir, "ckpt_model")
        if os.path.exists(best_ckpt_dir):
            torch.distributed.barrier()
            model_engine.load_checkpoint(best_ckpt_dir)
            torch.distributed.barrier()
            validate(test_loader, model_engine, args.epochs - 1, writer, args, sample_ratio=None)
        elif args.local_rank == 0:
            print(f"Best checkpoint not found at {best_ckpt_dir}; skipping final test.")


def train(
    train_loader,
    model,
    epoch,
    scheduler,
    writer,
    train_iter,
    args,
):
    batch_time = AverageMeter("Time", ":6.3f")
    data_time = AverageMeter("Data", ":6.3f")
    losses = AverageMeter("Loss", ":.4f")
    cls_losses = AverageMeter("ClsLoss", ":.4f")
    mask_bce_losses = AverageMeter("MaskBCELoss", ":.4f")
    mask_dice_losses = AverageMeter("MaskDICELoss", ":.4f")
    mask_tversky_losses = AverageMeter("MaskTverskyLoss", ":.4f")
    mask_boundary_losses = AverageMeter("MaskBoundaryLoss", ":.4f")
    mask_losses = AverageMeter("MaskLoss", ":.4f")
    local_losses = AverageMeter("LocalLoss", ":.4f")
    local_img_losses = AverageMeter("LocalImgLoss", ":.4f")
    local_patch_losses = AverageMeter("LocalPatchLoss", ":.4f")
    patch_heatmap_losses = AverageMeter("PatchHeatmapLoss", ":.4f")
    noise_prior_losses = AverageMeter("NoisePriorLoss", ":.4f")
    direct_mask_losses = AverageMeter("DirectMaskLoss", ":.4f")
    lga_losses = AverageMeter("LGALoss", ":.4f")
    progress = ProgressMeter(
        args.steps_per_epoch,
        [
            batch_time,
            losses,
            cls_losses,
            mask_bce_losses,
            mask_dice_losses,
            mask_tversky_losses,
            mask_boundary_losses,
            mask_losses,
            local_losses,
            local_img_losses,
            local_patch_losses,
            patch_heatmap_losses,
            noise_prior_losses,
            direct_mask_losses,
            lga_losses,
        ],
        prefix=f"Epoch: [{epoch}]",
    )

    model.train()
    end = time.time()
    for global_step in range(args.steps_per_epoch):
        model.zero_grad()
        for _ in range(args.grad_accumulation_steps):
            try:
                input_dict = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                input_dict = next(train_iter)

            data_time.update(time.time() - end)
            input_dict = dict_to_cuda(input_dict)
            input_dict = _to_precision(input_dict, args.precision)
            epoch_progress = epoch + (float(global_step) / max(float(args.steps_per_epoch), 1.0))
            if args.lga_warmup_epochs > 0:
                lga_warmup_ratio = min(1.0, epoch_progress / args.lga_warmup_epochs)
            else:
                lga_warmup_ratio = 1.0
            current_lga_weight = args.lga_loss_weight * lga_warmup_ratio
            input_dict["lga_loss_weight"] = current_lga_weight
            output_dict = model(**input_dict)

            loss = output_dict["loss"]
            cls_loss = output_dict["cls_loss"]
            mask_bce_loss = output_dict["mask_bce_loss"]
            mask_dice_loss = output_dict["mask_dice_loss"]
            mask_tversky_loss = output_dict.get("mask_tversky_loss", torch.tensor(0.0, device=loss.device))
            mask_boundary_loss = output_dict.get("mask_boundary_loss", torch.tensor(0.0, device=loss.device))
            mask_loss = output_dict["mask_loss"]
            local_loss = output_dict.get("local_loss", torch.tensor(0.0, device=loss.device))
            local_img_loss = output_dict.get("local_img_loss", torch.tensor(0.0, device=loss.device))
            local_patch_loss = output_dict.get("local_patch_loss", torch.tensor(0.0, device=loss.device))
            patch_heatmap_loss = output_dict.get("patch_heatmap_loss", torch.tensor(0.0, device=loss.device))
            noise_prior_loss = output_dict.get("noise_prior_loss", torch.tensor(0.0, device=loss.device))
            direct_mask_loss = output_dict.get("direct_mask_loss", torch.tensor(0.0, device=loss.device))
            lga_loss = output_dict.get("lga_loss", torch.tensor(0.0, device=loss.device))

            losses.update(loss.item(), input_dict["images"].size(0))
            cls_losses.update(cls_loss.item(), input_dict["images"].size(0))
            local_losses.update(local_loss.item(), input_dict["images"].size(0))
            local_img_losses.update(local_img_loss.item(), input_dict["images"].size(0))
            local_patch_losses.update(local_patch_loss.item(), input_dict["images"].size(0))
            patch_heatmap_losses.update(patch_heatmap_loss.item(), input_dict["images"].size(0))
            noise_prior_losses.update(noise_prior_loss.item(), input_dict["images"].size(0))
            direct_mask_losses.update(direct_mask_loss.item(), input_dict["images"].size(0))
            lga_losses.update(lga_loss.item(), input_dict["images"].size(0))
            if (input_dict["cls_labels"] == args.forgery_class_index).any():
                mask_bce_losses.update(mask_bce_loss.item(), input_dict["images"].size(0))
                mask_dice_losses.update(mask_dice_loss.item(), input_dict["images"].size(0))
                mask_tversky_losses.update(mask_tversky_loss.item(), input_dict["images"].size(0))
                mask_boundary_losses.update(mask_boundary_loss.item(), input_dict["images"].size(0))
                mask_losses.update(mask_loss.item(), input_dict["images"].size(0))

            model.backward(loss)
            model.step()

        batch_time.update(time.time() - end)
        end = time.time()

        if global_step % args.print_freq == 0:
            if args.local_rank == 0:
                progress.display(global_step + 1)
                if writer is not None:
                    step_id = epoch * args.steps_per_epoch + global_step
                    writer.add_scalar("train/loss", losses.avg, step_id)
                    writer.add_scalar("train/cls_loss", cls_losses.avg, step_id)
                    writer.add_scalar("train/mask_bce_loss", mask_bce_losses.avg, step_id)
                    writer.add_scalar("train/mask_dice_loss", mask_dice_losses.avg, step_id)
                    writer.add_scalar("train/mask_tversky_loss", mask_tversky_losses.avg, step_id)
                    writer.add_scalar("train/mask_boundary_loss", mask_boundary_losses.avg, step_id)
                    writer.add_scalar("train/mask_loss", mask_losses.avg, step_id)
                    writer.add_scalar("train/local_loss", local_losses.avg, step_id)
                    writer.add_scalar("train/local_img_loss", local_img_losses.avg, step_id)
                    writer.add_scalar("train/local_patch_loss", local_patch_losses.avg, step_id)
                    writer.add_scalar("train/patch_heatmap_loss", patch_heatmap_losses.avg, step_id)
                    writer.add_scalar("train/noise_prior_loss", noise_prior_losses.avg, step_id)
                    writer.add_scalar("train/direct_mask_loss", direct_mask_losses.avg, step_id)
                    writer.add_scalar("train/lga_loss", lga_losses.avg, step_id)
                    writer.add_scalar("train/lga_weight", current_lga_weight, step_id)
                    writer.add_scalar("metrics/total_secs_per_batch", batch_time.avg, step_id)
                    writer.add_scalar("metrics/data_secs_per_batch", data_time.avg, step_id)

            batch_time.reset()
            data_time.reset()
            losses.reset()
            cls_losses.reset()
            mask_bce_losses.reset()
            mask_dice_losses.reset()
            mask_tversky_losses.reset()
            mask_boundary_losses.reset()
            mask_losses.reset()
            local_losses.reset()
            local_img_losses.reset()
            local_patch_losses.reset()
            patch_heatmap_losses.reset()
            noise_prior_losses.reset()
            direct_mask_losses.reset()
            lga_losses.reset()

        if global_step != 0 and writer is not None and args.local_rank == 0:
            lr_value = None
            try:
                curr_lr = scheduler.get_last_lr()
                if isinstance(curr_lr, (list, tuple)):
                    lr_value = curr_lr[0]
                else:
                    lr_value = curr_lr
            except AssertionError:
                # When AMP overflows, scheduler step may be skipped temporarily.
                if hasattr(model, "optimizer") and model.optimizer is not None:
                    if len(model.optimizer.param_groups) > 0:
                        lr_value = model.optimizer.param_groups[0].get("lr", None)
            if lr_value is not None:
                writer.add_scalar("train/lr", float(lr_value), epoch * args.steps_per_epoch + global_step)

    return train_iter


def validate(val_loader, model_engine, epoch, writer, args, sample_ratio=None):
    model_engine.eval()
    correct = 0
    total = 0
    class_names = getattr(args, "class_names", ["Real", "Full Synthetic", "Tampered"])
    num_classes = len(class_names)
    forgery_class_index = int(getattr(args, "forgery_class_index", num_classes - 1))
    confusion_matrix = torch.zeros(num_classes, num_classes, device="cuda")
    intersection_meter = AverageMeter("Intersec", ":6.3f", Summary.SUM)
    union_meter = AverageMeter("Union", ":6.3f", Summary.SUM)
    acc_iou_meter = AverageMeter("gIoU", ":6.3f", Summary.SUM)
    pred_area_meter = AverageMeter("PredArea", ":6.3f", Summary.SUM)
    gt_area_meter = AverageMeter("GtArea", ":6.3f", Summary.SUM)
    mask_eval_meter = AverageMeter("MaskEval", ":6.3f", Summary.SUM)

    total_batches = len(val_loader)
    max_batches = None
    if sample_ratio is not None:
        sample_ratio = float(sample_ratio)
        if sample_ratio <= 0:
            raise ValueError("sample_ratio must be > 0 when provided")
        max_batches = max(1, int(total_batches * min(sample_ratio, 1.0)))
        if args.local_rank == 0:
            print(
                f"Fast validation enabled: using {max_batches}/{total_batches} batches "
                f"({max_batches / max(total_batches, 1):.1%})"
            )

    progress_total = max_batches if max_batches is not None else total_batches
    loader_iter = islice(val_loader, max_batches) if max_batches is not None else val_loader
    for batch_idx, input_dict in enumerate(tqdm.tqdm(loader_iter, total=progress_total)):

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

        forged_batch_indices = [
            idx
            for idx, label in enumerate(cls_labels.detach().cpu().tolist())
            if int(label) == forgery_class_index
        ]
        pred_masks = output_dict["pred_masks"]
        gt_masks = output_dict["gt_masks"]
        for forged_order, sample_idx in enumerate(forged_batch_indices):
            masks_list = (
                gt_masks[forged_order]
                if len(gt_masks) > forged_order
                else input_dict["masks_list"][sample_idx]
            ).int()
            if len(pred_masks) <= forged_order:
                output_list = torch.zeros_like(masks_list).int()
            else:
                output_list = _binarize_masks(pred_masks[forged_order], args)

            intersection, union, acc_iou = 0.0, 0.0, 0.0
            pred_area, gt_area = 0.0, 0.0
            for mask_i, output_i in zip(masks_list, output_list):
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
            acc_iou_meter.update(
                acc_iou.cpu().numpy() / max(masks_list.shape[0], 1),
                n=masks_list.shape[0],
            )
            pred_area_meter.update(float(pred_area.item()), n=1)
            gt_area_meter.update(float(gt_area.item()), n=1)
            mask_eval_meter.update(1, n=1)

    intersection_meter.all_reduce()
    union_meter.all_reduce()
    acc_iou_meter.all_reduce()
    pred_area_meter.all_reduce()
    gt_area_meter.all_reduce()
    mask_eval_meter.all_reduce()

    iou_class = intersection_meter.sum / (union_meter.sum + 1e-10)
    ciou = float(iou_class[1]) if len(iou_class) > 1 else 0.0
    giou = float(acc_iou_meter.avg[1]) if len(acc_iou_meter.avg) > 1 else 0.0
    fg_intersection = float(intersection_meter.sum[1]) if len(intersection_meter.sum) > 1 else 0.0
    pixel_precision = float(fg_intersection / (float(pred_area_meter.sum) + 1e-10))
    pixel_recall = float(fg_intersection / (float(gt_area_meter.sum) + 1e-10))
    pixel_f1 = float(2.0 * pixel_precision * pixel_recall / (pixel_precision + pixel_recall + 1e-10))

    accuracy = float(correct / max(total, 1) * 100.0)
    confusion_matrix = confusion_matrix.cpu()
    per_class_metrics = {}
    for i in range(num_classes):
        tp = confusion_matrix[i, i]
        fp = confusion_matrix[:, i].sum() - tp
        fn = confusion_matrix[i, :].sum() - tp
        total_class_samples = confusion_matrix[i, :].sum()
        class_accuracy = float(tp / total_class_samples) if total_class_samples > 0 else 0.0
        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = (
            float(2 * (precision * recall) / (precision + recall))
            if (precision + recall) > 0
            else 0.0
        )
        per_class_metrics[class_names[i]] = {
            "accuracy": class_accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    if writer is not None and args.local_rank == 0:
        writer.add_scalar("val/accuracy", accuracy, epoch)
        writer.add_scalar("val/giou", giou, epoch)
        writer.add_scalar("val/ciou", ciou, epoch)
        writer.add_scalar("val/fg_mean_iou", giou, epoch)
        writer.add_scalar("val/fg_global_iou", ciou, epoch)
        writer.add_scalar("val/pixel_precision", pixel_precision, epoch)
        writer.add_scalar("val/pixel_recall", pixel_recall, epoch)
        writer.add_scalar("val/pixel_f1", pixel_f1, epoch)
        for class_name, metrics in per_class_metrics.items():
            for metric_name, value in metrics.items():
                writer.add_scalar(
                    f"val/{class_name.lower().replace('/', '_')}_{metric_name}",
                    value,
                    epoch,
                )

        print(f"\nValidation Results @ epoch {epoch + 1}")
        print(f"accuracy={accuracy:.4f}, giou={giou:.4f}, ciou={ciou:.4f}")
        print(
            f"fg_mean_iou={giou:.4f}, fg_global_iou={ciou:.4f}, "
            f"pixel_precision={pixel_precision:.4f}, pixel_recall={pixel_recall:.4f}, "
            f"pixel_f1={pixel_f1:.4f}, mask_eval_count={int(mask_eval_meter.sum)}"
        )
        print("Confusion matrix:")
        print(confusion_matrix)

    return accuracy, giou, ciou, pixel_f1, per_class_metrics


if __name__ == "__main__":
    main(sys.argv[1:])
