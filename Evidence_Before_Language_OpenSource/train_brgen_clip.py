import argparse
import json
import os
import shutil
import sys
import time

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import cv2
import deepspeed
import numpy as np
import torch
import torch.nn.functional as F
import tqdm
from torch.utils.tensorboard import SummaryWriter

from model.SIDA_clip import SIDAClipForensics
from utils.BRGenDataset_clip import BRGenDataset, collate_fn
from utils.class_balanced_sampler import ClassBalancedBatchSampler
from utils.utils import (
    AverageMeter,
    ProgressMeter,
    Summary,
    dict_to_cuda,
    intersectionAndUnionGPU,
)


def parse_args(args):
    parser = argparse.ArgumentParser(description="Train SIDA-CLIP on BR-Gen official JSON protocol")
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
    parser.add_argument("--train_json", default="", type=str)
    parser.add_argument("--val_json", default="", type=str)
    parser.add_argument("--log_base_dir", default="./runs", type=str)
    parser.add_argument("--exp_name", default="sida_clip_brgen", type=str)
    parser.add_argument("--epochs", default=30, type=int)
    parser.add_argument("--steps_per_epoch", default=1000, type=int)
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
    parser.add_argument("--cls_loss_weight", default=1.0, type=float)
    parser.add_argument("--mask_loss_weight", default=1.0, type=float)
    parser.add_argument("--bce_loss_weight", default=1.0, type=float)
    parser.add_argument("--dice_loss_weight", default=1.0, type=float)
    parser.add_argument("--freeze_clip_vision", action="store_true", default=False)
    parser.add_argument("--freeze_clip_text", action="store_true", default=True)
    parser.add_argument("--unfreeze_clip_text", action="store_false", dest="freeze_clip_text")
    parser.add_argument("--train_mask_decoder", action="store_true", default=True)
    parser.add_argument("--no_train_mask_decoder", action="store_false", dest="train_mask_decoder")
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
    parser.add_argument("--validation_epochs", default="1,3,5,10,20,30", type=str)
    parser.add_argument("--max_train_samples", default=0, type=int)
    parser.add_argument("--max_val_samples", default=0, type=int)
    parser.add_argument("--sampler", default="shuffle", choices=["shuffle", "class_balanced"])
    return parser.parse_args(args)


def _default_json(args, name):
    return os.path.join(args.json_dir, name)


def _csv_paths(value):
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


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
    return model.to(dtype=torch_dtype, device=torch.device("cuda", args.local_rank))


def main(argv):
    args = parse_args(argv)
    torch.backends.cudnn.benchmark = bool(args.cudnn_benchmark)
    deepspeed.init_distributed()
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

    model = build_model(args, prompt_config)

    train_jsons = _csv_paths(args.train_json)
    if not train_jsons:
        train_jsons = [_default_json(args, "br-gen_train.json")]

    val_jsons = _csv_paths(args.val_json)
    if not val_jsons:
        val_jsons = [
            _default_json(args, "mani_val.json"),
            _default_json(args, "gan_val.json"),
            _default_json(args, "diffusion_val.json"),
            _default_json(args, "background_val.json"),
            _default_json(args, "stuff_val.json"),
        ]

    train_dataset = BRGenDataset(
        root_dir=args.brgen_root,
        json_files=train_jsons,
        vision_tower=args.clip_model,
        image_size=args.image_size,
        max_samples=args.max_train_samples,
    )
    val_dataset = None
    if not args.no_eval:
        val_dataset = BRGenDataset(
            root_dir=args.brgen_root,
            json_files=[_default_json(args, "real_val.json"), *val_jsons],
            vision_tower=args.clip_model,
            image_size=args.image_size,
            inference=True,
            max_samples=args.max_val_samples,
        )

    def _loader_kwargs(num_workers):
        kwargs = {
            "num_workers": num_workers,
            "pin_memory": True,
            "collate_fn": collate_fn,
        }
        if num_workers > 0:
            kwargs["persistent_workers"] = bool(args.persistent_workers)
            kwargs["prefetch_factor"] = max(1, int(args.prefetch_factor))
        return kwargs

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

    world_size = max(1, torch.cuda.device_count())
    train_distributed_sampler = None
    if args.sampler == "class_balanced":
        train_sampler = ClassBalancedBatchSampler(
            dataset=train_dataset,
            batch_size=args.batch_size,
            world_size=world_size,
            rank=args.local_rank,
        )
        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_sampler=train_sampler,
            **_loader_kwargs(args.workers),
        )
    else:
        if world_size > 1:
            train_distributed_sampler = torch.utils.data.distributed.DistributedSampler(
                train_dataset,
                num_replicas=world_size,
                rank=args.local_rank,
                shuffle=True,
                drop_last=True,
            )
        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=train_distributed_sampler is None,
            sampler=train_distributed_sampler,
            **_loader_kwargs(args.workers),
            drop_last=True,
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
        latest_file = os.path.join(args.resume, "latest")
        if os.path.exists(latest_file):
            with open(latest_file, "r", encoding="utf-8") as f:
                ckpt_dir = f.readlines()[0].strip()
            args.start_epoch = int(ckpt_dir.replace("global_step", "")) // args.steps_per_epoch
        if args.local_rank == 0:
            print(f"Resume training from {args.resume}, start epoch {args.start_epoch}")

    val_loader = None
    if val_dataset is not None:
        val_workers = args.workers if args.val_workers < 0 else args.val_workers
        val_loader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=args.val_batch_size,
            shuffle=False,
            **_loader_kwargs(val_workers),
            drop_last=False,
        )

    if args.eval_only:
        validate(val_loader, model_engine, 0, writer, args)
        return

    validation_epochs = [int(x.strip()) for x in args.validation_epochs.split(",") if x.strip()]
    train_iter = iter(train_loader)
    best_score = (-1.0, -1.0, -1.0)
    for epoch in range(args.start_epoch, args.epochs):
        if train_distributed_sampler is not None:
            train_distributed_sampler.set_epoch(epoch)
        train_iter = train(train_loader, model_engine, epoch, scheduler, writer, train_iter, args)
        if (epoch + 1) in validation_epochs and val_loader is not None:
            metrics = validate(val_loader, model_engine, epoch, writer, args)
            score = (metrics["iou"], metrics["f1"], metrics["accuracy"])
            is_best = score > best_score
            best_score = max(best_score, score)
            if args.local_rank == 0:
                print(
                    f"Epoch {epoch + 1}: acc={metrics['accuracy']:.4f}, "
                    f"f1={metrics['f1']:.4f}, auc={metrics['auc']:.4f}, "
                    f"iou={metrics['iou']:.4f}, best_score={best_score}"
                )
            if is_best:
                save_dir = os.path.join(args.log_dir, "ckpt_model")
                if args.local_rank == 0 and os.path.exists(save_dir):
                    shutil.rmtree(save_dir)
                torch.distributed.barrier()
                model_engine.save_checkpoint(save_dir)

        if epoch == args.epochs - 1:
            save_dir = os.path.join(args.log_dir, "final_checkpoint")
            if args.local_rank == 0 and os.path.exists(save_dir):
                shutil.rmtree(save_dir)
            torch.distributed.barrier()
            model_engine.save_checkpoint(save_dir)


def train(train_loader, model, epoch, scheduler, writer, train_iter, args):
    batch_time = AverageMeter("Time", ":6.3f")
    data_time = AverageMeter("Data", ":6.3f")
    losses = AverageMeter("Loss", ":.4f")
    cls_losses = AverageMeter("ClsLoss", ":.4f")
    mask_losses = AverageMeter("MaskLoss", ":.4f")
    local_losses = AverageMeter("LocalLoss", ":.4f")
    lga_losses = AverageMeter("LGALoss", ":.4f")
    progress = ProgressMeter(
        args.steps_per_epoch,
        [batch_time, losses, cls_losses, mask_losses, local_losses, lga_losses],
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
            _to_precision(input_dict, args.precision)
            epoch_progress = epoch + (float(global_step) / max(float(args.steps_per_epoch), 1.0))
            current_lga_weight = args.lga_loss_weight
            if args.lga_warmup_epochs > 0:
                current_lga_weight *= min(1.0, epoch_progress / args.lga_warmup_epochs)
            input_dict["lga_loss_weight"] = current_lga_weight
            output_dict = model(**input_dict)

            loss = output_dict["loss"]
            cls_loss = output_dict["cls_loss"]
            mask_loss = output_dict["mask_loss"]
            local_loss = output_dict.get("local_loss", torch.tensor(0.0, device=loss.device))
            lga_loss = output_dict.get("lga_loss", torch.tensor(0.0, device=loss.device))

            batch_size = input_dict["images"].size(0)
            losses.update(loss.item(), batch_size)
            cls_losses.update(cls_loss.item(), batch_size)
            if (input_dict["cls_labels"] == args.forgery_class_index).any():
                mask_losses.update(mask_loss.item(), batch_size)
            local_losses.update(local_loss.item(), batch_size)
            lga_losses.update(lga_loss.item(), batch_size)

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
                    writer.add_scalar("train/mask_loss", mask_losses.avg, step_id)
                    writer.add_scalar("train/local_loss", local_losses.avg, step_id)
                    writer.add_scalar("train/lga_loss", lga_losses.avg, step_id)
                    writer.add_scalar("train/lga_weight", current_lga_weight, step_id)
            batch_time.reset()
            data_time.reset()
            losses.reset()
            cls_losses.reset()
            mask_losses.reset()
            local_losses.reset()
            lga_losses.reset()

        if global_step != 0 and writer is not None and args.local_rank == 0:
            lr_value = None
            try:
                lr_value = scheduler.get_last_lr()[0]
            except Exception:
                if hasattr(model, "optimizer") and model.optimizer is not None and model.optimizer.param_groups:
                    lr_value = model.optimizer.param_groups[0].get("lr", None)
            if lr_value is not None:
                writer.add_scalar("train/lr", float(lr_value), epoch * args.steps_per_epoch + global_step)
    return train_iter


def _auc_roc(labels, scores):
    labels = np.asarray(labels).astype(np.int64)
    scores = np.asarray(scores).astype(np.float64)
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    return float((ranks[labels == 1].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def validate(val_loader, model_engine, epoch, writer, args):
    model_engine.eval()
    y_true = []
    y_score = []
    y_pred = []
    intersection_meter = AverageMeter("Intersec", ":6.3f", Summary.SUM)
    union_meter = AverageMeter("Union", ":6.3f", Summary.SUM)
    acc_iou_meter = AverageMeter("gIoU", ":6.3f", Summary.SUM)

    for input_dict in tqdm.tqdm(val_loader):
        input_dict = dict_to_cuda(input_dict)
        _to_precision(input_dict, args.precision)
        input_dict["inference"] = True
        with torch.no_grad():
            output_dict = model_engine(**input_dict)

        logits = output_dict["logits"]
        probs = F.softmax(logits, dim=1)
        forged_scores = probs[:, args.forgery_class_index]
        preds = (forged_scores >= 0.5).long()
        cls_labels = input_dict["cls_labels"]
        y_true.extend(cls_labels.detach().cpu().tolist())
        y_score.extend(forged_scores.detach().cpu().tolist())
        y_pred.extend(preds.detach().cpu().tolist())

        forged_batch_indices = [
            idx for idx, label in enumerate(cls_labels.detach().cpu().tolist()) if int(label) == args.forgery_class_index
        ]
        for forged_order, sample_idx in enumerate(forged_batch_indices):
            cls_label = cls_labels[sample_idx]
            if int(cls_label.item()) != args.forgery_class_index:
                continue
            pred_masks = output_dict["pred_masks"]
            gt_masks = output_dict["gt_masks"]
            gt_mask = gt_masks[forged_order] if len(gt_masks) > forged_order else input_dict["masks_list"][sample_idx]
            gt_mask = gt_mask.int()
            if len(pred_masks) <= forged_order:
                pred_mask = torch.zeros_like(gt_mask).int()
            else:
                pred_mask = _binarize_masks(pred_masks[forged_order], args)

            intersection, union, acc_iou = 0.0, 0.0, 0.0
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
            intersection_meter.update(intersection.cpu().numpy())
            union_meter.update(union.cpu().numpy())
            acc_iou_meter.update(acc_iou.cpu().numpy() / max(gt_mask.shape[0], 1), n=gt_mask.shape[0])

    intersection_meter.all_reduce()
    union_meter.all_reduce()
    acc_iou_meter.all_reduce()

    y_true_np = np.asarray(y_true, dtype=np.int64)
    y_pred_np = np.asarray(y_pred, dtype=np.int64)
    tp = int(((y_true_np == 1) & (y_pred_np == 1)).sum())
    fp = int(((y_true_np == 0) & (y_pred_np == 1)).sum())
    tn = int(((y_true_np == 0) & (y_pred_np == 0)).sum())
    fn = int(((y_true_np == 1) & (y_pred_np == 0)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-10)
    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)
    auc = _auc_roc(y_true, y_score)
    iou_class = intersection_meter.sum / (union_meter.sum + 1e-10)
    iou = float(iou_class[1]) if len(iou_class) > 1 else 0.0
    mean_iou = float(acc_iou_meter.avg[1]) if len(acc_iou_meter.avg) > 1 else 0.0

    metrics = {
        "accuracy": accuracy,
        "f1": f1,
        "auc": auc,
        "recall": recall,
        "iou": iou,
        "mean_iou": mean_iou,
    }
    if args.local_rank == 0:
        print(
            f"\nBR-Gen validation @ epoch {epoch + 1}: "
            f"accuracy={accuracy:.4f}, f1={f1:.4f}, auc={auc:.4f}, "
            f"recall@50={recall:.4f}, iou={iou:.4f}, mean_iou={mean_iou:.4f}"
        )
        if writer is not None:
            for key, value in metrics.items():
                writer.add_scalar(f"val/{key}", value, epoch)
    return metrics


if __name__ == "__main__":
    main(sys.argv[1:])

