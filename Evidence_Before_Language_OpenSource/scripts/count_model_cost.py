#!/usr/bin/env python3
"""Count model parameters and checkpoint storage for paper cost tables."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from test_brgen_clip import build_model, parse_args as parse_model_args  # noqa: E402


def split_args(argv: list[str]) -> tuple[list[str], list[str]]:
    if "--" not in argv:
        return argv, []
    index = argv.index("--")
    return argv[:index], argv[index + 1 :]


def path_size_bytes(path: str) -> int:
    if not path:
        return 0
    p = Path(path)
    if p.is_file():
        return p.stat().st_size
    if p.is_dir():
        return sum(child.stat().st_size for child in p.rglob("*") if child.is_file())
    return 0


def trainable_group(name: str) -> str:
    lower = name.lower()
    if "lora_a" in lower or "lora_b" in lower:
        if "text_model" in lower or "text_projection" in lower:
            return "text_lora"
        return "lora"
    if "svd" in lower or "residual" in lower:
        return "svd_residual"
    if "lga_" in lower:
        return "lga"
    if "text_model" in lower or "text_projection" in lower:
        return "clip_text_full"
    if "visual_projection" in lower or "logit_scale" in lower:
        return "clip_projection"
    if "noise_prior" in lower:
        return "noise_prior"
    if "direct_mask_decoder" in lower:
        return "direct_mask_decoder"
    if "mask_decoder" in lower:
        return "sam_mask_decoder"
    if "patch_score" in lower or "patch_proj" in lower:
        return "patch_evidence"
    if "attention_layer" in lower or "sida_fc" in lower:
        return "fusion_heads"
    if "cls" in lower or "classifier" in lower:
        return "classification_head"
    return "other_trainable"


def main() -> None:
    meta_argv, model_argv = split_args(sys.argv[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--checkpoint_path", default="")
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--output_csv", default="")
    meta = parser.parse_args(meta_argv)

    args = parse_model_args(model_argv)
    with open(args.prompt_cfg, "r", encoding="utf-8") as f:
        prompt_config = json.load(f)
    args.class_names = prompt_config["class_names"]
    args.num_classes = len(args.class_names)
    args.forgery_class_name = prompt_config.get("forgery_class", args.class_names[-1])
    args.forgery_class_index = args.class_names.index(args.forgery_class_name)

    if torch.cuda.is_available():
        torch.cuda.set_device(args.local_rank)
        torch.cuda.reset_peak_memory_stats(args.local_rank)

    model = build_model(args, prompt_config)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    groups: dict[str, int] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        group = trainable_group(name)
        groups[group] = groups.get(group, 0) + param.numel()

    peak_cuda_allocated_mb = 0.0
    peak_cuda_reserved_mb = 0.0
    if torch.cuda.is_available():
        peak_cuda_allocated_mb = torch.cuda.max_memory_allocated(args.local_rank) / 1024**2
        peak_cuda_reserved_mb = torch.cuda.max_memory_reserved(args.local_rank) / 1024**2

    row = {
        "label": meta.label,
        "prompt_cfg": args.prompt_cfg,
        "svd_residual_rank": args.svd_residual_rank if args.use_svd_residual else 0,
        "use_noise_prior": bool(args.use_noise_prior),
        "use_direct_mask_decoder": bool(args.use_direct_mask_decoder),
        "mask_output_mode": args.mask_output_mode,
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "frozen_params": int(frozen_params),
        "trainable_ratio": trainable_params / max(total_params, 1),
        "checkpoint_path": meta.checkpoint_path,
        "checkpoint_size_gb": path_size_bytes(meta.checkpoint_path) / 1024**3,
        "peak_cuda_allocated_mb_during_init": peak_cuda_allocated_mb,
        "peak_cuda_reserved_mb_during_init": peak_cuda_reserved_mb,
        "trainable_groups": groups,
    }

    output_json = Path(meta.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(row, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if meta.output_csv:
        import csv

        output_csv = Path(meta.output_csv)
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "label",
            "svd_residual_rank",
            "use_noise_prior",
            "use_direct_mask_decoder",
            "mask_output_mode",
            "total_params",
            "trainable_params",
            "frozen_params",
            "trainable_ratio",
            "checkpoint_size_gb",
            "peak_cuda_allocated_mb_during_init",
            "peak_cuda_reserved_mb_during_init",
            "checkpoint_path",
        ]
        with output_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerow(row)

    print(json.dumps(row, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
