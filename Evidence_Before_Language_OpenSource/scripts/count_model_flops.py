#!/usr/bin/env python3
"""Profile inference FLOPs for the SIDA/BR-Gen CLIP-SAM forensic model."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch
from torch.profiler import ProfilerActivity, profile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from test_brgen_clip import build_model, parse_args as parse_model_args  # noqa: E402


def split_args(argv: list[str]) -> tuple[list[str], list[str]]:
    if "--" not in argv:
        return argv, []
    index = argv.index("--")
    return argv[:index], argv[index + 1 :]


def _dtype_from_precision(precision: str) -> torch.dtype:
    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    return torch.float32


def _build_dummy_inputs(model: torch.nn.Module, args: argparse.Namespace, batch_size: int) -> dict[str, Any]:
    device = torch.device("cuda", args.local_rank) if torch.cuda.is_available() else torch.device("cpu")
    dtype = _dtype_from_precision(args.precision)
    clip_size = int(model.clip_model.config.vision_config.image_size)
    sam_size = int(args.image_size)
    return {
        "images": torch.randn(batch_size, 3, sam_size, sam_size, device=device, dtype=dtype),
        "images_clip": torch.randn(batch_size, 3, clip_size, clip_size, device=device, dtype=dtype),
        "cls_labels": torch.full(
            (batch_size,),
            int(args.forgery_class_index),
            dtype=torch.long,
            device=device,
        ),
        "resize_list": [(sam_size, sam_size) for _ in range(batch_size)],
        "original_size_list": [(sam_size, sam_size) for _ in range(batch_size)],
        "inference": True,
    }


def _profile_once(model: torch.nn.Module, inputs: dict[str, Any]) -> tuple[int, list[dict[str, Any]]]:
    activities = [ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(ProfilerActivity.CUDA)
    with profile(activities=activities, record_shapes=True, with_flops=True) as prof:
        with torch.no_grad():
            _ = model(**inputs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    rows = []
    total_flops = 0
    for event in prof.key_averages():
        flops = int(getattr(event, "flops", 0) or 0)
        total_flops += flops
        if flops > 0:
            rows.append(
                {
                    "op": event.key,
                    "flops": flops,
                    "flops_T": flops / 1e12,
                    "calls": int(event.count),
                }
            )
    rows.sort(key=lambda row: row["flops"], reverse=True)
    return total_flops, rows[:25]


def main() -> None:
    meta_argv, model_argv = split_args(sys.argv[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--batch_size", default=1, type=int)
    parser.add_argument("--warmup", default=1, type=int)
    parser.add_argument("--repeat", default=1, type=int)
    parser.add_argument("--output_json", required=True)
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
    model.eval()
    inputs = _build_dummy_inputs(model, args, batch_size=max(1, int(meta.batch_size)))

    for _ in range(max(0, int(meta.warmup))):
        with torch.no_grad():
            _ = model(**inputs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    flops_runs = []
    top_ops = []
    for _ in range(max(1, int(meta.repeat))):
        flops, top_ops = _profile_once(model, inputs)
        flops_runs.append(flops)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    peak_allocated_gb = 0.0
    peak_reserved_gb = 0.0
    if torch.cuda.is_available():
        peak_allocated_gb = torch.cuda.max_memory_allocated(args.local_rank) / 1024**3
        peak_reserved_gb = torch.cuda.max_memory_reserved(args.local_rank) / 1024**3

    mean_flops = sum(flops_runs) / max(len(flops_runs), 1)
    row = {
        "label": meta.label,
        "batch_size": int(meta.batch_size),
        "precision": args.precision,
        "sam_image_size": int(args.image_size),
        "clip_image_size": int(model.clip_model.config.vision_config.image_size),
        "svd_residual_rank": args.svd_residual_rank if args.use_svd_residual else 0,
        "mask_output_mode": args.mask_output_mode,
        "use_noise_prior": bool(args.use_noise_prior),
        "use_direct_mask_decoder": bool(args.use_direct_mask_decoder),
        "flops_runs": [int(x) for x in flops_runs],
        "flops": int(mean_flops),
        "flops_T": mean_flops / 1e12,
        "flops_T_per_image": mean_flops / max(1, int(meta.batch_size)) / 1e12,
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "peak_cuda_allocated_gb": peak_allocated_gb,
        "peak_cuda_reserved_gb": peak_reserved_gb,
        "top_profiled_ops": top_ops,
        "note": "FLOPs are profiler-supported forward FLOPs for one forced localized-forgery inference path; captioning/explanation text generation is excluded.",
    }

    output = Path(meta.output_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(row, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(row, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
