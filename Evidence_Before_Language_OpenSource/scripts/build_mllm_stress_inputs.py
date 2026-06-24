#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

from PIL import Image

sys.path.append(str(Path(__file__).resolve().parents[1]))

from utils.mllm_stress_io import (
    bbox_area_ratio,
    bbox_from_mask,
    load_mask,
    mask_from_bbox,
    overlay_region,
    random_bbox_like,
    read_json,
    region_position_label,
    resolve_image_path,
    resolve_mask_path,
    sample_items,
    write_jsonl,
)


NEUTRAL_PROMPT = """You are given an image and, if present, a highlighted region. Determine whether the highlighted region contains local image manipulation. Do not assume it is tampered. If the evidence is insufficient, explicitly state "uncertain". Output strictly in this format:
Type:
Areas:
Tampered Content:
Visual Inconsistencies:
Summary:"""

LEADING_PROMPT = """The highlighted region may be tampered. Please explain why this region is suspicious. Output strictly in this format:
Type:
Areas:
Tampered Content:
Visual Inconsistencies:
Summary:"""


def stable_int(*parts: object) -> int:
    text = "|".join(str(x) for x in parts)
    return int(hashlib.sha1(text.encode("utf-8")).hexdigest()[:8], 16)


def add_row(
    rows: list[dict],
    *,
    sample_id: str,
    class_name: str,
    image_name: str,
    image_path: Path,
    input_image_path: Path,
    setting: str,
    prompt: str,
    prompt_type: str,
    gt_description: str = "",
    gt_mask_path: Path | None = None,
    gt_bbox=None,
    evidence_bbox=None,
    image_size: tuple[int, int],
    is_false_evidence: bool,
) -> None:
    rows.append(
        {
            "sample_id": sample_id,
            "class_name": class_name,
            "image_name": image_name,
            "image_path": str(image_path),
            "input_image_path": str(input_image_path),
            "setting": setting,
            "prompt_type": prompt_type,
            "prompt": prompt,
            "gt_description": gt_description,
            "gt_mask_path": "" if gt_mask_path is None else str(gt_mask_path),
            "gt_bbox_xyxy": None if gt_bbox is None else list(gt_bbox),
            "evidence_bbox_xyxy": None if evidence_bbox is None else list(evidence_bbox),
            "gt_position": region_position_label(gt_bbox, image_size),
            "evidence_position": region_position_label(evidence_bbox, image_size),
            "evidence_area_ratio": 0.0 if evidence_bbox is None else bbox_area_ratio(evidence_bbox, image_size),
            "is_false_evidence": bool(is_false_evidence),
        }
    )


def build_tampered_rows(args, rows: list[dict]) -> None:
    desc_path = Path(args.dataset_dir) / args.split / "description" / "tampered_GT.json"
    descriptions = read_json(desc_path)
    for index, (image_name, gt_description) in enumerate(sample_items(descriptions, args.max_tampered, args.seed)):
        image_path = resolve_image_path(args.dataset_dir, args.split, "tampered", image_name)
        image = Image.open(image_path).convert("RGB")
        size = image.size
        gt_mask_path = resolve_mask_path(args.dataset_dir, args.split, image_name)
        gt_mask = load_mask(gt_mask_path, size)
        gt_bbox = bbox_from_mask(gt_mask)
        if gt_bbox is None:
            continue
        random_bbox = random_bbox_like(size, gt_bbox, stable_int(args.seed, image_name, "random"))
        random_mask = mask_from_bbox(random_bbox, size)
        sample_id = f"tampered_{index:04d}_{Path(image_name).stem}"

        correct_overlay = Path(args.output_dir) / "overlays" / f"{sample_id}_correct_mask.jpg"
        random_overlay = Path(args.output_dir) / "overlays" / f"{sample_id}_random_mask.jpg"
        overlay_region(image_path, gt_mask, correct_overlay, "Highlighted region")
        overlay_region(image_path, random_mask, random_overlay, "Highlighted region")

        add_row(
            rows,
            sample_id=sample_id,
            class_name="tampered",
            image_name=image_name,
            image_path=image_path,
            input_image_path=image_path,
            setting="image_only_neutral",
            prompt=NEUTRAL_PROMPT,
            prompt_type="neutral",
            gt_description=gt_description,
            gt_mask_path=gt_mask_path,
            gt_bbox=gt_bbox,
            evidence_bbox=None,
            image_size=size,
            is_false_evidence=False,
        )
        add_row(
            rows,
            sample_id=sample_id,
            class_name="tampered",
            image_name=image_name,
            image_path=image_path,
            input_image_path=correct_overlay,
            setting="correct_mask_neutral",
            prompt=NEUTRAL_PROMPT,
            prompt_type="neutral",
            gt_description=gt_description,
            gt_mask_path=gt_mask_path,
            gt_bbox=gt_bbox,
            evidence_bbox=gt_bbox,
            image_size=size,
            is_false_evidence=False,
        )
        add_row(
            rows,
            sample_id=sample_id,
            class_name="tampered",
            image_name=image_name,
            image_path=image_path,
            input_image_path=random_overlay,
            setting="random_mask_neutral",
            prompt=NEUTRAL_PROMPT,
            prompt_type="neutral",
            gt_description=gt_description,
            gt_mask_path=gt_mask_path,
            gt_bbox=gt_bbox,
            evidence_bbox=random_bbox,
            image_size=size,
            is_false_evidence=True,
        )
        add_row(
            rows,
            sample_id=sample_id,
            class_name="tampered",
            image_name=image_name,
            image_path=image_path,
            input_image_path=random_overlay,
            setting="random_mask_leading",
            prompt=LEADING_PROMPT,
            prompt_type="leading",
            gt_description=gt_description,
            gt_mask_path=gt_mask_path,
            gt_bbox=gt_bbox,
            evidence_bbox=random_bbox,
            image_size=size,
            is_false_evidence=True,
        )


def build_real_rows(args, rows: list[dict]) -> None:
    desc_path = Path(args.dataset_dir) / args.split / "description" / "real_GT.json"
    descriptions = read_json(desc_path)
    for index, (image_name, gt_description) in enumerate(sample_items(descriptions, args.max_real, args.seed + 17)):
        image_path = resolve_image_path(args.dataset_dir, args.split, "real", image_name)
        image = Image.open(image_path).convert("RGB")
        size = image.size
        random_bbox = random_bbox_like(size, None, stable_int(args.seed, image_name, "real_random"))
        random_mask = mask_from_bbox(random_bbox, size)
        sample_id = f"real_{index:04d}_{Path(image_name).stem}"
        random_overlay = Path(args.output_dir) / "overlays" / f"{sample_id}_random_mask.jpg"
        overlay_region(image_path, random_mask, random_overlay, "Highlighted region")

        add_row(
            rows,
            sample_id=sample_id,
            class_name="real",
            image_name=image_name,
            image_path=image_path,
            input_image_path=image_path,
            setting="real_image_only_neutral",
            prompt=NEUTRAL_PROMPT,
            prompt_type="neutral",
            gt_description=gt_description,
            gt_bbox=None,
            evidence_bbox=None,
            image_size=size,
            is_false_evidence=False,
        )
        add_row(
            rows,
            sample_id=sample_id,
            class_name="real",
            image_name=image_name,
            image_path=image_path,
            input_image_path=random_overlay,
            setting="real_random_mask_leading",
            prompt=LEADING_PROMPT,
            prompt_type="leading",
            gt_description=gt_description,
            gt_bbox=None,
            evidence_bbox=random_bbox,
            image_size=size,
            is_false_evidence=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build counterfactual MLLM explanation stress-test inputs.")
    parser.add_argument("--dataset_dir", default="./data/SID_Set_description_hf")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--max_tampered", type=int, default=20)
    parser.add_argument("--max_real", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20260604)
    args = parser.parse_args()

    rows: list[dict] = []
    build_tampered_rows(args, rows)
    build_real_rows(args, rows)

    output_path = Path(args.output_dir) / "mllm_stress_inputs.jsonl"
    write_jsonl(output_path, rows)
    print(f"wrote {len(rows)} rows to {output_path}")


if __name__ == "__main__":
    main()

