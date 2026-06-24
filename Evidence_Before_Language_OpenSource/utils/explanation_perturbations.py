from __future__ import annotations

import hashlib
from typing import Any, Iterable, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch


SUPPORTED_EXPLANATION_PERTURBATIONS = {
    "predicted",
    "random_mask",
    "dilated_mask",
    "eroded_mask",
    "random_topk",
}


def parse_explanation_perturbations(raw: str) -> list[str]:
    variants = [item.strip().lower() for item in str(raw or "predicted").split(",") if item.strip()]
    if not variants:
        variants = ["predicted"]
    if "predicted" not in variants:
        variants.insert(0, "predicted")
    unknown = [item for item in variants if item not in SUPPORTED_EXPLANATION_PERTURBATIONS]
    if unknown:
        raise ValueError(
            f"Unsupported explanation perturbation(s): {unknown}. "
            f"Use comma-separated values from {sorted(SUPPORTED_EXPLANATION_PERTURBATIONS)}."
        )
    return variants


def stable_seed(*parts: Any) -> int:
    text = "|".join(str(part) for part in parts)
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % (2**32)


def _to_mask_np(mask: Optional[Any]) -> np.ndarray:
    if mask is None:
        return np.zeros((0, 0), dtype=np.uint8)
    if torch.is_tensor(mask):
        arr = mask.detach().float().cpu().numpy()
    else:
        arr = np.asarray(mask)
    arr = np.squeeze(arr)
    if arr.ndim != 2:
        return np.zeros((0, 0), dtype=np.uint8)
    if arr.dtype != np.uint8:
        arr = (arr > 0).astype(np.uint8)
    else:
        arr = (arr > 0).astype(np.uint8)
    return arr


def _random_mask_like(mask_np: np.ndarray, seed: int) -> np.ndarray:
    if mask_np.size == 0:
        return mask_np
    h, w = mask_np.shape
    ys, xs = np.where(mask_np > 0)
    rng = np.random.default_rng(seed)
    if len(xs) == 0 or len(ys) == 0:
        box_w = max(2, int(round(w * 0.15)))
        box_h = max(2, int(round(h * 0.15)))
    else:
        box_w = max(2, int(xs.max() - xs.min() + 1))
        box_h = max(2, int(ys.max() - ys.min() + 1))
    box_w = min(box_w, w)
    box_h = min(box_h, h)
    x0 = int(rng.integers(0, max(w - box_w + 1, 1)))
    y0 = int(rng.integers(0, max(h - box_h + 1, 1)))
    out = np.zeros((h, w), dtype=np.uint8)
    out[y0 : y0 + box_h, x0 : x0 + box_w] = 1
    return out


def _morph_mask(mask_np: np.ndarray, op: str) -> np.ndarray:
    if mask_np.size == 0:
        return mask_np
    kernel_size = max(3, int(round(min(mask_np.shape) * 0.025)) | 1)
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    if op == "dilate":
        return (cv2.dilate(mask_np.astype(np.uint8), kernel, iterations=1) > 0).astype(np.uint8)
    if op == "erode":
        eroded = (cv2.erode(mask_np.astype(np.uint8), kernel, iterations=1) > 0).astype(np.uint8)
        return eroded if eroded.any() else mask_np
    raise ValueError(op)


def _patch_count_from_scores(patch_scores: Optional[Any], topk_idx: Optional[Any]) -> int:
    if patch_scores is not None:
        if torch.is_tensor(patch_scores):
            shape = tuple(patch_scores.shape)
        else:
            shape = tuple(np.asarray(patch_scores).shape)
        if shape:
            return int(shape[-1])
    if topk_idx is not None:
        if torch.is_tensor(topk_idx):
            values = topk_idx.detach().flatten().cpu().tolist()
        else:
            values = list(topk_idx)
        if values:
            return int(max(values)) + 1
    return 0


def _topk_len(topk_idx: Optional[Any]) -> int:
    if topk_idx is None:
        return 0
    if torch.is_tensor(topk_idx):
        return int(topk_idx.numel())
    return len(list(topk_idx))


def _random_topk_like(topk_idx: Optional[Any], patch_scores: Optional[Any], seed: int) -> Optional[list[int]]:
    length = _topk_len(topk_idx)
    patch_count = _patch_count_from_scores(patch_scores, topk_idx)
    if length <= 0 or patch_count <= 0:
        return None
    rng = np.random.default_rng(seed)
    replace = length > patch_count
    return [int(x) for x in rng.choice(patch_count, size=length, replace=replace).tolist()]


def build_explanation_variant_inputs(
    pred_mask: Optional[Any],
    topk_idx: Optional[Any],
    patch_scores: Optional[Any],
    variant: str,
    seed_key: str,
) -> Tuple[Optional[Any], Optional[Sequence[int]]]:
    variant = str(variant or "predicted").strip().lower()
    if variant == "predicted":
        return pred_mask, topk_idx
    seed = stable_seed(seed_key, variant)
    mask_np = _to_mask_np(pred_mask)
    if variant == "random_mask":
        return _random_mask_like(mask_np, seed), topk_idx
    if variant == "dilated_mask":
        return _morph_mask(mask_np, "dilate"), topk_idx
    if variant == "eroded_mask":
        return _morph_mask(mask_np, "erode"), topk_idx
    if variant == "random_topk":
        return pred_mask, _random_topk_like(topk_idx, patch_scores, seed)
    raise ValueError(f"Unsupported explanation perturbation: {variant}")

