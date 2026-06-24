import csv
import json
import os
from typing import Any, Dict, Iterable, Optional

import cv2
import numpy as np
import torch


def write_jsonl(path: str, payload: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def write_single_row_csv(path: str, row: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)


def tensor_mask_to_numpy(mask: Optional[Any]) -> Optional[np.ndarray]:
    if mask is None:
        return None
    if torch.is_tensor(mask):
        mask_np = mask.detach().float().cpu().numpy()
    else:
        mask_np = np.asarray(mask)
    mask_np = np.squeeze(mask_np)
    if mask_np.ndim != 2:
        return None
    return (mask_np > 0).astype(np.uint8)


def save_mask_visuals(
    image_path: str,
    mask: Optional[Any],
    output_dir: str,
    prefix: str,
) -> Dict[str, str]:
    mask_np = tensor_mask_to_numpy(mask)
    if mask_np is None:
        return {}
    image_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image_bgr is None:
        return {}
    if mask_np.shape != image_bgr.shape[:2]:
        mask_np = cv2.resize(
            mask_np,
            (image_bgr.shape[1], image_bgr.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
        mask_np = (mask_np > 0).astype(np.uint8)

    os.makedirs(output_dir, exist_ok=True)
    safe_prefix = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in prefix)
    mask_path = os.path.join(output_dir, f"{safe_prefix}_mask.png")
    overlay_path = os.path.join(output_dir, f"{safe_prefix}_overlay.jpg")

    cv2.imwrite(mask_path, (mask_np * 255).astype(np.uint8))
    overlay = image_bgr.copy()
    red = np.zeros_like(overlay)
    red[:, :, 2] = 255
    alpha = 0.45
    mask_bool = mask_np > 0
    if np.any(mask_bool):
        blended = cv2.addWeighted(overlay, 1.0 - alpha, red, alpha, 0)
        if blended is not None:
            overlay[mask_bool] = blended[mask_bool]
    cv2.imwrite(overlay_path, overlay)
    return {"mask_path": mask_path, "overlay_path": overlay_path}


def _safe_prefix(prefix: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in prefix)


def _resize_mask(mask_np: np.ndarray, image_shape: tuple[int, int]) -> np.ndarray:
    if mask_np.shape != image_shape:
        mask_np = cv2.resize(
            mask_np,
            (image_shape[1], image_shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
    return (mask_np > 0).astype(np.uint8)


def _overlay_mask(image_bgr: np.ndarray, mask_np: np.ndarray, color_bgr: tuple[int, int, int]) -> np.ndarray:
    out = image_bgr.copy()
    color = np.zeros_like(out)
    color[:, :] = color_bgr
    mask_bool = mask_np > 0
    if np.any(mask_bool):
        blended = cv2.addWeighted(out, 0.55, color, 0.45, 0)
        out[mask_bool] = blended[mask_bool]
    return out


def _to_int_list(values: Optional[Any]) -> list[int]:
    if values is None:
        return []
    if torch.is_tensor(values):
        return [int(x) for x in values.detach().cpu().flatten().tolist()]
    try:
        return [int(x) for x in list(values)]
    except Exception:
        return []


def _patch_scores_to_heatmap(
    image_shape: tuple[int, int],
    patch_scores: Optional[Any],
    topk_idx: Optional[Any],
) -> Optional[np.ndarray]:
    patch_array = None
    if patch_scores is not None:
        if torch.is_tensor(patch_scores):
            patch_array = patch_scores.detach().float().cpu().numpy()
        else:
            patch_array = np.asarray(patch_scores, dtype=np.float32)
        patch_array = np.squeeze(patch_array)
    topk_values = _to_int_list(topk_idx)
    patch_count = int(patch_array.shape[-1]) if patch_array is not None and patch_array.ndim >= 1 else 0
    if patch_count <= 0 and topk_values:
        patch_count = max(topk_values) + 1
    grid_side = int(round(np.sqrt(max(patch_count, 1))))
    if grid_side * grid_side != patch_count:
        grid_side = int(np.sqrt(max(patch_count, 1)))
    if grid_side <= 0:
        return None
    grid = np.zeros((grid_side * grid_side,), dtype=np.float32)
    if patch_array is not None and patch_array.size >= grid.size:
        values = patch_array.reshape(-1)[: grid.size].astype(np.float32)
        vmin, vmax = float(values.min()), float(values.max())
        if vmax > vmin:
            grid = (values - vmin) / (vmax - vmin)
    for idx in topk_values:
        if 0 <= idx < grid.size:
            grid[idx] = max(float(grid[idx]), 1.0)
    grid = grid.reshape(grid_side, grid_side)
    heat = cv2.resize(grid, (image_shape[1], image_shape[0]), interpolation=cv2.INTER_CUBIC)
    heat = np.clip(heat * 255.0, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(heat, cv2.COLORMAP_JET)


def save_evidence_visuals(
    image_path: str,
    pred_mask: Optional[Any],
    gt_mask: Optional[Any],
    output_dir: str,
    prefix: str,
    topk_idx: Optional[Any] = None,
    patch_scores: Optional[Any] = None,
) -> Dict[str, str]:
    image_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image_bgr is None:
        return {}
    os.makedirs(output_dir, exist_ok=True)
    safe_prefix = _safe_prefix(prefix)
    paths: Dict[str, str] = {}

    original_path = os.path.join(output_dir, f"{safe_prefix}_original.jpg")
    cv2.imwrite(original_path, image_bgr)
    paths["original_path"] = original_path

    pred_np = tensor_mask_to_numpy(pred_mask)
    if pred_np is not None:
        pred_np = _resize_mask(pred_np, image_bgr.shape[:2])
        pred_mask_path = os.path.join(output_dir, f"{safe_prefix}_pred_mask.png")
        pred_overlay_path = os.path.join(output_dir, f"{safe_prefix}_pred_overlay.jpg")
        cv2.imwrite(pred_mask_path, (pred_np * 255).astype(np.uint8))
        cv2.imwrite(pred_overlay_path, _overlay_mask(image_bgr, pred_np, (0, 0, 255)))
        paths["pred_mask_path"] = pred_mask_path
        paths["pred_overlay_path"] = pred_overlay_path

    gt_np = tensor_mask_to_numpy(gt_mask)
    if gt_np is not None:
        gt_np = _resize_mask(gt_np, image_bgr.shape[:2])
        gt_mask_path = os.path.join(output_dir, f"{safe_prefix}_gt_mask.png")
        gt_overlay_path = os.path.join(output_dir, f"{safe_prefix}_gt_overlay.jpg")
        cv2.imwrite(gt_mask_path, (gt_np * 255).astype(np.uint8))
        cv2.imwrite(gt_overlay_path, _overlay_mask(image_bgr, gt_np, (0, 255, 0)))
        paths["gt_mask_path"] = gt_mask_path
        paths["gt_overlay_path"] = gt_overlay_path

    heatmap = _patch_scores_to_heatmap(image_bgr.shape[:2], patch_scores, topk_idx)
    if heatmap is not None:
        heatmap_path = os.path.join(output_dir, f"{safe_prefix}_topk_heatmap.jpg")
        heatmap_overlay_path = os.path.join(output_dir, f"{safe_prefix}_topk_overlay.jpg")
        cv2.imwrite(heatmap_path, heatmap)
        cv2.imwrite(heatmap_overlay_path, cv2.addWeighted(image_bgr, 0.55, heatmap, 0.45, 0))
        paths["topk_heatmap_path"] = heatmap_path
        paths["topk_overlay_path"] = heatmap_overlay_path
    return paths


def append_jsonl_many(path: str, rows: Iterable[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
