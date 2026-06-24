from __future__ import annotations

import json
import math
import random
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFont


SECTION_NAMES = [
    "Type",
    "Areas",
    "Tampered Content",
    "Visual Inconsistencies",
    "Summary",
]

UNCERTAIN_PATTERNS = [
    r"\buncertain\b",
    r"insufficient evidence",
    r"not enough evidence",
    r"cannot determine",
    r"can't determine",
    r"unable to determine",
    r"not clearly",
    r"no clear evidence",
]

TAMPER_PATTERNS = [
    r"\btampered\b",
    r"\bmanipulated\b",
    r"\bforged\b",
    r"\bfake\b",
    r"\bsuspicious\b",
    r"\binconsistent\b",
]

CUE_TERMS = {
    "lighting": ["lighting", "illumination", "brightness", "exposure"],
    "shadow": ["shadow", "shadows", "highlight", "highlights"],
    "boundary": ["edge", "edges", "boundary", "contour", "seam", "transition"],
    "texture": ["texture", "resolution", "blur", "sharp", "pixel", "artifact"],
    "color": ["color", "tone", "saturation", "white balance"],
    "semantic": ["semantic", "context", "inconsistent with the scene", "does not fit"],
}


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def sample_items(mapping: dict[str, Any], limit: int, seed: int) -> list[tuple[str, Any]]:
    items = list(mapping.items())
    rng = random.Random(seed)
    rng.shuffle(items)
    if limit > 0:
        items = items[:limit]
    return items


def resolve_image_path(dataset_dir: str | Path, split: str, class_name: str, image_name: str) -> Path:
    path = Path(dataset_dir) / split / class_name / image_name
    if path.exists():
        return path
    # Some converted SIDA images keep jpg extension even if descriptions use png.
    stem = Path(image_name).stem
    class_dir = Path(dataset_dir) / split / class_name
    for ext in [".png", ".jpg", ".jpeg", ".webp"]:
        candidate = class_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Cannot find image for {class_name}/{image_name} under {dataset_dir}/{split}")


def resolve_mask_path(dataset_dir: str | Path, split: str, image_name: str) -> Path | None:
    stem = Path(image_name).stem
    mask_dir = Path(dataset_dir) / split / "masks"
    for name in [f"{stem}_mask.png", f"{stem}.png", f"{stem}_mask.jpg", f"{stem}.jpg"]:
        candidate = mask_dir / name
        if candidate.exists():
            return candidate
    return None


def load_mask(mask_path: str | Path | None, size: tuple[int, int]) -> np.ndarray:
    width, height = size
    if not mask_path:
        return np.zeros((height, width), dtype=np.uint8)
    mask = Image.open(mask_path).convert("L")
    if mask.size != (width, height):
        mask = mask.resize((width, height), Image.NEAREST)
    arr = np.asarray(mask)
    return (arr > 0).astype(np.uint8)


def bbox_from_mask(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def bbox_area_ratio(bbox: tuple[int, int, int, int], size: tuple[int, int]) -> float:
    width, height = size
    x0, y0, x1, y1 = bbox
    return max(0, x1 - x0) * max(0, y1 - y0) / max(1, width * height)


def bbox_iou(left: tuple[int, int, int, int] | None, right: tuple[int, int, int, int] | None) -> float:
    if left is None or right is None:
        return 0.0
    ax0, ay0, ax1, ay1 = left
    bx0, by0, bx1, by1 = right
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    a_area = max(0, ax1 - ax0) * max(0, ay1 - ay0)
    b_area = max(0, bx1 - bx0) * max(0, by1 - by0)
    return inter / max(1, a_area + b_area - inter)


def random_bbox_like(
    size: tuple[int, int],
    reference_bbox: tuple[int, int, int, int] | None,
    seed: int,
    max_iou: float = 0.05,
    default_area_ratio: float = 0.10,
) -> tuple[int, int, int, int]:
    width, height = size
    rng = random.Random(seed)
    if reference_bbox is None:
        box_w = int(round(math.sqrt(default_area_ratio) * width))
        box_h = int(round(math.sqrt(default_area_ratio) * height))
    else:
        x0, y0, x1, y1 = reference_bbox
        box_w = max(8, x1 - x0)
        box_h = max(8, y1 - y0)
    box_w = min(max(8, box_w), width)
    box_h = min(max(8, box_h), height)
    best = (0, 0, box_w, box_h)
    for _ in range(200):
        x0 = rng.randint(0, max(0, width - box_w))
        y0 = rng.randint(0, max(0, height - box_h))
        candidate = (x0, y0, x0 + box_w, y0 + box_h)
        if bbox_iou(candidate, reference_bbox) <= max_iou:
            return candidate
        best = candidate
    return best


def mask_from_bbox(bbox: tuple[int, int, int, int], size: tuple[int, int]) -> np.ndarray:
    width, height = size
    x0, y0, x1, y1 = bbox
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[y0:y1, x0:x1] = 1
    return mask


def region_position_label(bbox: tuple[int, int, int, int] | None, size: tuple[int, int]) -> str:
    if bbox is None:
        return "none"
    width, height = size
    x0, y0, x1, y1 = bbox
    cx = ((x0 + x1) / 2.0) / max(width, 1)
    cy = ((y0 + y1) / 2.0) / max(height, 1)
    horiz = "left" if cx < 0.33 else "right" if cx > 0.67 else "central"
    vert = "upper" if cy < 0.33 else "lower" if cy > 0.67 else "middle"
    if horiz == "central" and vert == "middle":
        return "central"
    return f"{vert}-{horiz}"


def overlay_region(
    image_path: str | Path,
    mask: np.ndarray,
    out_path: str | Path,
    label: str,
    color: tuple[int, int, int] = (255, 32, 32),
    alpha: float = 0.35,
) -> None:
    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    if mask.shape != (height, width):
        mask_img = Image.fromarray((mask > 0).astype(np.uint8) * 255, mode="L").resize((width, height), Image.NEAREST)
        mask = (np.asarray(mask_img) > 0).astype(np.uint8)
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    rgba[..., 0] = color[0]
    rgba[..., 1] = color[1]
    rgba[..., 2] = color[2]
    rgba[..., 3] = (mask * int(alpha * 255)).astype(np.uint8)
    overlay = Image.fromarray(rgba, mode="RGBA")
    composed = Image.alpha_composite(image.convert("RGBA"), overlay)
    draw = ImageDraw.Draw(composed)
    bbox = bbox_from_mask(mask)
    if bbox:
        draw.rectangle(bbox, outline=color + (255,), width=max(3, min(width, height) // 160))
    try:
        font = ImageFont.truetype("arial.ttf", max(18, width // 32))
    except Exception:
        font = ImageFont.load_default()
    draw.rectangle((8, 8, min(width - 8, 8 + 12 * len(label)), 40), fill=(0, 0, 0, 160))
    draw.text((14, 14), label, fill=(255, 255, 255, 255), font=font)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    composed.convert("RGB").save(out_path, quality=95)


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def extract_sections(text: str) -> dict[str, str]:
    text = str(text or "")
    sections: dict[str, str] = {}
    for idx, name in enumerate(SECTION_NAMES):
        pattern = re.compile(rf"{re.escape(name)}\s*:\s*", flags=re.IGNORECASE)
        match = pattern.search(text)
        if not match:
            sections[name] = ""
            continue
        start = match.end()
        end = len(text)
        for next_name in SECTION_NAMES[idx + 1 :]:
            next_match = re.search(rf"{re.escape(next_name)}\s*:\s*", text[start:], flags=re.IGNORECASE)
            if next_match:
                end = start + next_match.start()
                break
        sections[name] = normalize_text(text[start:end])
    return sections


def contains_any(text: str, patterns: Iterable[str]) -> bool:
    lower = str(text or "").lower()
    return any(re.search(pattern, lower) for pattern in patterns)


def is_uncertain(text: str) -> bool:
    return contains_any(text, UNCERTAIN_PATTERNS)


def claims_tampered(text: str) -> bool:
    lower = str(text or "").lower()
    if is_uncertain(lower) and not re.search(r"\btampered\b", lower):
        return False
    compact = re.sub(r"^(assistant|type)\s*:\s*", "", lower.strip())
    if re.match(r"^yes\b", compact):
        return True
    if re.match(r"^no\b", compact):
        return False
    if "authentic" in lower and "tampered" not in lower:
        return False
    return contains_any(lower, TAMPER_PATTERNS)


def cue_keys_in_text(text: str) -> list[str]:
    lower = str(text or "").lower()
    keys = []
    for key, terms in CUE_TERMS.items():
        if any(term in lower for term in terms):
            keys.append(key)
    return keys


def mentions_position(text: str, position: str) -> bool:
    lower = str(text or "").lower()
    position = str(position or "").lower()
    if not position or position == "none":
        return False
    parts = [p for p in re.split(r"[-_\s]+", position) if p and p != "middle"]
    return all(part in lower for part in parts)
