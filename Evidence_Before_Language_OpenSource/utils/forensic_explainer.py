from __future__ import annotations

import json
import math
import os
import re
import hashlib
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPImageProcessor, PreTrainedTokenizerBase


@dataclass
class ExplanationResult:
    class_name: str
    region_key: str
    region_label: str
    cues: List[str]
    cue_keys: List[str]
    explanation: str
    keywords: List[str]
    evidence: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _ensure_rgb(image: np.ndarray) -> np.ndarray:
    if image is None:
        raise ValueError("image is None")
    if image.ndim != 3:
        raise ValueError(f"Expected HxWx3 image, got shape={image.shape}")
    if image.shape[2] == 3:
        return image
    if image.shape[2] == 4:
        return image[:, :, :3]
    raise ValueError(f"Unsupported channel count: {image.shape[2]}")


def _load_rgb_image(image_path: str) -> np.ndarray:
    image_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError(f"Failed to read image: {image_path}")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def _mask_to_numpy(mask: Any) -> np.ndarray:
    if mask is None:
        return np.zeros((0, 0), dtype=np.uint8)
    if torch.is_tensor(mask):
        mask_np = mask.detach().cpu().float().numpy()
    else:
        mask_np = np.asarray(mask)
    mask_np = np.squeeze(mask_np)
    if mask_np.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape={mask_np.shape}")
    if mask_np.dtype != np.uint8:
        mask_np = (mask_np > 0).astype(np.uint8)
    return mask_np


def _safe_float(value: float) -> float:
    try:
        if math.isnan(float(value)) or math.isinf(float(value)):
            return 0.0
    except Exception:
        return 0.0
    return float(value)


def _crop_bbox(mask: np.ndarray, pad_ratio: float = 0.15) -> Optional[Tuple[int, int, int, int]]:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return None
    h, w = mask.shape
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    pad_x = max(1, int((x1 - x0) * pad_ratio))
    pad_y = max(1, int((y1 - y0) * pad_ratio))
    x0 = max(0, x0 - pad_x)
    y0 = max(0, y0 - pad_y)
    x1 = min(w, x1 + pad_x)
    y1 = min(h, y1 + pad_y)
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def _crop_image(image: np.ndarray, bbox: Optional[Tuple[int, int, int, int]]) -> np.ndarray:
    if bbox is None:
        return image
    x0, y0, x1, y1 = bbox
    return image[y0:y1, x0:x1]


def _mask_boundary(mask: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    kernel_size = max(3, int(kernel_size))
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    dilated = cv2.dilate(mask, kernel, iterations=1)
    eroded = cv2.erode(mask, kernel, iterations=1)
    boundary = (dilated > 0) & (eroded == 0)
    return boundary.astype(np.uint8)


def _mask_ring(mask: np.ndarray, kernel_size: int = 9) -> np.ndarray:
    kernel_size = max(5, int(kernel_size))
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    dilated = cv2.dilate(mask, kernel, iterations=1)
    ring = (dilated > 0) & (mask == 0)
    return ring.astype(np.uint8)


def _connected_components(mask: np.ndarray) -> int:
    if mask.sum() == 0:
        return 0
    num_labels, _, _, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return max(0, num_labels - 1)


def _image_stats(image: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    image = _ensure_rgb(image).astype(np.float32)
    mask = (mask > 0).astype(np.uint8)
    ring = _mask_ring(mask)
    boundary = _mask_boundary(mask)

    gray = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    lab = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    sobelx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(sobelx * sobelx + sobely * sobely)

    def _mean(arr: np.ndarray, region: np.ndarray) -> float:
        if region.sum() == 0:
            return 0.0
        return float(arr[region > 0].mean())

    def _var(arr: np.ndarray, region: np.ndarray) -> float:
        if region.sum() == 0:
            return 0.0
        return float(arr[region > 0].var())

    mask_f = mask > 0
    ring_f = ring > 0
    boundary_f = boundary > 0

    gray_mean_in = _mean(gray, mask_f)
    gray_mean_ring = _mean(gray, ring_f)
    lab_mean_in = lab[mask_f].mean(axis=0) if mask_f.sum() > 0 else np.zeros(3, dtype=np.float32)
    lab_mean_ring = lab[ring_f].mean(axis=0) if ring_f.sum() > 0 else np.zeros(3, dtype=np.float32)

    mask_dark_ratio = float((gray[mask_f] < 0.35).mean()) if mask_f.sum() > 0 else 0.0
    ring_dark_ratio = float((gray[ring_f] < 0.35).mean()) if ring_f.sum() > 0 else 0.0

    return {
        "gray_mean_delta": abs(gray_mean_in - gray_mean_ring),
        "gray_dark_ratio_delta": abs(mask_dark_ratio - ring_dark_ratio),
        "texture_delta": abs(_var(lap, mask_f) - _var(lap, ring_f)),
        "edge_delta": abs(_mean(grad, boundary_f) - _mean(grad, ring_f)),
        "color_delta": float(np.linalg.norm(lab_mean_in - lab_mean_ring)),
        "boundary_ratio": float(boundary_f.mean()),
        "ring_ratio": float(ring_f.mean()),
    }


def _patch_geometry(topk_idx: Optional[Sequence[int]], patch_count: int, mask: np.ndarray) -> Dict[str, float]:
    if topk_idx is None:
        return {
            "topk_dispersion": 0.0,
            "topk_inside_ratio": 0.0,
            "topk_boundary_ratio": 0.0,
        }
    if patch_count <= 0:
        return {
            "topk_dispersion": 0.0,
            "topk_inside_ratio": 0.0,
            "topk_boundary_ratio": 0.0,
        }
    grid_side = int(round(math.sqrt(patch_count)))
    if grid_side * grid_side != patch_count:
        grid_side = int(math.sqrt(patch_count))
    if grid_side <= 0:
        return {
            "topk_dispersion": 0.0,
            "topk_inside_ratio": 0.0,
            "topk_boundary_ratio": 0.0,
        }

    patch_mask = cv2.resize(mask.astype(np.uint8), (grid_side, grid_side), interpolation=cv2.INTER_NEAREST)
    boundary_map = _mask_boundary(patch_mask)
    coords = []
    for idx in topk_idx:
        idx = int(idx)
        x = idx % grid_side
        y = idx // grid_side
        if 0 <= x < grid_side and 0 <= y < grid_side:
            coords.append((x, y))
    if not coords:
        return {
            "topk_dispersion": 0.0,
            "topk_inside_ratio": 0.0,
            "topk_boundary_ratio": 0.0,
        }
    pts = np.asarray(coords, dtype=np.float32)
    center = pts.mean(axis=0, keepdims=True)
    dispersion = float(np.linalg.norm(pts - center, axis=1).mean() / max(grid_side, 1))
    inside_ratio = float(np.mean([patch_mask[y, x] > 0 for x, y in coords]))
    boundary_ratio = float(np.mean([boundary_map[y, x] > 0 for x, y in coords]))
    return {
        "topk_dispersion": dispersion,
        "topk_inside_ratio": inside_ratio,
        "topk_boundary_ratio": boundary_ratio,
    }


DEFAULT_CONTEXT_PROMPTS: Dict[str, Dict[str, Any]] = {
    "person": {
        "label_zh": "人物",
        "prompts": [
            "a photo of a person",
            "a person standing in the scene",
            "people in an image",
        ],
    },
    "face": {
        "label_zh": "人脸",
        "prompts": [
            "a face in an image",
            "a close-up face",
            "a portrait photo",
        ],
    },
    "animal": {
        "label_zh": "动物",
        "prompts": [
            "an animal in an image",
            "a photo of an animal",
            "a pet or wild animal",
        ],
    },
    "vehicle": {
        "label_zh": "车辆",
        "prompts": [
            "a vehicle in an image",
            "a car or truck",
            "traffic on a road",
        ],
    },
    "ground": {
        "label_zh": "地面",
        "prompts": [
            "a ground surface",
            "a person standing on the ground",
            "an outdoor ground region",
        ],
    },
    "road": {
        "label_zh": "道路",
        "prompts": [
            "a road surface",
            "a street scene",
            "a paved road",
        ],
    },
    "grass": {
        "label_zh": "草地",
        "prompts": [
            "grass in an outdoor scene",
            "a grassy field",
            "green vegetation on the ground",
        ],
    },
    "sky": {
        "label_zh": "天空",
        "prompts": [
            "sky in an image",
            "a blue sky",
            "clouds in the sky",
        ],
    },
    "building": {
        "label_zh": "建筑",
        "prompts": [
            "a building in an image",
            "an urban scene",
            "a wall or building facade",
        ],
    },
    "indoor": {
        "label_zh": "室内场景",
        "prompts": [
            "an indoor scene",
            "a room interior",
            "furniture in a room",
        ],
    },
    "water": {
        "label_zh": "水面",
        "prompts": [
            "water in an image",
            "a river or sea",
            "a lake surface",
        ],
    },
}


def _join_zh(items: Sequence[str], limit: int = 3) -> str:
    deduped = _dedupe_labels(items, limit=limit)
    return "、".join(deduped) if deduped else "当前场景"


def _dedupe_labels(items: Sequence[str], limit: Optional[int] = None) -> List[str]:
    deduped = []
    for item in items:
        item = str(item).strip()
        if item and item not in deduped:
            deduped.append(item)
        if limit is not None and len(deduped) >= limit:
            break
    return deduped


def _normalize_context_label(label: str) -> str:
    if label == "人脸":
        return "人物"
    return label


CAPTION_ACTION_WORDS = {
    "playing",
    "shaking",
    "walking",
    "standing",
    "sitting",
    "riding",
    "wearing",
    "holding",
    "eating",
    "looking",
    "brushing",
    "running",
    "jumping",
    "flying",
    "driving",
    "parked",
    "laying",
    "lying",
    "reading",
    "singing",
    "is",
    "are",
    "was",
    "were",
    "has",
    "have",
    "had",
}

CAPTION_BOUNDARY_WORDS = {
    "with",
    "on",
    "at",
    "near",
    "beside",
    "next",
    "under",
    "over",
    "inside",
    "in",
    "by",
    "from",
    "to",
    "of",
}

HUMAN_SUBJECT_TOKENS = {
    "person",
    "people",
    "man",
    "woman",
    "boy",
    "girl",
    "child",
    "kid",
    "baby",
    "player",
    "athlete",
    "rider",
    "skier",
    "surfer",
    "worker",
    "driver",
    "tennis",
    "baseball",
    "soccer",
    "football",
    "basketball",
}

ANIMAL_SUBJECT_TOKENS = {
    "animal",
    "horse",
    "giraffe",
    "dog",
    "cat",
    "bird",
    "cow",
    "sheep",
    "zebra",
    "elephant",
    "bear",
    "deer",
    "lion",
    "tiger",
    "monkey",
    "goat",
    "camel",
}

PRODUCT_OBJECT_TOKENS = {
    "bottle",
    "can",
    "jar",
    "cup",
    "plate",
    "box",
    "bag",
    "sign",
    "label",
    "logo",
    "shirt",
    "jersey",
    "helmet",
    "shoe",
    "car",
    "truck",
    "train",
    "bus",
    "motorcycle",
    "bicycle",
    "boat",
    "airplane",
    "plane",
}

COARSE_REGION_KEYS = {
    "face",
    "object",
    "background",
    "sky",
    "ground",
    "wall",
    "vegetation",
    "road",
}

FACE_PART_KEYS = {"eyes", "eye", "mouth", "nose", "hair", "ear", "head"}
BODY_PART_KEYS = {
    "hand",
    "arm",
    "leg",
    "foot",
    "upper_body",
    "body",
    "clothing",
    "shirt",
    "jacket",
    "jersey",
    "helmet",
    "shoe",
    "neck",
}
ANIMAL_PART_KEYS = {"mane", "tail", "wing", "horn", "beak", "hoof", "paw", "neck", "head"}
OBJECT_PART_KEYS = {"label", "logo", "surface", "object_surface", "can", "jar", "plate"}
FINE_PART_KEYS = FACE_PART_KEYS | BODY_PART_KEYS | ANIMAL_PART_KEYS | OBJECT_PART_KEYS

PART_DISPLAY_NAMES = {
    "upper_body": "upper body",
    "object_surface": "object surface",
}


def _caption_tokens(text: Optional[str]) -> List[str]:
    if not text:
        return []
    tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
    while tokens and tokens[0] in {"a", "an", "the"}:
        tokens = tokens[1:]
    return tokens


def _truncate_subject_tokens(tokens: Sequence[str]) -> List[str]:
    if not tokens:
        return []
    compact_tokens = []
    for token in tokens:
        if compact_tokens and token == compact_tokens[-1]:
            continue
        compact_tokens.append(token)
    tokens = compact_tokens
    stop_at = len(tokens)
    for idx, token in enumerate(tokens):
        if idx > 0 and token in CAPTION_ACTION_WORDS:
            stop_at = idx
            break
    if stop_at == len(tokens):
        for idx, token in enumerate(tokens):
            if idx >= 1 and token in CAPTION_BOUNDARY_WORDS:
                stop_at = idx
                break
    return list(tokens[: max(1, stop_at)])


def _caption_subject(region_caption: Optional[str], image_caption: Optional[str]) -> Optional[str]:
    region_tokens = _caption_tokens(region_caption)
    if not region_tokens:
        return None
    image_tokens = _caption_tokens(image_caption)
    common = []
    for image_token, region_token in zip(image_tokens, region_tokens):
        if image_token != region_token:
            break
        common.append(region_token)
    if len(common) >= 2:
        subject_tokens = _truncate_subject_tokens(common)
    else:
        subject_tokens = _truncate_subject_tokens(region_tokens)
    if not subject_tokens:
        return None
    return " ".join(subject_tokens[:8])


def _subject_tokens(*texts: Optional[str]) -> set:
    tokens = []
    for text in texts:
        tokens.extend(_caption_tokens(text))
    return set(tokens)


def _subject_allows_part(
    region_key: str,
    subject: Optional[str],
    image_caption: Optional[str],
    region_caption: Optional[str],
) -> bool:
    key = str(region_key).lower()
    if key not in FINE_PART_KEYS:
        return True

    tokens = _subject_tokens(subject, image_caption, region_caption)
    is_human = bool(tokens & HUMAN_SUBJECT_TOKENS)
    is_animal = bool(tokens & ANIMAL_SUBJECT_TOKENS)
    is_living = is_human or is_animal
    is_object_like = bool(tokens & PRODUCT_OBJECT_TOKENS)

    if key in ANIMAL_PART_KEYS and key not in {"head", "neck"}:
        return is_animal
    if key in FACE_PART_KEYS:
        return is_living
    if key in BODY_PART_KEYS:
        if key in {"leg", "foot", "neck"}:
            return is_living
        return is_human
    if key in {"label", "logo"}:
        return is_object_like
    if key in {"can", "jar", "plate"}:
        return key in tokens or is_object_like
    if key in {"surface", "object_surface"}:
        return True
    return True


def _best_coarse_region(scores: Dict[str, float]) -> Tuple[Optional[str], float]:
    candidates = [(key, score) for key, score in scores.items() if key in COARSE_REGION_KEYS]
    if not candidates:
        return None, float("-inf")
    return max(candidates, key=lambda item: item[1])


def _fallback_region_for_part(region_key: str, scores: Dict[str, float]) -> str:
    key = str(region_key).lower()
    preferred = []
    if key in FACE_PART_KEYS:
        preferred.extend(["face", "object"])
    elif key in BODY_PART_KEYS or key in ANIMAL_PART_KEYS:
        preferred.extend(["object", "face"])
    elif key in OBJECT_PART_KEYS:
        preferred.extend(["object"])
    preferred.extend(["object", "background", "ground", "wall", "road", "vegetation", "sky"])

    seen = set()
    for candidate in preferred:
        if candidate in seen:
            continue
        seen.add(candidate)
        if candidate in scores:
            return candidate

    coarse_key, _ = _best_coarse_region(scores)
    return coarse_key or "object"


def _possessive_phrase(subject: str) -> str:
    subject = subject.strip()
    if not subject:
        return subject
    if subject.endswith("'s") or subject.endswith("'"):
        return subject
    if subject.endswith("s"):
        return subject + "'"
    return subject + "'s"


def _compose_region_subject(
    region_key: str,
    region_subject: Optional[str],
    image_caption: Optional[str],
    region_caption: Optional[str] = None,
) -> Optional[str]:
    subject = (region_subject or _caption_subject(region_caption, image_caption) or _caption_subject(image_caption, None) or "").strip()
    if not subject:
        return None
    key = str(region_key).lower()
    if key in FINE_PART_KEYS and not _subject_allows_part(key, subject, image_caption, region_caption):
        return subject

    if key in FACE_PART_KEYS | BODY_PART_KEYS | ANIMAL_PART_KEYS:
        part = PART_DISPLAY_NAMES.get(key, key)
        return f"{_possessive_phrase(subject)} {part}"

    if key in OBJECT_PART_KEYS:
        part = PART_DISPLAY_NAMES.get(key, key)
        subject_tokens = _subject_tokens(subject)
        if key in {"can", "jar", "plate"}:
            if key in subject_tokens:
                return subject
            return f"the {part} region"
        return f"the {part} of the {subject}"
    return subject


def _mask_position_label(mask: np.ndarray) -> str:
    bbox = _crop_bbox(mask, pad_ratio=0.0)
    if bbox is None:
        return "图像中"
    x0, y0, x1, y1 = bbox
    h, w = mask.shape
    cx = (x0 + x1) / 2.0 / max(w, 1)
    cy = (y0 + y1) / 2.0 / max(h, 1)
    horizontal = "左侧" if cx < 0.38 else "右侧" if cx > 0.62 else "中央"
    vertical = "上方" if cy < 0.38 else "下方" if cy > 0.62 else "中部"
    if horizontal == "中央" and vertical == "中部":
        return "图像中央"
    if horizontal == "中央":
        return f"图像{vertical}"
    if vertical == "中部":
        return f"图像{horizontal}"
    return f"图像{horizontal}{vertical}"


def _region_phrase(
    region_key: str,
    region_label: str,
    context_labels: Sequence[str],
    position_label: str = "图像中",
    image_caption: Optional[str] = None,
    region_caption: Optional[str] = None,
) -> str:
    if region_caption:
        region_subject = _caption_subject(region_caption, image_caption) or region_caption
        return f"{position_label}的“{region_subject}”区域"
    labels = set(context_labels)
    if region_key in {"ground", "road"} and ("人物" in labels or "人脸" in labels):
        return f"{position_label}人物附近或脚下的{region_label}区域"
    if region_key in {"ground", "road"} and "车辆" in labels:
        return f"{position_label}车辆所在场景中的{region_label}区域"
    if region_key in {"sky", "background", "wall", "vegetation"}:
        return f"{position_label}场景背景中的{region_label}区域"
    if region_key == "face":
        return f"{position_label}人物脸部区域"
    if region_key == "object":
        if image_caption:
            return f"{position_label}与“{image_caption}”相关的主体区域"
        return f"{position_label}主体物体区域"
    return f"{position_label}{region_label}区域"


def _cue_detail(cue_key: str, cue_label: str, region: str, seed: str) -> str:
    variants = {
        "boundary": [
            "该区域的轮廓边缘连续性不足",
            "该区域边界处存在不自然的过渡痕迹",
            "该区域与周围内容的交界处出现边缘断裂感",
            "该区域边缘融合不充分，边界一致性较弱",
        ],
        "texture": [
            "该区域内部纹理统计与周围内容不一致",
            "该区域表面细节呈现异常的纹理分布",
            "该区域局部纹理连续性弱于邻近区域",
            "该区域内部细节存在可疑的纹理失配",
        ],
        "lighting": [
            "该区域与周围内容的光照响应不一致",
            "该区域局部亮度关系与场景光照不匹配",
            "该区域和邻域之间存在异常光照差异",
            "该区域的明暗分布与整体照明条件不协调",
        ],
        "shadow": [
            "该区域内外的亮暗过渡存在异常",
            "该区域附近的阴影强度与周边不协调",
            "该区域与邻域之间的阴影关系不自然",
            "该区域局部暗部变化与场景阴影规律不一致",
        ],
        "color": [
            "该区域内部与邻域之间存在明显色彩偏移",
            "该区域和周围内容的颜色分布不一致",
            "该区域局部色调与邻近背景存在异常差异",
            "该区域与周边过渡带之间出现可疑色差",
        ],
        "semantic": [
            "该区域与整图语义上下文存在不匹配",
            "该区域内容和全局场景关系不够一致",
            "该区域的语义属性与周围上下文存在冲突",
            "该区域在场景语义上与整体画面衔接不足",
        ],
    }
    if cue_key in variants:
        return _stable_choice(variants[cue_key], seed, cue_key, region)
    if cue_key == "boundary":
        return f"该区域的边缘交界处存在{cue_label}"
    if cue_key == "texture":
        return f"该区域内部纹理出现{cue_label}"
    if cue_key == "lighting":
        return f"该区域与周围区域之间存在{cue_label}"
    if cue_key == "shadow":
        return f"该区域内外亮暗过渡位置出现{cue_label}"
    if cue_key == "color":
        return f"该区域内部与邻域之间出现{cue_label}"
    if cue_key == "semantic":
        return f"该区域与整图语义上下文之间存在{cue_label}"
    return f"该区域出现{cue_label}"


def _join_details(details: Sequence[str]) -> str:
    details = [item for item in details if item]
    if not details:
        return "该区域存在异常线索"
    if len(details) == 1:
        return details[0]
    return "、".join(details[:-1]) + "，并且" + details[-1]


def _stable_choice(options: Sequence[str], *parts: Any) -> str:
    if not options:
        return ""
    seed = "|".join(str(part) for part in parts)
    digest = hashlib.sha1(seed.encode("utf-8")).hexdigest()
    index = int(digest[:8], 16) % len(options)
    return options[index]


def _position_phrase_en(mask_center_norm: Optional[Sequence[float]]) -> str:
    if not mask_center_norm or len(mask_center_norm) < 2:
        return "In the image"
    try:
        cx = float(mask_center_norm[0])
        cy = float(mask_center_norm[1])
    except Exception:
        return "In the image"
    horizontal = "left" if cx < 0.38 else "right" if cx > 0.62 else "central"
    vertical = "upper" if cy < 0.38 else "lower" if cy > 0.62 else "central"
    if horizontal == "central" and vertical == "central":
        return "In the central part of the image"
    if horizontal == "central":
        return f"In the {vertical}-central part of the image"
    if vertical == "central":
        return f"In the central-{horizontal} part of the image"
    return f"In the {vertical}-{horizontal} part of the image"


def _position_compact_en(mask_center_norm: Optional[Sequence[float]]) -> str:
    if not mask_center_norm or len(mask_center_norm) < 2:
        return "image area"
    try:
        cx = float(mask_center_norm[0])
        cy = float(mask_center_norm[1])
    except Exception:
        return "image area"
    horizontal = "left" if cx < 0.38 else "right" if cx > 0.62 else "central"
    vertical = "upper" if cy < 0.38 else "lower" if cy > 0.62 else "central"
    if horizontal == "central" and vertical == "central":
        return "central part"
    if horizontal == "central":
        return f"{vertical}-central part"
    if vertical == "central":
        return f"central-{horizontal} part"
    return f"{vertical}-{horizontal} part"


def _cue_name_en(cue_key: str) -> str:
    names = {
        "boundary": "boundary discontinuity",
        "texture": "texture inconsistency",
        "lighting": "lighting mismatch",
        "shadow": "shadow inconsistency",
        "color": "color mismatch",
        "semantic": "semantic inconsistency",
        "full_synthetic": "global synthesis artifacts",
    }
    return names.get(str(cue_key), str(cue_key).replace("_", " "))


def _cue_detail_en(cue_key: str, region: str, seed: str) -> str:
    variants = {
        "boundary": [
            f"the boundary around {region} shows an unnatural transition to adjacent content",
            f"the contour of {region} is not well aligned with the surrounding pixels",
            f"edge continuity weakens where {region} meets the neighboring scene",
        ],
        "texture": [
            f"the internal texture statistics of {region} differ from nearby regions",
            f"fine-grained texture inside {region} appears locally inconsistent",
            f"surface details in {region} do not follow the surrounding texture pattern",
        ],
        "lighting": [
            f"the illumination response of {region} is inconsistent with the scene lighting",
            f"local brightness around {region} deviates from the neighboring context",
            f"the light distribution in {region} is not coherent with the whole image",
        ],
        "shadow": [
            f"shadow and dark-to-bright transitions around {region} appear abnormal",
            f"the shadow strength near {region} is not consistent with adjacent content",
            f"local shading in {region} does not follow the scene-level shadow pattern",
        ],
        "color": [
            f"the color distribution of {region} shifts relative to nearby pixels",
            f"local color tones in {region} do not match the surrounding region",
            f"a visible chromatic discrepancy appears between {region} and its neighborhood",
        ],
        "semantic": [
            f"{region} is less consistent with the global semantic context",
            f"the content of {region} does not fully match the surrounding scene relation",
            f"semantic compatibility weakens between {region} and the rest of the image",
        ],
    }
    if cue_key in variants:
        return _stable_choice(variants[cue_key], seed, cue_key, region)
    return f"{region} contains localized forensic inconsistency"


def _tamper_type_en(class_name: str) -> str:
    class_name = str(class_name).lower()
    if class_name in {"real", "negative", "authentic", "au"}:
        return "authentic"
    if class_name in {"full_synthetic", "full", "synthetic"}:
        return "full synthetic"
    return "object tampered"


class ForensicExplainer:
    def __init__(
        self,
        clip_model: torch.nn.Module,
        clip_image_processor: CLIPImageProcessor,
        tokenizer: PreTrainedTokenizerBase,
        prompt_cfg: Dict[str, Any],
        device: Optional[torch.device] = None,
        region_pad_ratio: float = 0.15,
        style: str = "natural",
        structured_visual_cues: bool = False,
    ):
        self.clip_model = clip_model
        self.clip_image_processor = clip_image_processor
        self.tokenizer = tokenizer
        self.prompt_cfg = prompt_cfg
        self.device = device or next(clip_model.parameters()).device
        self.region_pad_ratio = float(region_pad_ratio)
        self.structured_visual_cues = bool(structured_visual_cues)
        self.part_score_margin = float(prompt_cfg.get("part_score_margin", 0.015))
        self.part_max_area_ratio = float(prompt_cfg.get("part_max_area_ratio", 0.12))
        self.style = str(style).lower()
        if self.style not in {"natural", "structured"}:
            raise ValueError(f"Unsupported explanation style: {style}")
        self.region_prompts = prompt_cfg.get("region_prompts", {})
        self.context_prompts = prompt_cfg.get("context_prompts", DEFAULT_CONTEXT_PROMPTS)
        self.cue_labels = prompt_cfg.get("cue_labels", {})
        self.templates = prompt_cfg.get("sentence_templates", {})
        self.dtype = next(clip_model.parameters()).dtype
        self._region_bank = self._build_region_bank()
        self._context_bank = self._build_context_bank()

    @classmethod
    def from_files(
        cls,
        clip_model: torch.nn.Module,
        clip_image_processor: CLIPImageProcessor,
        tokenizer: PreTrainedTokenizerBase,
        prompt_cfg_path: str,
        device: Optional[torch.device] = None,
        region_pad_ratio: float = 0.15,
        style: str = "natural",
        structured_visual_cues: bool = False,
    ) -> "ForensicExplainer":
        with open(prompt_cfg_path, "r", encoding="utf-8") as f:
            prompt_cfg = json.load(f)
        return cls(
            clip_model=clip_model,
            clip_image_processor=clip_image_processor,
            tokenizer=tokenizer,
            prompt_cfg=prompt_cfg,
            device=device,
            region_pad_ratio=region_pad_ratio,
            style=style,
            structured_visual_cues=structured_visual_cues,
        )

    def _render_structured_text(
        self,
        class_name: str,
        caption_text: str,
        region_caption_text: Optional[str],
        region_subject: Optional[str],
        region_label: str,
        cue_keys: Sequence[str],
        evidence: Dict[str, Any],
    ) -> str:
        tamper_type = _tamper_type_en(class_name)
        if (
            tamper_type == "object tampered"
            and str(evidence.get("region_key", "")).lower() in FINE_PART_KEYS
        ):
            tamper_type = "part tampered"
        compact_position = _position_compact_en(evidence.get("mask_center_norm"))
        content = (region_subject or region_caption_text or region_label or "the localized region").strip()
        if not content:
            content = "the localized region"
        if content.lower() in {"real", "authentic", "negative", "au"}:
            content = _caption_subject(caption_text, None) or caption_text or "the localized region"
        area_pct = 100.0 * float(evidence.get("mask_area_ratio", 0.0))
        component_count = int(evidence.get("component_count", 0) or 0)
        has_reliable_mask = area_pct >= 0.05 and component_count > 0
        evidence_suspicious = (
            tamper_type == "authentic"
            and area_pct >= 0.30
            and component_count > 0
        )
        if evidence_suspicious:
            tamper_type = "object tampered"
            if str(evidence.get("region_key", "")).lower() in FINE_PART_KEYS:
                tamper_type = "part tampered"
            has_reliable_mask = True
        if tamper_type == "object tampered" and has_reliable_mask and area_pct < 3.0:
            tamper_type = "part tampered"
        if has_reliable_mask:
            area_sentence = (
                f"Located in the {compact_position} of the image, "
                f"on the \"{content}\" region."
            )
        else:
            area_sentence = (
                "No reliable pixel-level tampered region is isolated; "
                f"the decision is supported by image-level or patch-level evidence associated with \"{content}\"."
            )
        if tamper_type == "authentic":
            return (
                "Type: authentic\n"
                "Areas:\n"
                "No localized tampered region is predicted.\n"
                "Tampered Content:\n"
                "None.\n"
                "Visual Inconsistencies:\n"
                "No salient localized forensic inconsistency is detected.\n"
                "Summary:\n"
                f"The given image is authentic based on the current localized evidence for \"{caption_text}\"."
            )
        if tamper_type == "full synthetic":
            return (
                "Type: full synthetic\n"
                "Areas:\n"
                "The suspected evidence is distributed at the image level rather than confined to a local mask.\n"
                "Tampered Content:\n"
                f"The full image content described as \"{caption_text}\".\n"
                "Visual Inconsistencies:\n"
                "Global structure and texture cues indicate image-level synthesis artifacts.\n"
                "Summary:\n"
                "The given image is full synthetic based on the above global forensic evidence."
            )

        display_tamper_type = f"{{{tamper_type}}}" if tamper_type.endswith("tampered") else tamper_type
        cue_details_en = [
            _cue_detail_en(key, content, seed=f"{evidence.get('image_path', '')}|structured|{key}|{content}")
            for key in list(cue_keys)[:3]
        ]
        if self.structured_visual_cues and cue_details_en:
            cue_names = ", ".join(_cue_name_en(key) for key in list(cue_keys)[:3])
            visual_text = (
                f"The localized forensic evidence around {content} is mainly supported by {cue_names}. "
                + "; ".join(cue_details_en)
                + "."
            )
        else:
            visual_text = (
                f"The tampered region around {content} does not seamlessly match the surrounding image. "
                "Different lighting, color tones, and brightness levels appear locally; the edges are less "
                "continuous, texture or resolution differs, and shadows/highlights are inconsistent."
            )
        evidence["visual_cue_text"] = visual_text
        evidence["visual_cue_keys"] = list(cue_keys)[:3]
        content_scope = (
            f"The localized part of {content}, including its visible appearance details "
            f"within the image described as \"{caption_text}\"."
            if has_reliable_mask
            else f"The suspected content is associated with the visible local details of \"{content}\" "
            f"in the image described as \"{caption_text}\"."
        )
        return (
            f"Type: {display_tamper_type}\n"
            "Areas:\n"
            f"{area_sentence}\n"
            "Tampered Content:\n"
            f"{content_scope}\n"
            "Visual Inconsistencies:\n"
            f"{visual_text}\n"
            "Summary:\n"
            f"The given image is {tamper_type} based on the above analysis."
        )

    def _encode_texts(self, prompts: Sequence[str]) -> torch.Tensor:
        tokens = self.tokenizer(
            list(prompts),
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        tokens = {k: v.to(self.device) for k, v in tokens.items()}
        with torch.no_grad():
            text_features = self.clip_model.get_text_features(**tokens)
        return F.normalize(text_features.float(), dim=-1)

    def _build_region_bank(self) -> Dict[str, Dict[str, Any]]:
        return self._build_prompt_bank(self.region_prompts)

    def _build_context_bank(self) -> Dict[str, Dict[str, Any]]:
        return self._build_prompt_bank(self.context_prompts)

    def _build_prompt_bank(self, prompt_groups: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        bank = {}
        for key, info in prompt_groups.items():
            prompts = info.get("prompts", [])
            if not prompts:
                continue
            embeds = self._encode_texts(prompts)
            bank[key] = {
                "label_zh": info.get("label_zh", key),
                "embeds": F.normalize(embeds.mean(dim=0, keepdim=True), dim=-1),
                "prompts": prompts,
            }
        return bank

    def _image_embedding(self, image_np: np.ndarray) -> torch.Tensor:
        image_np = _ensure_rgb(image_np)
        if image_np.dtype != np.uint8:
            image_np = np.clip(image_np, 0, 255).astype(np.uint8)
        image_pil = Image.fromarray(image_np)
        processed = self.clip_image_processor.preprocess(image_pil, return_tensors=None)["pixel_values"]
        pixel_array = np.asarray(processed, dtype=np.float32)
        if pixel_array.ndim == 3:
            pixel_array = pixel_array[None, ...]
        try:
            pixel_values = torch.from_numpy(pixel_array)
        except Exception:
            # Some server images have a broken torch/numpy bridge after bf16 inference.
            pixel_values = torch.tensor(pixel_array.astype(float).tolist(), dtype=torch.float32)
        pixel_values = pixel_values.to(self.device, dtype=self.dtype)
        with torch.no_grad():
            feats = self.clip_model.get_image_features(pixel_values=pixel_values)
        return F.normalize(feats.float(), dim=-1).squeeze(0)

    def _score_bank(self, feat: torch.Tensor, bank: Dict[str, Dict[str, Any]]) -> Dict[str, float]:
        scores = {}
        for key, item in bank.items():
            emb = item["embeds"].squeeze(0)
            scores[key] = float(torch.dot(feat, emb))
        return scores

    def _predict_region(
        self,
        image_np: np.ndarray,
        mask_np: np.ndarray,
        image_caption: Optional[str] = None,
        region_caption: Optional[str] = None,
    ) -> Tuple[str, str, Dict[str, float]]:
        bbox = _crop_bbox(mask_np, pad_ratio=self.region_pad_ratio)
        crop_np = _crop_image(image_np, bbox)
        full_feat = self._image_embedding(image_np)
        crop_feat = self._image_embedding(crop_np)
        crop_scores = self._score_bank(crop_feat, self._region_bank)
        full_scores = self._score_bank(full_feat, self._region_bank)
        scores = {
            key: 0.7 * crop_scores.get(key, 0.0) + 0.3 * full_scores.get(key, 0.0)
            for key in self._region_bank
        }
        best_key = max(scores, key=scores.get) if scores else "background"
        if best_key in FINE_PART_KEYS:
            subject = _caption_subject(region_caption, image_caption) or _caption_subject(image_caption, None)
            part_allowed = _subject_allows_part(best_key, subject, image_caption, region_caption)
            part_area = float(mask_np.mean()) if mask_np.size > 0 else 0.0
            part_area_allowed = (
                best_key in OBJECT_PART_KEYS
                or part_area <= self.part_max_area_ratio
            )
            coarse_key, coarse_score = _best_coarse_region(scores)
            part_margin = scores.get(best_key, float("-inf")) - coarse_score
            if (
                (not part_allowed)
                or (not part_area_allowed)
                or (coarse_key and part_margin < self.part_score_margin)
            ):
                best_key = _fallback_region_for_part(best_key, scores)
        best_info = self.region_prompts.get(best_key, {})
        best_label = best_info.get("label_en") or best_info.get("label_zh") or best_key
        return best_key, best_label, scores

    def _predict_context(self, image_np: np.ndarray, top_k: int = 3) -> Tuple[List[str], Dict[str, float]]:
        if not self._context_bank:
            return [], {}
        full_feat = self._image_embedding(image_np)
        scores = self._score_bank(full_feat, self._context_bank)
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        labels = [
            _normalize_context_label(self.context_prompts.get(key, {}).get("label_zh", key))
            for key, _ in ranked[: max(1, int(top_k))]
        ]
        labels = _dedupe_labels(labels, limit=top_k)
        return labels, scores

    def _derive_cues(
        self,
        image_np: np.ndarray,
        mask_np: np.ndarray,
        topk_idx: Optional[Sequence[int]],
        patch_count: int,
    ) -> Tuple[List[str], List[str], Dict[str, float]]:
        stats = _image_stats(image_np, mask_np)
        geometry = _patch_geometry(topk_idx, patch_count, mask_np)

        scores = {
            "boundary": stats["edge_delta"] + 0.8 * geometry["topk_boundary_ratio"],
            "texture": stats["texture_delta"],
            "lighting": stats["gray_mean_delta"],
            "shadow": stats["gray_dark_ratio_delta"],
            "color": stats["color_delta"],
            "semantic": 0.7 * geometry["topk_dispersion"] + 0.3 * abs(geometry["topk_inside_ratio"] - 0.5),
        }

        # Keep explanation cue keys exactly aligned with the evidence top-3.
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        cue_keys = [key for key, _ in ranked[:3]]
        cue_labels = [self.cue_labels.get(key, key) for key in cue_keys]

        cue_scores = {
            key: _safe_float(scores.get(key, 0.0))
            for key in ["boundary", "texture", "lighting", "shadow", "color", "semantic"]
        }
        return cue_keys[:3], cue_labels[:3], {**stats, **geometry, **cue_scores}

    def describe(
        self,
        image_path: str,
        class_name: str,
        pred_mask: Optional[Any] = None,
        topk_idx: Optional[Sequence[int]] = None,
        patch_scores: Optional[Any] = None,
        noise_scores: Optional[Any] = None,
        pred_prob: Optional[float] = None,
        image_caption: Optional[str] = None,
        region_caption: Optional[str] = None,
    ) -> ExplanationResult:
        image_np = _load_rgb_image(image_path)
        mask_np = _mask_to_numpy(pred_mask)
        if mask_np.size == 0:
            mask_np = np.zeros(image_np.shape[:2], dtype=np.uint8)
        if mask_np.shape != image_np.shape[:2]:
            mask_np = cv2.resize(
                mask_np.astype(np.uint8),
                (image_np.shape[1], image_np.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
            mask_np = (mask_np > 0).astype(np.uint8)

        class_name = str(class_name).lower()
        evidence: Dict[str, Any] = {
            "image_path": image_path,
            "pred_prob": None if pred_prob is None else float(pred_prob),
            "mask_area_ratio": float(mask_np.mean()) if mask_np.size > 0 else 0.0,
            "component_count": int(_connected_components(mask_np)),
            "touches_border": bool(
                mask_np[:1, :].any()
                or mask_np[-1:, :].any()
                or mask_np[:, :1].any()
                or mask_np[:, -1:].any()
            ),
        }
        context_labels, context_scores = self._predict_context(image_np, top_k=3)
        context_text = _join_zh(context_labels, limit=3)
        caption_text = str(image_caption).strip() if image_caption else f"an image containing {context_text}"
        region_caption_text = str(region_caption).strip() if region_caption else None
        evidence.update(
            {
                "context_labels": context_labels,
                "context_scores": context_scores,
                "image_caption": caption_text,
                "region_caption": region_caption_text,
            }
        )
        raw_bbox = _crop_bbox(mask_np, pad_ratio=0.0)
        if raw_bbox is not None:
            x0, y0, x1, y1 = raw_bbox
            evidence.update(
                {
                    "mask_bbox_xyxy": [int(x0), int(y0), int(x1), int(y1)],
                    "mask_center_norm": [
                        float(((x0 + x1) / 2.0) / max(mask_np.shape[1], 1)),
                        float(((y0 + y1) / 2.0) / max(mask_np.shape[0], 1)),
                    ],
                }
            )
        else:
            evidence.update({"mask_bbox_xyxy": None, "mask_center_norm": None})

        if class_name in {"real", "negative", "authentic", "au"}:
            if self.style == "structured":
                explanation = self._render_structured_text(
                    class_name=class_name,
                    caption_text=caption_text,
                    region_caption_text=None,
                    region_subject=None,
                    region_label="real",
                    cue_keys=[],
                    evidence=evidence,
                )
            else:
                explanation = self.templates.get(
                    "real",
                    "这是一张“{caption}”的照片，未发现明显的篡改线索。",
                ).format(context=context_text, caption=caption_text)
            return ExplanationResult(
                class_name=class_name,
                region_key="real",
                region_label="real",
                cues=[],
                cue_keys=[],
                explanation=explanation,
                keywords=_dedupe_labels(context_labels + ["real"]),
                evidence=evidence,
            )

        if class_name in {"full_synthetic", "full", "synthetic"}:
            if self.style == "structured":
                explanation = self._render_structured_text(
                    class_name=class_name,
                    caption_text=caption_text,
                    region_caption_text=None,
                    region_subject=None,
                    region_label="full synthetic",
                    cue_keys=["full_synthetic"],
                    evidence=evidence,
                )
            else:
                explanation = self.templates.get(
                    "full_synthetic",
                    "这是一张“{caption}”的照片，该图像更像是全图生成结果，整体纹理和结构存在合成感。",
                ).format(context=context_text, caption=caption_text)
            return ExplanationResult(
                class_name=class_name,
                region_key="full_synthetic",
                region_label="full synthetic",
                cues=["full synthetic", "structure inconsistency", "texture synthesis"],
                cue_keys=["full_synthetic"],
                explanation=explanation,
                keywords=_dedupe_labels(context_labels + ["全图生成", "结构不一致", "纹理合成感"]),
                evidence=evidence,
            )

        region_key, region_label, region_scores = self._predict_region(
            image_np,
            mask_np,
            image_caption=caption_text,
            region_caption=region_caption_text,
        )
        position_label = _mask_position_label(mask_np)
        evidence["region_key"] = region_key
        evidence["region_label"] = region_label
        raw_bbox = _crop_bbox(mask_np, pad_ratio=0.0)
        if raw_bbox is not None:
            x0, y0, x1, y1 = raw_bbox
            bbox_xyxy = [int(x0), int(y0), int(x1), int(y1)]
            mask_center_norm = [
                float(((x0 + x1) / 2.0) / max(mask_np.shape[1], 1)),
                float(((y0 + y1) / 2.0) / max(mask_np.shape[0], 1)),
            ]
        else:
            bbox_xyxy = None
            mask_center_norm = None
        caption_subject = _caption_subject(caption_text, None) if image_caption else None
        region_caption_source = "blip_region" if region_caption_text else ""
        if not region_caption_text:
            if caption_subject:
                region_caption_text = caption_subject
                region_caption_source = "image_caption_subject"
            else:
                region_caption_text = region_label
                region_caption_source = "clip_region_label"
            evidence["region_caption"] = region_caption_text
        evidence["region_caption_source"] = region_caption_source
        region_subject = _caption_subject(region_caption_text, caption_text)
        region_subject = _compose_region_subject(
            region_key,
            region_subject or caption_subject,
            caption_text,
            region_caption_text,
        )
        grounded_region = _region_phrase(
            region_key,
            region_label,
            context_labels,
            position_label=position_label,
            image_caption=caption_text,
            region_caption=region_caption_text,
        )
        patch_array = None
        if patch_scores is not None:
            if torch.is_tensor(patch_scores):
                patch_array = patch_scores.detach().float().cpu().numpy()
            else:
                patch_array = np.asarray(patch_scores, dtype=np.float32)

        if topk_idx is None:
            topk_idx_seq = None
        elif torch.is_tensor(topk_idx):
            topk_idx_seq = [int(x) for x in topk_idx.detach().cpu().flatten().tolist()]
        else:
            topk_idx_seq = [int(x) for x in list(topk_idx)]

        if patch_array is not None and patch_array.ndim >= 1:
            patch_count = int(patch_array.shape[-1])
        else:
            patch_count = int(round(math.sqrt(max(len(topk_idx_seq or []), 1)))) ** 2

        cue_keys, cue_labels, cue_evidence = self._derive_cues(
            image_np=image_np,
            mask_np=mask_np,
            topk_idx=topk_idx_seq,
            patch_count=patch_count,
        )
        evidence.update(
            {
                "region_scores": region_scores,
                "region_phrase": grounded_region,
                "mask_position": position_label,
                "mask_bbox_xyxy": bbox_xyxy,
                "mask_center_norm": mask_center_norm,
                "region_subject": region_subject,
                "cue_scores": {
                    key: cue_evidence.get(key, 0.0)
                    for key in ["boundary", "texture", "lighting", "shadow", "color", "semantic"]
                },
            }
        )
        if patch_array is not None:
            evidence["patch_score_shape"] = list(patch_array.shape)
        if noise_scores is not None:
            if torch.is_tensor(noise_scores):
                noise_np = noise_scores.detach().float().cpu().numpy()
            else:
                noise_np = np.asarray(noise_scores, dtype=np.float32)
            evidence["noise_score_shape"] = list(noise_np.shape)

        template = self.templates.get(
            class_name,
            self.templates.get(
                "tampered",
                "The image is likely tampered in the {region} region. Main cues are {cue1}, {cue2}, and {cue3}.",
            ),
        )
        cue_details = [
            _cue_detail(key, label, grounded_region, seed=f"{image_path}|{key}|{region_subject or region_caption_text or caption_text}")
            for key, label in zip(cue_keys[:3], cue_labels[:3])
        ]
        if self.style == "structured":
            explanation = self._render_structured_text(
                class_name=class_name,
                caption_text=caption_text,
                region_caption_text=region_caption_text,
                region_subject=region_subject,
                region_label=region_label,
                cue_keys=cue_keys[:3],
                evidence=evidence,
            )
        else:
            explanation = template.format(
                context=context_text,
                caption=caption_text,
                region=region_label,
                region_phrase=grounded_region,
                area_pct=100.0 * evidence["mask_area_ratio"],
                cue1=cue_labels[0],
                cue2=cue_labels[1],
                cue3=cue_labels[2],
                cue_details=_join_details(cue_details),
            )
        keywords = _dedupe_labels(context_labels[:2] + [region_label] + cue_labels[:3])
        return ExplanationResult(
            class_name=class_name,
            region_key=region_key,
            region_label=region_label,
            cues=cue_labels[:3],
            cue_keys=cue_keys[:3],
            explanation=explanation,
            keywords=keywords,
            evidence={**evidence, "cue_details": cue_details},
        )
