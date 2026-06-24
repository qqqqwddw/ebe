import json
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import torch
import torch.nn.functional as F
from transformers import CLIPImageProcessor

from model.segment_anything.utils.transforms import ResizeLongestSide
from utils.perturbations import apply_image_perturbation, stable_seed


GAN_METHODS = {"lama", "mat"}
DIFFUSION_METHODS = {"sdxl", "brushnet", "powerpaint"}


def collate_fn(batch):
    image_paths = []
    images = []
    images_clip = []
    masks_list = []
    label_list = []
    cls_labels = []
    resize_list = []
    inferences = []
    metadata = []

    for (
        image_path,
        image,
        image_clip,
        mask,
        label,
        cls_label,
        resize,
        inference,
        meta,
    ) in batch:
        image_paths.append(image_path)
        images.append(image)
        images_clip.append(image_clip)
        masks_list.append(mask.float())
        label_list.append(label)
        cls_labels.append(cls_label)
        resize_list.append(resize)
        inferences.append(inference)
        metadata.append(meta)

    return {
        "image_paths": image_paths,
        "images": torch.stack(images, dim=0),
        "images_clip": torch.stack(images_clip, dim=0),
        "masks_list": masks_list,
        "label_list": label_list,
        "cls_labels": torch.tensor(cls_labels, dtype=torch.long),
        "resize_list": resize_list,
        "inference": inferences[0] if len(inferences) > 0 else False,
        "metadata": metadata,
    }


def _as_list(value: Optional[Sequence[str]]) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return list(value)


def _load_records(json_path: str) -> List[Any]:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("data", "samples", "annotations", "images", "train", "val", "validation"):
            value = data.get(key)
            if isinstance(value, list):
                return value
        if all(isinstance(value, list) for value in data.values()):
            records = []
            for value in data.values():
                records.extend(value)
            return records
    raise ValueError(f"Unsupported BR-Gen JSON format: {json_path}")


def _is_path_like(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    lower = value.lower()
    return lower.endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))


def _is_real_label(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"negative", "real", "authentic", "au", "0"}
    if isinstance(value, (int, float)):
        return int(value) == 0
    return False


def _clean_path(path: str) -> str:
    path = str(path).strip().strip("\"'")
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path


def _candidate_paths(root_dir: str, raw_path: str) -> List[str]:
    path = _clean_path(raw_path)
    candidates = []

    if os.path.isabs(path):
        candidates.append(path)

    prefixes = [
        "/data/clp/BR-Gen/",
        "/data/clp/BR-Gen/BR-Gen/",
    ]
    rel = path
    for prefix in prefixes:
        if path.startswith(prefix):
            rel = path[len(prefix) :]
            break
    if rel.startswith("BR-Gen/BR-Gen/"):
        candidates.append(os.path.join(root_dir, rel))
        rel = rel[len("BR-Gen/BR-Gen/") :]
    elif rel.startswith("BR-Gen/"):
        stripped = rel[len("BR-Gen/") :]
        if stripped.startswith("RealImage_Img/"):
            rel_real = stripped[len("RealImage_Img/") :]
            candidates.append(os.path.join(root_dir, "BR-Gen-RealImg", "RealImage_Img", rel_real))
        elif stripped.startswith(("Forged/", "Mask/", "RealImage/")):
            candidates.append(os.path.join(root_dir, "BR-Gen", "BR-Gen", stripped))
        candidates.append(os.path.join(root_dir, rel))
        rel = stripped

    if rel.startswith("RealImage_Img/"):
        candidates.append(os.path.join(root_dir, "BR-Gen-RealImg", "RealImage_Img", rel[len("RealImage_Img/") :]))
    if rel.startswith(("Forged/", "Mask/", "RealImage/")):
        candidates.append(os.path.join(root_dir, "BR-Gen", "BR-Gen", rel))
    candidates.append(os.path.join(root_dir, rel))

    deduped = []
    seen = set()
    for candidate in candidates:
        candidate = os.path.normpath(candidate)
        if candidate not in seen:
            deduped.append(candidate)
            seen.add(candidate)
    return deduped


def resolve_brgen_path(root_dir: str, raw_path: str, must_exist: bool = True) -> str:
    candidates = _candidate_paths(root_dir, raw_path)
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    if must_exist:
        preview = "\n  ".join(candidates[:6])
        raise FileNotFoundError(f"Cannot resolve BR-Gen path {raw_path!r}. Tried:\n  {preview}")
    return candidates[0]


def _parse_record(record: Any) -> Tuple[str, Optional[str], int]:
    if isinstance(record, dict):
        image_path = (
            record.get("image")
            or record.get("image_path")
            or record.get("img")
            or record.get("img_path")
            or record.get("path")
        )
        mask_path = record.get("mask") or record.get("mask_path") or record.get("gt") or record.get("gt_path")
        label = record.get("label") or record.get("class") or record.get("target")
        if image_path is None:
            raise ValueError(f"BR-Gen record misses image path: {record}")
        cls_label = 0 if _is_real_label(label) and mask_path is None else 1
        return str(image_path), str(mask_path) if mask_path else None, cls_label

    if isinstance(record, (list, tuple)):
        values = list(record)
        if len(values) < 2:
            raise ValueError(f"BR-Gen record must have at least 2 fields: {record}")
        if _is_real_label(values[1]) and not _is_path_like(values[1]):
            return str(values[0]), None, 0
        if _is_path_like(values[0]) and _is_path_like(values[1]):
            return str(values[0]), str(values[1]), 1
        if len(values) >= 3 and _is_path_like(values[1]) and _is_path_like(values[2]):
            return str(values[1]), str(values[2]), 1
        if len(values) >= 3 and _is_path_like(values[0]) and _is_path_like(values[1]):
            cls_label = 0 if _is_real_label(values[2]) else 1
            return str(values[0]), str(values[1]) if cls_label == 1 else None, cls_label

    raise ValueError(f"Unsupported BR-Gen record: {record}")


def _metadata_from_path(image_path: str, cls_label: int) -> Dict[str, Any]:
    normalized = image_path.replace("\\", "/")
    parts = normalized.split("/")
    method = "real"
    mask_type = "real"
    source = "unknown"

    if cls_label == 1 and "Forged" in parts:
        idx = parts.index("Forged")
        if idx + 1 < len(parts):
            method = parts[idx + 1]
        if idx + 2 < len(parts):
            mask_type = parts[idx + 2]
        if idx + 3 < len(parts):
            source = parts[idx + 3]
    else:
        for candidate in ("COCO", "ImageNet", "Places"):
            if candidate in parts:
                source = candidate
                break

    method_lower = method.lower()
    if method_lower in GAN_METHODS:
        generation_type = "gan"
    elif method_lower in DIFFUSION_METHODS:
        generation_type = "diffusion"
    else:
        generation_type = "real"

    return {
        "is_real": cls_label == 0,
        "method": method,
        "generation_type": generation_type,
        "mask_type": mask_type.lower(),
        "source": source,
    }


def _balanced_limit(samples: List[Dict[str, Any]], max_samples: int) -> List[Dict[str, Any]]:
    if not max_samples or max_samples <= 0 or len(samples) <= max_samples:
        return samples

    by_class: Dict[int, List[Dict[str, Any]]] = {}
    for sample in samples:
        by_class.setdefault(int(sample["cls_label"]), []).append(sample)

    classes = sorted(by_class)
    base_quota = max_samples // max(len(classes), 1)
    remainder = max_samples % max(len(classes), 1)

    limited = []
    for offset, cls in enumerate(classes):
        quota = base_quota + (1 if offset < remainder else 0)
        limited.extend(by_class[cls][:quota])

    if len(limited) < max_samples:
        used_ids = {id(sample) for sample in limited}
        for sample in samples:
            if id(sample) not in used_ids:
                limited.append(sample)
                if len(limited) >= max_samples:
                    break
    return limited


class BRGenDataset(torch.utils.data.Dataset):
    pixel_mean = torch.Tensor([123.675, 116.28, 103.53]).view(-1, 1, 1)
    pixel_std = torch.Tensor([58.395, 57.12, 57.375]).view(-1, 1, 1)
    ignore_label = 255

    def __init__(
        self,
        root_dir: str,
        json_files: Iterable[str],
        vision_tower: str,
        image_size: int = 1024,
        inference: bool = False,
        max_samples: int = 0,
        validate_paths: bool = True,
        perturbation: str = "none",
        jpeg_quality: int = 75,
        blur_sigma: float = 1.0,
        noise_sigma: float = 5.0,
        resize_scale: float = 0.5,
        noise_seed: int = 0,
    ):
        self.root_dir = root_dir
        self.json_files = [os.path.abspath(path) for path in _as_list(json_files)]
        self.image_size = image_size
        self.inference = inference
        self.perturbation = perturbation
        self.jpeg_quality = jpeg_quality
        self.blur_sigma = blur_sigma
        self.noise_sigma = noise_sigma
        self.resize_scale = resize_scale
        self.noise_seed = noise_seed
        self.transform = ResizeLongestSide(image_size)
        self.clip_image_processor = CLIPImageProcessor.from_pretrained(vision_tower)

        samples = []
        for json_path in self.json_files:
            records = _load_records(json_path)
            for record in records:
                raw_image_path, raw_mask_path, cls_label = _parse_record(record)
                image_path = resolve_brgen_path(root_dir, raw_image_path, must_exist=validate_paths)
                mask_path = None
                if cls_label == 1:
                    if raw_mask_path is None:
                        raise ValueError(f"Forged BR-Gen record misses mask path: {record}")
                    mask_path = resolve_brgen_path(root_dir, raw_mask_path, must_exist=validate_paths)
                meta = _metadata_from_path(image_path, cls_label)
                meta["json_file"] = os.path.basename(json_path)
                samples.append(
                    {
                        "image_path": image_path,
                        "mask_path": mask_path,
                        "cls_label": cls_label,
                        "metadata": meta,
                    }
                )

        samples = _balanced_limit(samples, int(max_samples))

        self.samples = samples
        self.images = [sample["image_path"] for sample in samples]
        self.cls_labels = [sample["cls_label"] for sample in samples]

        num_real = sum(1 for label in self.cls_labels if label == 0)
        num_forged = sum(1 for label in self.cls_labels if label == 1)
        print("\nBR-Gen dataset statistics:")
        print(f"  json_files: {', '.join(os.path.basename(path) for path in self.json_files)}")
        print(f"  real: {num_real}")
        print(f"  forged: {num_forged}")
        print(f"  total: {len(self.samples)}")
        if self.perturbation not in {"", "none", "clean"}:
            print(f"  perturbation: {self.perturbation}")

    def __len__(self):
        return len(self.samples)

    def preprocess(self, x):
        x = (x - self.pixel_mean) / self.pixel_std
        h, w = x.shape[-2:]
        padh = self.image_size - h
        padw = self.image_size - w
        x = F.pad(x, (0, padw, 0, padh))
        return x

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image_path = sample["image_path"]
        cls_label = sample["cls_label"]

        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Failed to read image: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = apply_image_perturbation(
            image,
            perturbation=self.perturbation,
            jpeg_quality=self.jpeg_quality,
            blur_sigma=self.blur_sigma,
            noise_sigma=self.noise_sigma,
            resize_scale=self.resize_scale,
            seed=stable_seed(image_path, self.noise_seed),
        )

        clip_output = self.clip_image_processor.preprocess(image, return_tensors=None)
        image_clip = torch.tensor(clip_output["pixel_values"][0], dtype=torch.float32)

        image_resized = self.transform.apply_image(image)
        resize = image_resized.shape[:2]
        image_tensor = torch.tensor(image_resized, dtype=torch.float32).permute(2, 0, 1).contiguous()
        image_tensor = self.preprocess(image_tensor)

        mask = torch.zeros((1, resize[0], resize[1]), dtype=torch.float32)
        if cls_label == 1:
            mask_img = cv2.imread(sample["mask_path"], cv2.IMREAD_GRAYSCALE)
            if mask_img is None:
                raise ValueError(f"Failed to read mask: {sample['mask_path']}")
            mask_img = self.transform.apply_image(mask_img)
            mask_img = (mask_img > 0).astype("float32")
            mask = torch.tensor(mask_img, dtype=torch.float32).unsqueeze(0)

        label = torch.ones(mask.shape[1], mask.shape[2]) * self.ignore_label

        return (
            image_path,
            image_tensor,
            image_clip,
            mask,
            label,
            cls_label,
            resize,
            self.inference,
            sample["metadata"],
        )
