from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import numpy as np
from PIL import Image
from transformers import BlipForConditionalGeneration, BlipProcessor


class NullCaptioner:
    def generate(self, image_path: str) -> Optional[str]:
        return None

    def generate_region(
        self,
        image_path: str,
        pred_mask: Optional[Any],
        pad_ratio: float = 0.10,
    ) -> Optional[str]:
        return None


@dataclass
class BLIPCaptioner:
    model_name: str = "Salesforce/blip-image-captioning-base"
    device: str = "cpu"
    max_new_tokens: int = 24
    local_files_only: bool = False

    def __post_init__(self) -> None:
        if self.device == "auto":
            self.device_obj = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device_obj = torch.device(self.device)

        self.processor = BlipProcessor.from_pretrained(
            self.model_name,
            local_files_only=self.local_files_only,
        )
        dtype = torch.float16 if self.device_obj.type == "cuda" else torch.float32
        self.model = BlipForConditionalGeneration.from_pretrained(
            self.model_name,
            torch_dtype=dtype,
            local_files_only=self.local_files_only,
        ).to(self.device_obj)
        self.model.eval()
        self._cache: Dict[str, str] = {}

    def generate(self, image_path: str) -> Optional[str]:
        if image_path in self._cache:
            return self._cache[image_path]

        image = Image.open(image_path).convert("RGB")
        caption = self._generate_from_image(image, cache_key=image_path)
        return caption

    def generate_region(
        self,
        image_path: str,
        pred_mask: Optional[Any],
        pad_ratio: float = 0.20,
        min_crop_ratio: float = 0.20,
    ) -> Optional[str]:
        bbox = _mask_bbox(pred_mask)
        if bbox is None:
            return None
        image = Image.open(image_path).convert("RGB")
        img_w, img_h = image.size
        x0, y0, x1, y1, mask_w, mask_h = bbox
        x0 = int(round(x0 / max(mask_w, 1) * img_w))
        x1 = int(round(x1 / max(mask_w, 1) * img_w))
        y0 = int(round(y0 / max(mask_h, 1) * img_h))
        y1 = int(round(y1 / max(mask_h, 1) * img_h))
        touches_border = x0 <= 1 or y0 <= 1 or x1 >= img_w - 1 or y1 >= img_h - 1
        effective_pad_ratio = pad_ratio * (2.0 if touches_border else 1.0)
        pad_x = max(2, int((x1 - x0) * effective_pad_ratio))
        pad_y = max(2, int((y1 - y0) * effective_pad_ratio))
        x0 = max(0, x0 - pad_x)
        y0 = max(0, y0 - pad_y)
        x1 = min(img_w, x1 + pad_x)
        y1 = min(img_h, y1 + pad_y)
        min_w = min(img_w, max(64, int(round(img_w * min_crop_ratio))))
        min_h = min(img_h, max(64, int(round(img_h * min_crop_ratio))))
        if (x1 - x0) < min_w:
            cx = (x0 + x1) // 2
            half = min_w // 2
            x0 = max(0, cx - half)
            x1 = min(img_w, x0 + min_w)
            x0 = max(0, x1 - min_w)
        if (y1 - y0) < min_h:
            cy = (y0 + y1) // 2
            half = min_h // 2
            y0 = max(0, cy - half)
            y1 = min(img_h, y0 + min_h)
            y0 = max(0, y1 - min_h)
        if x1 <= x0 or y1 <= y0:
            return None
        cache_key = f"{image_path}::{x0},{y0},{x1},{y1}"
        if cache_key in self._cache:
            return self._cache[cache_key]
        crop = image.crop((x0, y0, x1, y1))
        return self._generate_from_image(crop, cache_key=cache_key)

    def _generate_from_image(self, image: Image.Image, cache_key: str) -> Optional[str]:
        processed = self.processor(images=image, return_tensors=None)
        pixel_array = np.asarray(processed["pixel_values"], dtype=np.float32)
        if pixel_array.ndim == 3:
            pixel_array = pixel_array[None, ...]
        try:
            pixel_values = torch.from_numpy(pixel_array)
        except Exception:
            # Some server environments have a broken torch/numpy bridge after bf16 workloads.
            pixel_values = torch.tensor(pixel_array.astype(float).tolist(), dtype=torch.float32)
        model_dtype = next(self.model.parameters()).dtype
        inputs = {"pixel_values": pixel_values.to(device=self.device_obj, dtype=model_dtype)}
        with torch.no_grad():
            output_ids = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        caption = self.processor.decode(output_ids[0], skip_special_tokens=True).strip()
        caption = caption.rstrip(" .")
        self._cache[cache_key] = caption
        return caption


def build_captioner(
    enable_caption: bool,
    caption_model: str = "Salesforce/blip-image-captioning-base",
    caption_device: str = "cpu",
    caption_max_new_tokens: int = 24,
    caption_local_files_only: bool = False,
):
    if not enable_caption:
        return NullCaptioner()
    return BLIPCaptioner(
        model_name=caption_model,
        device=caption_device,
        max_new_tokens=caption_max_new_tokens,
        local_files_only=caption_local_files_only,
    )


def _mask_bbox(mask: Optional[Any]) -> Optional[Tuple[int, int, int, int, int, int]]:
    if mask is None:
        return None
    if torch.is_tensor(mask):
        mask_t = mask.detach().float().cpu().squeeze()
        if mask_t.ndim != 2:
            return None
        mask_bin = mask_t > 0
        ys, xs = torch.where(mask_bin)
        if xs.numel() == 0 or ys.numel() == 0:
            return None
        h, w = int(mask_t.shape[0]), int(mask_t.shape[1])
        return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1, w, h

    mask_np = np.asarray(mask).squeeze()
    if mask_np.ndim != 2:
        return None
    mask_bin = mask_np > 0
    ys, xs = np.where(mask_bin)
    if len(xs) == 0 or len(ys) == 0:
        return None
    h, w = mask_np.shape
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1, int(w), int(h)
