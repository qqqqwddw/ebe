import hashlib
from typing import Optional

import cv2
import numpy as np


def stable_seed(value: Optional[str], base_seed: int = 0) -> int:
    if not value:
        return int(base_seed)
    digest = hashlib.sha1(str(value).encode("utf-8")).hexdigest()
    return (int(digest[:8], 16) + int(base_seed)) % (2**32)


def apply_image_perturbation(
    image_rgb: np.ndarray,
    perturbation: str = "none",
    jpeg_quality: int = 75,
    blur_sigma: float = 1.0,
    noise_sigma: float = 5.0,
    resize_scale: float = 0.5,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Apply deterministic test-time corruptions for robustness evaluation."""
    perturbation = (perturbation or "none").strip().lower()
    if perturbation in {"", "none", "clean"}:
        return image_rgb

    image = np.asarray(image_rgb)
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)

    if perturbation == "jpeg":
        quality = int(np.clip(jpeg_quality, 1, 100))
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        ok, encoded = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            return image
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)

    if perturbation == "blur":
        sigma = max(float(blur_sigma), 0.0)
        if sigma <= 0:
            return image
        ksize = max(3, int(round(sigma * 6)) | 1)
        return cv2.GaussianBlur(image, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)

    if perturbation == "noise":
        sigma = max(float(noise_sigma), 0.0)
        if sigma <= 0:
            return image
        rng = np.random.default_rng(seed)
        noise = rng.normal(0.0, sigma, size=image.shape).astype(np.float32)
        return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    if perturbation == "resize":
        scale = float(resize_scale)
        if scale <= 0 or abs(scale - 1.0) < 1e-6:
            return image
        h, w = image.shape[:2]
        small_w = max(1, int(round(w * scale)))
        small_h = max(1, int(round(h * scale)))
        down = cv2.resize(image, (small_w, small_h), interpolation=cv2.INTER_AREA)
        return cv2.resize(down, (w, h), interpolation=cv2.INTER_LINEAR)

    raise ValueError(
        f"Unsupported perturbation={perturbation!r}. "
        "Use one of: none, jpeg, blur, noise, resize."
    )
