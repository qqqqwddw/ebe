import glob
import os

import cv2
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPImageProcessor

from model.segment_anything.utils.transforms import ResizeLongestSide
from utils.perturbations import apply_image_perturbation, stable_seed


def _glob_images(directory):
    patterns = ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]
    files = []
    for pattern in patterns:
        files.extend(glob.glob(os.path.join(directory, pattern)))
    return sorted(files)


def _find_mask_path(mask_dir, base_name):
    name_candidates = [base_name]
    if base_name.endswith("_mask"):
        name_candidates.append(base_name[: -len("_mask")])
    else:
        name_candidates.append(f"{base_name}_mask")

    ext_candidates = [".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG"]
    for name in name_candidates:
        for ext in ext_candidates:
            mask_path = os.path.join(mask_dir, f"{name}{ext}")
            if os.path.exists(mask_path):
                return mask_path
    return None


def _balanced_limit(images, labels, max_samples):
    if not max_samples or max_samples <= 0 or len(images) <= max_samples:
        return images, labels
    by_class = {}
    for image_path, label in zip(images, labels):
        by_class.setdefault(int(label), []).append(image_path)
    classes = sorted(by_class)
    quota = max_samples // max(len(classes), 1)
    remainder = max_samples % max(len(classes), 1)
    limited_images = []
    limited_labels = []
    for offset, cls in enumerate(classes):
        take = quota + (1 if offset < remainder else 0)
        for image_path in by_class[cls][:take]:
            limited_images.append(image_path)
            limited_labels.append(cls)
    if len(limited_images) < max_samples:
        used = set(limited_images)
        for image_path, label in zip(images, labels):
            if image_path in used:
                continue
            limited_images.append(image_path)
            limited_labels.append(int(label))
            if len(limited_images) >= max_samples:
                break
    return limited_images, limited_labels


def collate_fn(batch):
    image_paths = []
    images = []
    images_clip = []
    masks_list = []
    label_list = []
    cls_labels = []
    resize_list = []
    inferences = []

    for (
        image_path,
        image,
        image_clip,
        mask,
        label,
        cls_label,
        resize,
        inference,
    ) in batch:
        image_paths.append(image_path)
        images.append(image)
        images_clip.append(image_clip)
        masks_list.append(mask.float())
        label_list.append(label)
        cls_labels.append(cls_label)
        resize_list.append(resize)
        inferences.append(inference)

    return {
        "image_paths": image_paths,
        "images": torch.stack(images, dim=0),
        "images_clip": torch.stack(images_clip, dim=0),
        "masks_list": masks_list,
        "label_list": label_list,
        "cls_labels": torch.tensor(cls_labels, dtype=torch.long),
        "resize_list": resize_list,
        "inference": inferences[0] if len(inferences) > 0 else False,
    }


class CustomDataset(torch.utils.data.Dataset):
    pixel_mean = torch.Tensor([123.675, 116.28, 103.53]).view(-1, 1, 1)
    pixel_std = torch.Tensor([58.395, 57.12, 57.375]).view(-1, 1, 1)
    ignore_label = 255

    def __init__(
        self,
        base_image_dir,
        vision_tower,
        split="train",
        image_size=1024,
        inference=False,
        max_samples=0,
        perturbation="none",
        jpeg_quality=75,
        blur_sigma=1.0,
        noise_sigma=5.0,
        resize_scale=0.5,
        noise_seed=0,
    ):
        self.base_image_dir = base_image_dir
        self.split = split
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

        split_dir = os.path.join(base_image_dir, split)
        required_dirs = ["real", "full_synthetic", "tampered"]
        for dir_name in required_dirs:
            dir_path = os.path.join(split_dir, dir_name)
            if not os.path.exists(dir_path):
                raise ValueError(f"Required directory {dir_path} does not exist.")

        real_images = _glob_images(os.path.join(split_dir, "real"))
        full_syn_images = _glob_images(os.path.join(split_dir, "full_synthetic"))
        tampered_images = _glob_images(os.path.join(split_dir, "tampered"))
        mask_dir = os.path.join(split_dir, "masks")
        self.mask_path_by_image = {}

        valid_tampered = []
        for img_path in tampered_images:
            base_name = os.path.splitext(os.path.basename(img_path))[0]
            mask_path = _find_mask_path(mask_dir, base_name)
            if mask_path is not None:
                valid_tampered.append(img_path)
                self.mask_path_by_image[img_path] = mask_path

        self.images = real_images + full_syn_images + valid_tampered
        self.cls_labels = (
            [0] * len(real_images)
            + [1] * len(full_syn_images)
            + [2] * len(valid_tampered)
        )
        self.images, self.cls_labels = _balanced_limit(self.images, self.cls_labels, int(max_samples))

        print(f"\nDataset statistics ({split}):")
        print(f"  real: {len(real_images)}")
        print(f"  full_synthetic: {len(full_syn_images)}")
        print(f"  tampered(valid): {len(valid_tampered)} / total {len(tampered_images)}")
        if max_samples and max_samples > 0:
            print(f"  limited total: {len(self.images)}")
        if self.perturbation not in {"", "none", "clean"}:
            print(f"  perturbation: {self.perturbation}")

    def __len__(self):
        return len(self.images)

    def preprocess(self, x):
        x = (x - self.pixel_mean) / self.pixel_std
        h, w = x.shape[-2:]
        padh = self.image_size - h
        padw = self.image_size - w
        x = F.pad(x, (0, padw, 0, padh))
        return x

    def __getitem__(self, idx):
        image_path = self.images[idx]
        image_name = os.path.basename(image_path)
        cls_label = self.cls_labels[idx]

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

        clip_output = self.clip_image_processor(
            images=Image.fromarray(image), return_tensors=None
        )
        image_clip = torch.tensor(clip_output["pixel_values"][0], dtype=torch.float32)

        image_resized = self.transform.apply_image(image)
        resize = image_resized.shape[:2]
        image_tensor = torch.tensor(image_resized, dtype=torch.float32).permute(2, 0, 1).contiguous()
        image_tensor = self.preprocess(image_tensor)

        mask = torch.zeros((1, resize[0], resize[1]), dtype=torch.float32)
        if cls_label == 2:
            mask_path = self.mask_path_by_image.get(image_path, None)
            if mask_path is not None and os.path.exists(mask_path):
                mask_img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                if mask_img is not None:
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
        )
