import itertools
import inspect
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, CLIPModel

from .segment_anything import build_sam_vit_h


def dice_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    num_masks: float,
    scale: float = 1000.0,
    eps: float = 1e-6,
):
    inputs = inputs.sigmoid()
    inputs = inputs.flatten(1, 2)
    targets = targets.flatten(1, 2)
    numerator = 2 * (inputs / scale * targets).sum(-1)
    denominator = (inputs / scale).sum(-1) + (targets / scale).sum(-1)
    loss = 1 - (numerator + eps) / (denominator + eps)
    loss = loss.sum() / (num_masks + 1e-8)
    return loss


def sigmoid_ce_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    num_masks: float,
):
    loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    loss = loss.flatten(1, 2).mean(1).sum() / (num_masks + 1e-8)
    return loss


def focal_tversky_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    num_masks: float,
    alpha: float = 0.7,
    beta: float = 0.3,
    gamma: float = 0.75,
    eps: float = 1e-6,
):
    probs = inputs.sigmoid().flatten(1, 2)
    targets = targets.flatten(1, 2).float()
    true_pos = (probs * targets).sum(-1)
    false_pos = (probs * (1.0 - targets)).sum(-1)
    false_neg = ((1.0 - probs) * targets).sum(-1)
    tversky = (true_pos + eps) / (true_pos + alpha * false_pos + beta * false_neg + eps)
    loss = torch.pow(1.0 - tversky, gamma).sum() / (num_masks + 1e-8)
    return loss


def _soft_boundary(mask: torch.Tensor, kernel_size: int = 3):
    kernel_size = int(max(3, kernel_size))
    if kernel_size % 2 == 0:
        kernel_size += 1
    pad = kernel_size // 2
    original_dim = mask.dim()
    if original_dim == 2:
        mask = mask.unsqueeze(0).unsqueeze(0)
    elif original_dim == 3:
        mask = mask.unsqueeze(1)
    dilated = F.max_pool2d(mask, kernel_size=kernel_size, stride=1, padding=pad)
    eroded = 1.0 - F.max_pool2d(1.0 - mask, kernel_size=kernel_size, stride=1, padding=pad)
    boundary = (dilated - eroded).clamp(min=0.0, max=1.0)
    if original_dim == 2:
        return boundary.squeeze(0).squeeze(0)
    if original_dim == 3:
        return boundary.squeeze(1)
    return boundary


def boundary_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    num_masks: float,
    kernel_size: int = 3,
    eps: float = 1e-6,
):
    pred_boundary = _soft_boundary(inputs.sigmoid(), kernel_size=kernel_size)
    target_boundary = _soft_boundary(targets.float(), kernel_size=kernel_size)
    pred_flat = pred_boundary.flatten(1)
    target_flat = target_boundary.flatten(1)
    numerator = 2.0 * (pred_flat * target_flat).sum(-1)
    denominator = pred_flat.sum(-1) + target_flat.sum(-1)
    loss = 1.0 - (numerator + eps) / (denominator + eps)
    return loss.sum() / (num_masks + 1e-8)


class SVDResidualLinear(nn.Module):
    """Linear layer with fixed principal component weight + trainable low-rank residual."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        residual_rank: int,
        bias: bool = True,
        init_weight: Optional[torch.Tensor] = None,
        init_bias: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.weight_main = nn.Parameter(
            torch.zeros(out_features, in_features),
            requires_grad=False,
        )
        if init_weight is not None:
            self.weight_main.data.copy_(init_weight)
        else:
            nn.init.kaiming_uniform_(self.weight_main, a=math.sqrt(5))

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
            if init_bias is not None:
                self.bias.data.copy_(init_bias)
        else:
            self.register_parameter("bias", None)

        self.S_residual: Optional[nn.Parameter] = None
        self.U_residual: Optional[nn.Parameter] = None
        self.V_residual: Optional[nn.Parameter] = None

        if init_weight is not None:
            self._init_from_svd(init_weight, residual_rank)

    def _init_from_svd(self, weight: torch.Tensor, residual_rank: int):
        U, S, Vh = torch.linalg.svd(weight, full_matrices=False)
        full_rank = int(S.shape[0])
        if full_rank <= 1:
            return
        residual_rank = max(1, min(int(residual_rank), full_rank - 1))
        keep_rank = full_rank - residual_rank

        U_main = U[:, :keep_rank]
        S_main = S[:keep_rank]
        Vh_main = Vh[:keep_rank, :]
        weight_main = U_main @ torch.diag(S_main) @ Vh_main
        self.weight_main.data.copy_(weight_main.contiguous())

        U_residual = U[:, keep_rank:]
        S_residual = S[keep_rank:]
        Vh_residual = Vh[keep_rank:, :]

        self.U_residual = nn.Parameter(U_residual.clone().contiguous())
        self.S_residual = nn.Parameter(S_residual.clone().contiguous())
        self.V_residual = nn.Parameter(Vh_residual.clone().contiguous())

    def forward(self, x: torch.Tensor):
        weight = self.weight_main
        if (
            self.S_residual is not None
            and self.U_residual is not None
            and self.V_residual is not None
            and self.S_residual.numel() > 0
        ):
            # (U * S) @ V is faster/more stable than U @ diag(S) @ V for small residual rank.
            residual_weight = (self.U_residual * self.S_residual.unsqueeze(0)) @ self.V_residual
            weight = weight + residual_weight
        return F.linear(x, weight, self.bias)


class LoRALinear(nn.Module):
    """Frozen linear layer with a trainable low-rank LoRA update."""

    def __init__(
        self,
        base: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError("LoRALinear can only wrap nn.Linear modules.")
        rank = int(rank)
        if rank <= 0:
            raise ValueError("LoRA rank must be positive.")

        self.base = base
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = rank
        self.scaling = float(alpha) / float(rank)
        self.dropout = nn.Dropout(float(dropout)) if dropout > 0 else nn.Identity()

        for param in self.base.parameters():
            param.requires_grad = False

        self.lora_A = nn.Parameter(torch.empty(rank, self.in_features))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x: torch.Tensor):
        base_out = self.base(x)
        lora_out = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B)
        return base_out + lora_out * self.scaling


def replace_with_svd_residual(module: nn.Module, residual_rank: int):
    if not isinstance(module, nn.Linear):
        return module
    return SVDResidualLinear(
        in_features=module.in_features,
        out_features=module.out_features,
        residual_rank=residual_rank,
        bias=module.bias is not None,
        init_weight=module.weight.data.clone(),
        init_bias=(module.bias.data.clone() if module.bias is not None else None),
    )


def replace_with_lora(module: nn.Module, rank: int, alpha: float, dropout: float):
    if isinstance(module, LoRALinear):
        return module
    return LoRALinear(module, rank=rank, alpha=alpha, dropout=dropout)


def apply_svd_residual_to_self_attn(
    vision_model: nn.Module,
    residual_rank: int,
    target_modules: List[str],
):
    if not hasattr(vision_model, "encoder") or not hasattr(vision_model.encoder, "layers"):
        raise ValueError("Unsupported vision_model structure for SVD residual adaptation.")

    for layer in vision_model.encoder.layers:
        if not hasattr(layer, "self_attn"):
            continue
        self_attn = layer.self_attn
        for target in target_modules:
            if hasattr(self_attn, target):
                linear_module = getattr(self_attn, target)
                setattr(self_attn, target, replace_with_svd_residual(linear_module, residual_rank))

    # Freeze all vision params, then unfreeze only residual factors.
    for _, param in vision_model.named_parameters():
        param.requires_grad = False
    for name, param in vision_model.named_parameters():
        if any(key in name for key in ["S_residual", "U_residual", "V_residual"]):
            param.requires_grad = True
    for _, param in vision_model.named_parameters():
        if not param.data.is_contiguous():
            param.data = param.data.contiguous()

    return vision_model


def apply_lora_to_clip_text(
    clip_model: nn.Module,
    rank: int,
    alpha: float,
    dropout: float,
    target_modules: List[str],
    train_projection: bool = True,
):
    """Freeze CLIP text weights and train only LoRA adapters on selected text layers."""

    if not hasattr(clip_model, "text_model"):
        raise ValueError("clip_model does not contain a text_model.")
    text_model = clip_model.text_model

    for param in text_model.parameters():
        param.requires_grad = False
    if hasattr(clip_model, "text_projection"):
        for param in clip_model.text_projection.parameters():
            param.requires_grad = False

    if not hasattr(text_model, "encoder") or not hasattr(text_model.encoder, "layers"):
        raise ValueError("Unsupported text_model structure for LoRA adaptation.")

    normalized_targets = [item.strip() for item in target_modules if item.strip()]
    for layer in text_model.encoder.layers:
        if not hasattr(layer, "self_attn"):
            continue
        self_attn = layer.self_attn
        for target in normalized_targets:
            if hasattr(self_attn, target):
                linear_module = getattr(self_attn, target)
                setattr(
                    self_attn,
                    target,
                    replace_with_lora(linear_module, rank=rank, alpha=alpha, dropout=dropout),
                )

    if train_projection and hasattr(clip_model, "text_projection"):
        clip_model.text_projection = replace_with_lora(
            clip_model.text_projection,
            rank=rank,
            alpha=alpha,
            dropout=dropout,
        )

    for name, param in clip_model.named_parameters():
        if "text_model" in name or "text_projection" in name:
            param.requires_grad = "lora_A" in name or "lora_B" in name

    return clip_model


def _norm_groups(num_channels: int, max_groups: int = 8):
    for groups in range(min(max_groups, num_channels), 0, -1):
        if num_channels % groups == 0:
            return groups
    return 1


class HighPassNoisePrior(nn.Module):
    """Lightweight DnCNN-style high-pass prior for suspicious local artifacts."""

    def __init__(self, hidden_dim: int = 32, max_size: int = 0):
        super().__init__()
        hidden_dim = int(max(8, hidden_dim))
        self.max_size = int(max(0, max_size))
        self.encoder = nn.Sequential(
            nn.Conv2d(3, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=_norm_groups(hidden_dim), num_channels=hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=_norm_groups(hidden_dim), num_channels=hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=_norm_groups(hidden_dim), num_channels=hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.score_head = nn.Conv2d(hidden_dim, 1, kernel_size=1)

    def forward(self, images: torch.Tensor, grid_h: int, grid_w: int):
        # A fixed high-pass residual keeps the branch focused on local artifacts instead of semantics.
        x = images.float()
        if self.max_size > 0 and max(x.shape[-2:]) > self.max_size:
            x = F.interpolate(x, size=(self.max_size, self.max_size), mode="bilinear", align_corners=False)
        blur = F.avg_pool2d(x, kernel_size=5, stride=1, padding=2)
        residual = x - blur
        features = self.encoder(residual.to(dtype=images.dtype))
        dense_scores = self.score_head(features)
        patch_scores = F.adaptive_avg_pool2d(dense_scores.float(), (grid_h, grid_w)).flatten(1)
        return patch_scores.to(dtype=images.dtype), dense_scores


class DirectMaskDecoder(nn.Module):
    """Direct dense mask head over frozen SAM image embeddings plus CLIP/noise priors."""

    def __init__(self, hidden_dim: int = 128, use_patch_scores: bool = True, use_noise_prior: bool = True):
        super().__init__()
        hidden_dim = int(max(16, hidden_dim))
        in_channels = 256
        if use_patch_scores:
            in_channels += 1
        if use_noise_prior:
            in_channels += 1
        self.use_patch_scores = use_patch_scores
        self.use_noise_prior = use_noise_prior
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=_norm_groups(hidden_dim), num_channels=hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=_norm_groups(hidden_dim), num_channels=hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim // 2, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=_norm_groups(hidden_dim // 2), num_channels=hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim // 2, 1, kernel_size=1),
        )

    def forward(
        self,
        image_embeddings: torch.Tensor,
        patch_scores: Optional[torch.Tensor],
        noise_scores: Optional[torch.Tensor],
        grid_h: int,
        grid_w: int,
    ):
        inputs = [image_embeddings]
        target_hw = image_embeddings.shape[-2:]
        if self.use_patch_scores:
            if patch_scores is None:
                raise ValueError("patch_scores are required by DirectMaskDecoder.")
            patch_grid = patch_scores.float().view(patch_scores.shape[0], 1, grid_h, grid_w)
            patch_grid = F.interpolate(patch_grid, size=target_hw, mode="bilinear", align_corners=False)
            inputs.append(patch_grid.to(dtype=image_embeddings.dtype))
        if self.use_noise_prior:
            if noise_scores is None:
                noise_grid = torch.zeros(
                    image_embeddings.shape[0],
                    1,
                    grid_h,
                    grid_w,
                    device=image_embeddings.device,
                    dtype=torch.float32,
                )
            elif noise_scores.dim() == 4:
                noise_grid = noise_scores.float()
            elif noise_scores.dim() == 2:
                noise_grid = noise_scores.float().view(noise_scores.shape[0], 1, grid_h, grid_w)
            else:
                raise ValueError(f"Unsupported noise_scores shape: {tuple(noise_scores.shape)}")
            noise_grid = F.interpolate(noise_grid, size=target_hw, mode="bilinear", align_corners=False)
            inputs.append(noise_grid.to(dtype=image_embeddings.dtype))
        return self.net(torch.cat(inputs, dim=1))


class DirectMaskDecoderV2(nn.Module):
    """ASPP-style direct mask decoder for stronger localization than the plain head."""

    def __init__(self, hidden_dim: int = 128, use_patch_scores: bool = True, use_noise_prior: bool = True):
        super().__init__()
        hidden_dim = int(max(32, hidden_dim))
        in_channels = 256
        if use_patch_scores:
            in_channels += 1
        if use_noise_prior:
            in_channels += 1
        self.use_patch_scores = use_patch_scores
        self.use_noise_prior = use_noise_prior
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups=_norm_groups(hidden_dim), num_channels=hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(
                        hidden_dim,
                        hidden_dim,
                        kernel_size=3,
                        padding=dilation,
                        dilation=dilation,
                        bias=False,
                    ),
                    nn.GroupNorm(num_groups=_norm_groups(hidden_dim), num_channels=hidden_dim),
                    nn.ReLU(inplace=True),
                )
                for dilation in [1, 2, 4, 8]
            ]
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(hidden_dim * 4, hidden_dim, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups=_norm_groups(hidden_dim), num_channels=hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim // 2, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=_norm_groups(hidden_dim // 2), num_channels=hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim // 2, 1, kernel_size=1),
        )

    def forward(
        self,
        image_embeddings: torch.Tensor,
        patch_scores: Optional[torch.Tensor],
        noise_scores: Optional[torch.Tensor],
        grid_h: int,
        grid_w: int,
    ):
        inputs = [image_embeddings]
        target_hw = image_embeddings.shape[-2:]
        if self.use_patch_scores:
            if patch_scores is None:
                raise ValueError("patch_scores are required by DirectMaskDecoderV2.")
            patch_grid = patch_scores.float().view(patch_scores.shape[0], 1, grid_h, grid_w)
            patch_grid = F.interpolate(patch_grid, size=target_hw, mode="bilinear", align_corners=False)
            inputs.append(patch_grid.to(dtype=image_embeddings.dtype))
        if self.use_noise_prior:
            if noise_scores is None:
                noise_grid = torch.zeros(
                    image_embeddings.shape[0],
                    1,
                    grid_h,
                    grid_w,
                    device=image_embeddings.device,
                    dtype=torch.float32,
                )
            elif noise_scores.dim() == 4:
                noise_grid = noise_scores.float()
            elif noise_scores.dim() == 2:
                noise_grid = noise_scores.float().view(noise_scores.shape[0], 1, grid_h, grid_w)
            else:
                raise ValueError(f"Unsupported noise_scores shape: {tuple(noise_scores.shape)}")
            noise_grid = F.interpolate(noise_grid, size=target_hw, mode="bilinear", align_corners=False)
            inputs.append(noise_grid.to(dtype=image_embeddings.dtype))
        x = self.stem(torch.cat(inputs, dim=1))
        x = torch.cat([branch(x) for branch in self.branches], dim=1)
        return self.fuse(x)


class SIDAClipForensics(nn.Module):
    def __init__(
        self,
        clip_model_name: str,
        vision_pretrained: str,
        prompt_config: Dict[str, Dict[str, List[str]]],
        out_dim: int = 256,
        cls_loss_weight: float = 1.0,
        mask_loss_weight: float = 1.0,
        bce_loss_weight: float = 1.0,
        dice_loss_weight: float = 1.0,
        train_mask_decoder: bool = True,
        use_gt_cls_for_seg_train: bool = True,
        topk_ratio: float = 0.1,
        local_fusion_weight: float = 1.0,
        local_loss_weight: float = 1.0,
        local_image_loss_weight: float = 1.0,
        local_patch_loss_weight: float = 1.0,
        local_reg_loss_weight: float = 0.05,
        patch_pos_threshold: float = 0.1,
        use_svd_residual: bool = False,
        svd_residual_rank: int = 8,
        svd_target_modules: str = "q_proj,v_proj",
        use_text_lora: bool = False,
        freeze_clip_text: bool = False,
        text_lora_rank: int = 8,
        text_lora_alpha: float = 16.0,
        text_lora_dropout: float = 0.05,
        text_lora_target_modules: str = "q_proj,k_proj,v_proj,out_proj",
        text_lora_train_projection: bool = True,
        lga_loss_weight: float = 0.0,
        lga_beta: float = 0.5,  # used as interactor logits fusion weight
        lga_tau: float = 1.0,   # reserved for compatibility
        lga_patch_temp: float = 1.0,  # reserved for compatibility
        lga_context_tokens: int = 8,
        lga_prompt_init: str = "x",
        sam_prompt_mode: str = "text",
        sam_box_expand_ratio: float = 0.10,
        use_dense_patch_loss: bool = False,
        patch_heatmap_loss_weight: float = 0.0,
        patch_focal_gamma: float = 2.0,
        patch_focal_alpha: float = 0.75,
        use_noise_prior: bool = False,
        noise_prior_weight: float = 0.0,
        noise_prior_loss_weight: float = 0.0,
        noise_prior_hidden_dim: int = 32,
        noise_prior_source: str = "clip",
        noise_prior_max_size: int = 0,
        use_direct_mask_decoder: bool = False,
        direct_mask_loss_weight: float = 0.0,
        direct_mask_hidden_dim: int = 128,
        direct_mask_fusion_weight: float = 0.5,
        direct_mask_decoder_type: str = "plain",
        mask_output_mode: str = "sam",
        tversky_loss_weight: float = 0.0,
        tversky_alpha: float = 0.7,
        tversky_beta: float = 0.3,
        tversky_gamma: float = 0.75,
        boundary_loss_weight: float = 0.0,
        boundary_kernel: int = 3,
    ):
        super().__init__()
        self.clip_model = CLIPModel.from_pretrained(clip_model_name)
        self.clip_tokenizer = AutoTokenizer.from_pretrained(clip_model_name, use_fast=False)

        self.class_names = prompt_config["class_names"]
        self.prompts = prompt_config["prompts"]
        self.num_classes = len(self.class_names)
        self.forgery_class_name = prompt_config.get("forgery_class", self.class_names[-1])
        if self.forgery_class_name not in self.class_names:
            raise ValueError(
                f"forgery_class={self.forgery_class_name!r} is not in class_names={self.class_names}."
            )
        self.forgery_class_index = self.class_names.index(self.forgery_class_name)
        for class_name in self.class_names:
            if class_name not in self.prompts or len(self.prompts[class_name]) == 0:
                raise ValueError(f"Missing prompts for class: {class_name}")

        self.use_svd_residual = use_svd_residual
        self.svd_residual_rank = int(svd_residual_rank)
        self.svd_target_modules = [
            item.strip() for item in svd_target_modules.split(",") if item.strip()
        ]
        if self.use_svd_residual:
            if len(self.svd_target_modules) == 0:
                raise ValueError("svd_target_modules must contain at least one target module.")
            self.clip_model.vision_model = apply_svd_residual_to_self_attn(
                self.clip_model.vision_model,
                residual_rank=self.svd_residual_rank,
                target_modules=self.svd_target_modules,
            )
        self.use_text_lora = bool(use_text_lora)
        self.text_lora_rank = int(text_lora_rank)
        self.text_lora_target_modules = [
            item.strip() for item in text_lora_target_modules.split(",") if item.strip()
        ]
        if self.use_text_lora:
            if len(self.text_lora_target_modules) == 0:
                raise ValueError("text_lora_target_modules must contain at least one target module.")
            self.clip_model = apply_lora_to_clip_text(
                self.clip_model,
                rank=self.text_lora_rank,
                alpha=float(text_lora_alpha),
                dropout=float(text_lora_dropout),
                target_modules=self.text_lora_target_modules,
                train_projection=bool(text_lora_train_projection),
            )
        self.freeze_clip_text = bool(freeze_clip_text)
        if self.freeze_clip_text and not self.use_text_lora:
            for param in self.clip_model.text_model.parameters():
                param.requires_grad = False
            for param in self.clip_model.text_projection.parameters():
                param.requires_grad = False

        self.out_dim = out_dim
        vision_hidden = self.clip_model.config.vision_config.hidden_size
        self.proj_dim = self.clip_model.config.projection_dim
        self.text_hidden = self.clip_model.text_model.config.hidden_size
        self.patch_proj = nn.Linear(vision_hidden, out_dim)
        self.patch_score_head = nn.Sequential(
            nn.Linear(out_dim, out_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(out_dim, 1),
        )
        self.sida_fc1 = nn.Linear(self.num_classes, out_dim)
        self.attention_layer = nn.MultiheadAttention(
            embed_dim=out_dim, num_heads=8, batch_first=True
        )

        self.visual_model = build_sam_vit_h(vision_pretrained)
        for param in self.visual_model.parameters():
            param.requires_grad = False
        if train_mask_decoder:
            self.visual_model.mask_decoder.train()
            for param in self.visual_model.mask_decoder.parameters():
                param.requires_grad = True

        self.cls_loss_weight = cls_loss_weight
        self.mask_loss_weight = mask_loss_weight
        self.bce_loss_weight = bce_loss_weight
        self.dice_loss_weight = dice_loss_weight
        self.use_gt_cls_for_seg_train = use_gt_cls_for_seg_train

        self.topk_ratio = topk_ratio
        self.local_fusion_weight = local_fusion_weight
        self.local_loss_weight = local_loss_weight
        self.local_image_loss_weight = local_image_loss_weight
        self.local_patch_loss_weight = local_patch_loss_weight
        self.local_reg_loss_weight = local_reg_loss_weight
        self.patch_pos_threshold = patch_pos_threshold
        self.lga_loss_weight = lga_loss_weight
        self.lga_beta = lga_beta
        self.lga_tau = lga_tau
        self.lga_patch_temp = lga_patch_temp
        self.sam_prompt_mode = sam_prompt_mode
        if self.sam_prompt_mode not in ["text", "box", "text_box"]:
            raise ValueError(
                f"Unsupported sam_prompt_mode={self.sam_prompt_mode}. "
                "Expected one of: text, box, text_box."
            )
        self.sam_box_expand_ratio = float(sam_box_expand_ratio)
        self.use_dense_patch_loss = bool(use_dense_patch_loss)
        self.patch_heatmap_loss_weight = float(patch_heatmap_loss_weight)
        self.patch_focal_gamma = float(patch_focal_gamma)
        self.patch_focal_alpha = float(patch_focal_alpha)
        self.use_noise_prior = bool(use_noise_prior)
        self.noise_prior_weight = float(noise_prior_weight)
        self.noise_prior_loss_weight = float(noise_prior_loss_weight)
        self.noise_prior_source = noise_prior_source
        if self.noise_prior_source not in ["clip", "sam"]:
            raise ValueError("noise_prior_source must be one of: clip, sam.")
        self.noise_prior = (
            HighPassNoisePrior(noise_prior_hidden_dim, max_size=noise_prior_max_size)
            if self.use_noise_prior
            else None
        )

        self.use_direct_mask_decoder = bool(use_direct_mask_decoder)
        self.direct_mask_loss_weight = float(direct_mask_loss_weight)
        self.direct_mask_fusion_weight = float(direct_mask_fusion_weight)
        self.direct_mask_decoder_type = direct_mask_decoder_type
        if self.direct_mask_decoder_type not in ["plain", "v2"]:
            raise ValueError("direct_mask_decoder_type must be one of: plain, v2.")
        self.mask_output_mode = mask_output_mode
        if self.mask_output_mode not in ["sam", "direct", "fuse"]:
            raise ValueError("mask_output_mode must be one of: sam, direct, fuse.")
        if self.mask_output_mode in ["direct", "fuse"] and not self.use_direct_mask_decoder:
            raise ValueError("mask_output_mode direct/fuse requires use_direct_mask_decoder=True.")
        direct_decoder_cls = DirectMaskDecoderV2 if self.direct_mask_decoder_type == "v2" else DirectMaskDecoder
        self.direct_mask_decoder = (
            direct_decoder_cls(
                hidden_dim=direct_mask_hidden_dim,
                use_patch_scores=True,
                use_noise_prior=self.use_noise_prior,
            )
            if self.use_direct_mask_decoder
            else None
        )
        self.tversky_loss_weight = float(tversky_loss_weight)
        self.tversky_alpha = float(tversky_alpha)
        self.tversky_beta = float(tversky_beta)
        self.tversky_gamma = float(tversky_gamma)
        self.boundary_loss_weight = float(boundary_loss_weight)
        self.boundary_kernel = int(boundary_kernel)

        # FatFormer-style LGA: learnable context + patch-based enhancer + text-guided interactor.
        self.lga_context_tokens = int(max(1, lga_context_tokens))
        self.lga_prompt_init = lga_prompt_init
        self._build_lga_prompt_buffers()
        self.lga_patch_to_text = nn.Linear(vision_hidden, self.text_hidden)
        self.lga_patch_enhancer = nn.MultiheadAttention(
            embed_dim=self.text_hidden,
            num_heads=8,
            batch_first=True,
        )
        self.lga_patch_norm1 = nn.LayerNorm(self.text_hidden)
        self.lga_patch_ffn = nn.Sequential(
            nn.Linear(self.text_hidden, self.text_hidden * 4),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(self.text_hidden * 4, self.text_hidden),
        )
        self.lga_patch_norm2 = nn.LayerNorm(self.text_hidden)

        self.lga_text_interactor = nn.MultiheadAttention(
            embed_dim=self.proj_dim,
            num_heads=8,
            batch_first=True,
        )
        self.lga_text_norm1 = nn.LayerNorm(self.proj_dim)
        self.lga_text_ffn = nn.Sequential(
            nn.Linear(self.proj_dim, self.proj_dim * 4),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(self.proj_dim * 4, self.proj_dim),
        )
        self.lga_text_norm2 = nn.LayerNorm(self.proj_dim)

    def _build_lga_prompt_buffers(self):
        bos_id = self.clip_tokenizer.bos_token_id
        eos_id = self.clip_tokenizer.eos_token_id
        pad_id = self.clip_tokenizer.pad_token_id
        if bos_id is None:
            bos_id = eos_id if eos_id is not None else 0
        if eos_id is None:
            eos_id = bos_id
        if pad_id is None:
            pad_id = eos_id
        max_len = int(self.clip_model.text_model.config.max_position_embeddings)
        if self.lga_context_tokens >= max_len - 2:
            raise ValueError(
                f"lga_context_tokens={self.lga_context_tokens} is too large for max text length {max_len}."
            )

        init_ids = self.clip_tokenizer(self.lga_prompt_init, add_special_tokens=False).input_ids
        if len(init_ids) == 0:
            init_ids = [int(eos_id)]
        init_ids = [int(t) for t in init_ids]
        repeats = int(math.ceil(float(self.lga_context_tokens) / float(len(init_ids))))
        ctx_token_ids = (init_ids * repeats)[: self.lga_context_tokens]

        prompt_ids = []
        prompt_masks = []
        eot_indices = []
        for class_name in self.class_names:
            class_ids = self.clip_tokenizer(
                class_name.replace("_", " "),
                add_special_tokens=False,
            ).input_ids
            ids = [int(bos_id)] + ctx_token_ids + class_ids + [int(eos_id)]
            if len(ids) > max_len:
                ids = ids[:max_len]
                ids[-1] = int(eos_id)
            attn_mask = [1] * len(ids)
            eot_idx = len(ids) - 1
            if len(ids) < max_len:
                pad_len = max_len - len(ids)
                ids += [int(pad_id)] * pad_len
                attn_mask += [0] * pad_len
            prompt_ids.append(ids)
            prompt_masks.append(attn_mask)
            eot_indices.append(eot_idx)

        prompt_ids_tensor = torch.tensor(prompt_ids, dtype=torch.long)
        prompt_masks_tensor = torch.tensor(prompt_masks, dtype=torch.long)
        eot_indices_tensor = torch.tensor(eot_indices, dtype=torch.long)

        with torch.no_grad():
            token_embed = self.clip_model.text_model.embeddings.token_embedding(prompt_ids_tensor)
        ctx_init = token_embed[0, 1 : 1 + self.lga_context_tokens, :].clone()
        self.lga_ctx = nn.Parameter(ctx_init)

        self.register_buffer("lga_prompt_ids", prompt_ids_tensor)
        self.register_buffer("lga_prompt_attention_mask", prompt_masks_tensor)
        self.register_buffer("lga_eot_indices", eot_indices_tensor)
        self.register_buffer("lga_token_prefix", token_embed[:, :1, :].clone())
        self.register_buffer(
            "lga_token_suffix",
            token_embed[:, 1 + self.lga_context_tokens :, :].clone(),
        )

    @torch.no_grad()
    def get_visual_embs(self, pixel_values):
        image_embeddings_list = []
        for i in range(pixel_values.shape[0]):
            image_embeddings = self.visual_model.image_encoder(pixel_values[i].unsqueeze(0))
            image_embeddings_list.append(image_embeddings)
        image_embeddings = torch.cat(image_embeddings_list, dim=0)
        return image_embeddings

    def _patch_grid_size(self, num_patches: int) -> Tuple[int, int]:
        side = int(round(math.sqrt(num_patches)))
        if side * side == num_patches:
            return side, side
        patch_size = self.clip_model.config.vision_config.patch_size
        image_size = self.clip_model.config.vision_config.image_size
        side = image_size // patch_size
        if side * side != num_patches:
            raise ValueError(f"Unsupported patch count {num_patches}.")
        return side, side

    def _build_patch_targets(
        self,
        masks_list: Optional[List[torch.Tensor]],
        cls_labels: torch.LongTensor,
        grid_h: int,
        grid_w: int,
        device: torch.device,
    ):
        batch_size = cls_labels.shape[0]
        targets = torch.zeros((batch_size, grid_h * grid_w), device=device, dtype=torch.float32)
        if masks_list is None:
            return targets

        for i in range(batch_size):
            if int(cls_labels[i].item()) != self.forgery_class_index:
                continue
            mask = masks_list[i]
            if mask is None:
                continue
            if mask.dim() == 2:
                mask = mask.unsqueeze(0)
            mask = mask.float().to(device)
            pooled = F.interpolate(
                mask.unsqueeze(0),
                size=(grid_h, grid_w),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0).squeeze(0)
            targets[i] = (pooled > self.patch_pos_threshold).float().flatten()
        return targets

    def _dense_patch_loss(
        self,
        patch_scores: torch.Tensor,
        patch_targets: torch.Tensor,
    ):
        bce = F.binary_cross_entropy_with_logits(
            patch_scores.float(),
            patch_targets.float(),
            reduction="none",
        )
        if self.patch_focal_gamma <= 0:
            return bce.mean()

        probs = torch.sigmoid(patch_scores.float())
        targets = patch_targets.float()
        pt = probs * targets + (1.0 - probs) * (1.0 - targets)
        alpha = self.patch_focal_alpha * targets + (1.0 - self.patch_focal_alpha) * (1.0 - targets)
        return (alpha * torch.pow(1.0 - pt, self.patch_focal_gamma) * bce).mean()

    def _compute_local_branch(
        self,
        patch_tokens_proj: torch.Tensor,
        noise_patch_scores: Optional[torch.Tensor],
        cls_labels: Optional[torch.LongTensor],
        masks_list: Optional[List[torch.Tensor]],
        inference: bool,
    ):
        clip_patch_scores = self.patch_score_head(patch_tokens_proj).squeeze(-1)  # [B, N]
        patch_scores = clip_patch_scores
        if self.use_noise_prior and noise_patch_scores is not None:
            patch_scores = patch_scores + self.noise_prior_weight * noise_patch_scores.to(dtype=patch_scores.dtype)
        batch_size, num_patches = patch_scores.shape
        topk = max(1, int(self.topk_ratio * num_patches))
        topk_vals, topk_idx = torch.topk(patch_scores, k=topk, dim=1)
        local_logits = topk_vals.mean(dim=1)  # image-level local evidence

        local_img_loss = torch.tensor(0.0, device=patch_scores.device)
        local_patch_loss = torch.tensor(0.0, device=patch_scores.device)
        local_reg_loss = torch.tensor(0.0, device=patch_scores.device)
        patch_heatmap_loss = torch.tensor(0.0, device=patch_scores.device)
        noise_prior_loss = torch.tensor(0.0, device=patch_scores.device)
        local_loss = torch.tensor(0.0, device=patch_scores.device)

        if cls_labels is not None and not inference:
            forged_targets = (cls_labels == self.forgery_class_index).float()
            local_img_loss = F.binary_cross_entropy_with_logits(local_logits, forged_targets)

            grid_h, grid_w = self._patch_grid_size(num_patches)
            patch_targets = self._build_patch_targets(
                masks_list=masks_list,
                cls_labels=cls_labels,
                grid_h=grid_h,
                grid_w=grid_w,
                device=patch_scores.device,
            )
            selected_patch_targets = torch.gather(patch_targets, dim=1, index=topk_idx)
            local_patch_loss = F.binary_cross_entropy_with_logits(topk_vals, selected_patch_targets)
            if self.use_dense_patch_loss:
                patch_heatmap_loss = self._dense_patch_loss(patch_scores, patch_targets)
            if self.use_noise_prior and noise_patch_scores is not None:
                noise_prior_loss = self._dense_patch_loss(noise_patch_scores, patch_targets)

            # Prevent trivial score collapse in local branch.
            local_reg_loss = (patch_scores.mean(dim=1) ** 2).mean()
            local_loss = (
                self.local_image_loss_weight * local_img_loss
                + self.local_patch_loss_weight * local_patch_loss
                + self.local_reg_loss_weight * local_reg_loss
            )

        return (
            local_logits,
            topk_idx,
            topk_vals,
            local_loss,
            local_img_loss,
            local_patch_loss,
            local_reg_loss,
            patch_heatmap_loss,
            noise_prior_loss,
            patch_scores,
            clip_patch_scores,
        )

    def _run_lga_patch_enhancer(
        self,
        patch_tokens: torch.Tensor,
    ):
        # Patch-based enhancer: adapt learnable context tokens with local image patches.
        patch_tokens_text = self.lga_patch_to_text(patch_tokens)
        ctx = self.lga_ctx.unsqueeze(0).expand(patch_tokens_text.shape[0], -1, -1)
        ctx_delta, _ = self.lga_patch_enhancer(
            query=ctx,
            key=patch_tokens_text,
            value=patch_tokens_text,
        )
        ctx = self.lga_patch_norm1(ctx + ctx_delta)
        ctx = self.lga_patch_norm2(ctx + self.lga_patch_ffn(ctx))
        return ctx

    def _encode_lga_text_features(
        self,
        patch_tokens: torch.Tensor,
    ):
        # Build instance-conditioned prompts.
        shifted_ctx = self._run_lga_patch_enhancer(patch_tokens)
        bsz = patch_tokens.shape[0]
        num_cls = self.num_classes

        prefix = self.lga_token_prefix.unsqueeze(0).expand(bsz, -1, -1, -1)
        suffix = self.lga_token_suffix.unsqueeze(0).expand(bsz, -1, -1, -1)
        ctx = shifted_ctx.unsqueeze(1).expand(-1, num_cls, -1, -1)
        prompts = torch.cat([prefix, ctx, suffix], dim=2)  # [B, C, L, D_text]

        bsz, num_cls, seq_len, _ = prompts.shape
        prompts_flat = prompts.reshape(bsz * num_cls, seq_len, -1)
        attn_mask = (
            self.lga_prompt_attention_mask.unsqueeze(0)
            .expand(bsz, -1, -1)
            .reshape(bsz * num_cls, seq_len)
        )
        text_model = self.clip_model.text_model
        text_forward_params = inspect.signature(text_model.forward).parameters
        if "inputs_embeds" in text_forward_params:
            text_out = text_model(
                input_ids=None,
                attention_mask=attn_mask,
                inputs_embeds=prompts_flat,
                return_dict=True,
            )
            last_hidden_state = text_out.last_hidden_state
        else:
            # Compatibility path for older transformers where CLIPTextTransformer
            # does not accept `inputs_embeds` in forward().
            seq_len = prompts_flat.shape[1]
            dtype = prompts_flat.dtype
            device = prompts_flat.device

            if hasattr(text_model.embeddings, "position_ids"):
                position_ids = text_model.embeddings.position_ids[:, :seq_len].to(device=device)
            else:
                position_ids = torch.arange(seq_len, device=device).unsqueeze(0)

            position_embeds = text_model.embeddings.position_embedding(position_ids).to(dtype=dtype)
            hidden_states = prompts_flat + position_embeds

            mask_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
            min_val = torch.finfo(mask_dtype).min
            causal_mask = torch.full(
                (seq_len, seq_len),
                fill_value=min_val,
                dtype=mask_dtype,
                device=device,
            )
            causal_mask = torch.triu(causal_mask, diagonal=1)
            causal_mask = causal_mask.unsqueeze(0).unsqueeze(0).expand(
                hidden_states.shape[0], 1, seq_len, seq_len
            )

            expanded_attn_mask = attn_mask[:, None, None, :].to(dtype=mask_dtype, device=device)
            expanded_attn_mask = (1.0 - expanded_attn_mask) * min_val
            expanded_attn_mask = expanded_attn_mask.expand(-1, 1, seq_len, -1)

            if mask_dtype != dtype:
                causal_mask = causal_mask.to(dtype=dtype)
                expanded_attn_mask = expanded_attn_mask.to(dtype=dtype)

            encoder_forward_params = inspect.signature(text_model.encoder.forward).parameters
            encoder_kwargs = {
                "inputs_embeds": hidden_states,
                "attention_mask": expanded_attn_mask,
                "causal_attention_mask": causal_mask,
            }
            if "return_dict" in encoder_forward_params:
                encoder_kwargs["return_dict"] = True
            encoder_out = text_model.encoder(**encoder_kwargs)

            if hasattr(encoder_out, "last_hidden_state"):
                last_hidden_state = encoder_out.last_hidden_state
            else:
                last_hidden_state = encoder_out[0]

            last_hidden_state = text_model.final_layer_norm(last_hidden_state)

        eot_pos = (
            self.lga_eot_indices.unsqueeze(0)
            .expand(bsz, -1)
            .reshape(bsz * num_cls)
            .to(device=last_hidden_state.device)
        )
        text_tokens = last_hidden_state[
            torch.arange(bsz * num_cls, device=last_hidden_state.device),
            eot_pos,
        ]
        text_features = self.clip_model.text_projection(text_tokens)
        text_features = F.normalize(text_features, dim=-1).reshape(bsz, num_cls, -1)
        return text_features

    def _compute_lga_logits(
        self,
        image_features: torch.Tensor,
        patch_tokens: torch.Tensor,
        text_features: torch.Tensor,
        logit_scale: torch.Tensor,
    ):
        # Global similarity from instance-conditioned prompts.
        global_logits = logit_scale * torch.einsum("bd,bcd->bc", image_features, text_features)

        # Text-guided interactor to enhance patch features then re-score against text prompts.
        patch_features = self.clip_model.visual_projection(patch_tokens)
        patch_features = F.normalize(patch_features, dim=-1)
        patch_delta, _ = self.lga_text_interactor(
            query=patch_features,
            key=text_features,
            value=text_features,
        )
        patch_features = self.lga_text_norm1(patch_features + patch_delta)
        patch_features = self.lga_text_norm2(patch_features + self.lga_text_ffn(patch_features))

        aug_image_features = F.normalize(patch_features.mean(dim=1), dim=-1)
        aug_logits = logit_scale * torch.einsum("bd,bcd->bc", aug_image_features, text_features)
        lga_logits = global_logits + self.lga_beta * aug_logits
        return lga_logits, global_logits, aug_logits

    def _predict_masks_for_indices(
        self,
        image_embeddings: torch.Tensor,
        patch_tokens_proj: torch.Tensor,
        topk_idx: torch.Tensor,
        cls_signal: torch.Tensor,
        resize_list: List[tuple],
        target_size_list: List[tuple],
        indices: List[int],
    ):
        pred_masks = {}
        cls_signal = cls_signal.to(dtype=self.sida_fc1.weight.dtype)
        cond_queries = self.sida_fc1(cls_signal)
        num_patches = patch_tokens_proj.shape[1]
        grid_h, grid_w = self._patch_grid_size(num_patches)

        for idx in indices:
            # MIL-selected suspicious patches are used as local keys/values.
            selected = patch_tokens_proj[idx, topk_idx[idx]].unsqueeze(0)  # [1, k, d]
            query = cond_queries[idx : idx + 1].unsqueeze(1)  # [1, 1, d]
            attn_output, _ = self.attention_layer(query=query, key=selected, value=selected)

            # Concatenate summary token and selected local tokens as text prompts for SAM.
            text_prompt = None
            if "text" in self.sam_prompt_mode:
                text_prompt = torch.cat([attn_output, selected], dim=1)  # [1, 1+k, d]

            box_prompt = None
            if "box" in self.sam_prompt_mode:
                box_prompt = self._topk_indices_to_box(
                    topk_indices=topk_idx[idx],
                    grid_h=grid_h,
                    grid_w=grid_w,
                    resize=resize_list[idx],
                    device=patch_tokens_proj.device,
                    dtype=patch_tokens_proj.dtype,
                )
            sparse_embeddings, dense_embeddings = self.visual_model.prompt_encoder(
                points=None,
                boxes=box_prompt,
                masks=None,
                text_embeds=text_prompt,
            )
            sparse_embeddings = sparse_embeddings.to(patch_tokens_proj.dtype)

            low_res_masks, _ = self.visual_model.mask_decoder(
                image_embeddings=image_embeddings[idx].unsqueeze(0),
                image_pe=self.visual_model.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=False,
            )

            pred_mask = self.visual_model.postprocess_masks(
                low_res_masks,
                input_size=resize_list[idx],
                original_size=target_size_list[idx],
            )
            pred_masks[idx] = pred_mask[:, 0]
        return pred_masks

    def _topk_indices_to_box(
        self,
        topk_indices: torch.Tensor,
        grid_h: int,
        grid_w: int,
        resize: Tuple[int, int],
        device: torch.device,
        dtype: torch.dtype,
    ):
        rows = torch.div(topk_indices, grid_w, rounding_mode="floor").to(torch.float32)
        cols = (topk_indices % grid_w).to(torch.float32)

        resize_h, resize_w = int(resize[0]), int(resize[1])
        x1 = cols.min() / float(grid_w) * float(resize_w)
        y1 = rows.min() / float(grid_h) * float(resize_h)
        x2 = (cols.max() + 1.0) / float(grid_w) * float(resize_w)
        y2 = (rows.max() + 1.0) / float(grid_h) * float(resize_h)

        expand_x = (x2 - x1).clamp(min=1.0) * self.sam_box_expand_ratio
        expand_y = (y2 - y1).clamp(min=1.0) * self.sam_box_expand_ratio
        x1 = (x1 - expand_x).clamp(min=0.0, max=max(float(resize_w - 1), 0.0))
        y1 = (y1 - expand_y).clamp(min=0.0, max=max(float(resize_h - 1), 0.0))
        x2 = (x2 + expand_x).clamp(min=0.0, max=max(float(resize_w - 1), 0.0))
        y2 = (y2 + expand_y).clamp(min=0.0, max=max(float(resize_h - 1), 0.0))

        min_size = 2.0
        x2 = torch.maximum(x2, (x1 + min_size).clamp(max=max(float(resize_w - 1), 0.0)))
        y2 = torch.maximum(y2, (y1 + min_size).clamp(max=max(float(resize_h - 1), 0.0)))
        return torch.stack([x1, y1, x2, y2]).view(1, 4).to(device=device, dtype=dtype)

    def _predict_direct_masks_for_indices(
        self,
        direct_mask_logits: torch.Tensor,
        target_size_list: List[tuple],
        indices: List[int],
    ):
        pred_masks = {}
        for idx in indices:
            target_size = target_size_list[idx]
            if len(target_size) >= 2:
                out_h, out_w = int(target_size[-2]), int(target_size[-1])
            else:
                raise ValueError(f"Unsupported target size for direct mask: {target_size}")
            pred_mask = F.interpolate(
                direct_mask_logits[idx : idx + 1].float(),
                size=(out_h, out_w),
                mode="bilinear",
                align_corners=False,
            )
            pred_masks[idx] = pred_mask[:, 0].to(dtype=direct_mask_logits.dtype)
        return pred_masks

    def _accumulate_mask_losses(
        self,
        pred_masks: List[torch.Tensor],
        gt_masks: List[torch.Tensor],
        device: torch.device,
    ):
        mask_bce_loss = torch.tensor(0.0, device=device)
        mask_dice_loss = torch.tensor(0.0, device=device)
        mask_tversky_loss = torch.tensor(0.0, device=device)
        mask_boundary_loss = torch.tensor(0.0, device=device)
        if len(pred_masks) == 0:
            return (
                mask_bce_loss,
                mask_dice_loss,
                mask_tversky_loss,
                mask_boundary_loss,
                mask_bce_loss + mask_dice_loss,
            )

        num_masks = 0
        for pred_mask, gt_mask in zip(pred_masks, gt_masks):
            if gt_mask.shape[0] != pred_mask.shape[0]:
                raise ValueError(f"Mask shape mismatch: gt {gt_mask.shape}, pred {pred_mask.shape}")
            mask_bce_loss += sigmoid_ce_loss(pred_mask, gt_mask, num_masks=gt_mask.shape[0]) * gt_mask.shape[0]
            mask_dice_loss += dice_loss(pred_mask, gt_mask, num_masks=gt_mask.shape[0]) * gt_mask.shape[0]
            if self.tversky_loss_weight > 0:
                mask_tversky_loss += (
                    focal_tversky_loss(
                        pred_mask,
                        gt_mask,
                        num_masks=gt_mask.shape[0],
                        alpha=self.tversky_alpha,
                        beta=self.tversky_beta,
                        gamma=self.tversky_gamma,
                    )
                    * gt_mask.shape[0]
                )
            if self.boundary_loss_weight > 0:
                mask_boundary_loss += (
                    boundary_loss(
                        pred_mask,
                        gt_mask,
                        num_masks=gt_mask.shape[0],
                        kernel_size=self.boundary_kernel,
                    )
                    * gt_mask.shape[0]
                )
            num_masks += gt_mask.shape[0]

        mask_bce_loss = self.bce_loss_weight * mask_bce_loss / (num_masks + 1e-8)
        mask_dice_loss = self.dice_loss_weight * mask_dice_loss / (num_masks + 1e-8)
        mask_tversky_loss = mask_tversky_loss / (num_masks + 1e-8)
        mask_boundary_loss = mask_boundary_loss / (num_masks + 1e-8)
        mask_loss = (
            mask_bce_loss
            + mask_dice_loss
            + self.tversky_loss_weight * mask_tversky_loss
            + self.boundary_loss_weight * mask_boundary_loss
        )
        return mask_bce_loss, mask_dice_loss, mask_tversky_loss, mask_boundary_loss, mask_loss

    def forward(
        self,
        images: torch.FloatTensor,
        images_clip: torch.FloatTensor,
        cls_labels: Optional[torch.LongTensor] = None,
        masks_list: Optional[List[torch.FloatTensor]] = None,
        label_list: Optional[List[torch.Tensor]] = None,
        resize_list: Optional[List[tuple]] = None,
        original_size_list: Optional[List[tuple]] = None,
        inference: bool = False,
        **kwargs,
    ):
        if images.size(0) != images_clip.size(0):
            raise ValueError(
                f"Batch mismatch: images {images.size(0)} vs images_clip {images_clip.size(0)}"
            )
        if resize_list is None:
            raise ValueError("resize_list is required.")

        vision_out = self.clip_model.vision_model(
            pixel_values=images_clip,
            output_hidden_states=False,
            return_dict=True,
        )
        pooled = vision_out.pooler_output
        image_features = self.clip_model.visual_projection(pooled)
        image_features = F.normalize(image_features, dim=-1)
        patch_tokens = vision_out.last_hidden_state[:, 1:, :]
        patch_tokens_proj = self.patch_proj(patch_tokens)
        num_patches = patch_tokens_proj.shape[1]
        grid_h, grid_w = self._patch_grid_size(num_patches)
        noise_patch_scores = None
        noise_dense_scores = None
        if self.use_noise_prior and self.noise_prior is not None:
            noise_input = images if self.noise_prior_source == "sam" else images_clip
            noise_patch_scores, noise_dense_scores = self.noise_prior(
                noise_input,
                grid_h=grid_h,
                grid_w=grid_w,
            )
        logit_scale = self.clip_model.logit_scale.exp().clamp(max=100)
        text_features = self._encode_lga_text_features(patch_tokens=patch_tokens)
        lga_logits, global_logits, aug_logits = self._compute_lga_logits(
            image_features=image_features,
            patch_tokens=patch_tokens,
            text_features=text_features,
            logit_scale=logit_scale,
        )

        (
            local_logits,
            topk_idx,
            _topk_vals,
            local_loss,
            local_img_loss,
            local_patch_loss,
            local_reg_loss,
            patch_heatmap_loss,
            noise_prior_loss,
            patch_scores,
            _clip_patch_scores,
        ) = self._compute_local_branch(
            patch_tokens_proj=patch_tokens_proj,
            noise_patch_scores=noise_patch_scores,
            cls_labels=cls_labels,
            masks_list=masks_list,
            inference=inference,
        )

        # Logit-space fusion: add local forgery evidence into the mask-supervised class.
        logits = lga_logits.clone()
        logits[:, self.forgery_class_index] = (
            logits[:, self.forgery_class_index] + self.local_fusion_weight * local_logits
        )

        lga_loss = torch.tensor(0.0, device=images.device)
        if cls_labels is not None and not inference:
            lga_loss = F.cross_entropy(lga_logits, cls_labels)
        effective_lga_weight = float(kwargs.get("lga_loss_weight", self.lga_loss_weight))

        cls_loss = torch.tensor(0.0, device=images.device)
        if cls_labels is not None:
            cls_loss = F.cross_entropy(logits, cls_labels)

        target_size_list = []
        if label_list is not None:
            target_size_list = [lab.shape for lab in label_list]
        elif original_size_list is not None:
            target_size_list = original_size_list
        else:
            target_size_list = resize_list

        if self.use_gt_cls_for_seg_train and (not inference) and (cls_labels is not None):
            cls_signal = F.one_hot(cls_labels, num_classes=self.num_classes).to(dtype=logits.dtype)
        else:
            cls_signal = torch.softmax(logits, dim=-1)

        if cls_labels is not None:
            tampered_indices = torch.where(cls_labels == self.forgery_class_index)[0].tolist()
        else:
            pred_classes = torch.argmax(logits, dim=1)
            tampered_indices = torch.where(pred_classes == self.forgery_class_index)[0].tolist()

        mask_bce_loss = torch.tensor(0.0, device=images.device)
        mask_dice_loss = torch.tensor(0.0, device=images.device)
        mask_tversky_loss = torch.tensor(0.0, device=images.device)
        mask_boundary_loss = torch.tensor(0.0, device=images.device)
        mask_loss = torch.tensor(0.0, device=images.device)
        direct_mask_loss = torch.tensor(0.0, device=images.device)

        pred_masks = []
        gt_masks = []

        if len(tampered_indices) > 0:
            image_embeddings = self.get_visual_embs(images)
            sam_pred_mask_map = {}
            direct_pred_mask_map = {}
            if self.mask_output_mode in ["sam", "fuse"]:
                sam_pred_mask_map = self._predict_masks_for_indices(
                    image_embeddings=image_embeddings,
                    patch_tokens_proj=patch_tokens_proj,
                    topk_idx=topk_idx,
                    cls_signal=cls_signal,
                    resize_list=resize_list,
                    target_size_list=target_size_list,
                    indices=tampered_indices,
                )
            if self.use_direct_mask_decoder and self.direct_mask_decoder is not None:
                direct_low_res = self.direct_mask_decoder(
                    image_embeddings=image_embeddings,
                    patch_scores=patch_scores,
                    noise_scores=noise_dense_scores,
                    grid_h=grid_h,
                    grid_w=grid_w,
                )
                direct_pred_mask_map = self._predict_direct_masks_for_indices(
                    direct_mask_logits=direct_low_res,
                    target_size_list=target_size_list,
                    indices=tampered_indices,
                )

            for idx in tampered_indices:
                sam_mask = sam_pred_mask_map.get(idx, None)
                direct_mask = direct_pred_mask_map.get(idx, None)
                if self.mask_output_mode == "sam":
                    pred_mask = sam_mask
                elif self.mask_output_mode == "direct":
                    pred_mask = direct_mask
                else:
                    if sam_mask is None:
                        pred_mask = direct_mask
                    elif direct_mask is None:
                        pred_mask = sam_mask
                    else:
                        fusion_w = min(1.0, max(0.0, self.direct_mask_fusion_weight))
                        pred_mask = (1.0 - fusion_w) * sam_mask + fusion_w * direct_mask

                if pred_mask is None:
                    continue
                pred_masks.append(pred_mask)
                if masks_list is not None:
                    gt_masks.append(masks_list[idx])

            if (not inference) and (masks_list is not None) and len(pred_masks) > 0:
                (
                    mask_bce_loss,
                    mask_dice_loss,
                    mask_tversky_loss,
                    mask_boundary_loss,
                    mask_loss,
                ) = self._accumulate_mask_losses(
                    pred_masks=pred_masks,
                    gt_masks=gt_masks,
                    device=images.device,
                )
                if self.use_direct_mask_decoder and len(direct_pred_mask_map) > 0:
                    direct_pred_masks = []
                    direct_gt_masks = []
                    for idx in tampered_indices:
                        direct_mask = direct_pred_mask_map.get(idx, None)
                        if direct_mask is None:
                            continue
                        direct_pred_masks.append(direct_mask)
                        direct_gt_masks.append(masks_list[idx])
                    _, _, _, _, direct_mask_loss = self._accumulate_mask_losses(
                        pred_masks=direct_pred_masks,
                        gt_masks=direct_gt_masks,
                        device=images.device,
                    )
        elif not inference:
            dummy = torch.zeros([], device=images.device)
            for p in itertools.chain(
                self.patch_proj.parameters(),
                self.patch_score_head.parameters(),
                self.sida_fc1.parameters(),
                self.attention_layer.parameters(),
            ):
                dummy = dummy + p.sum() * 0.0
            if self.noise_prior is not None:
                for p in self.noise_prior.parameters():
                    dummy = dummy + p.sum() * 0.0
            if self.direct_mask_decoder is not None:
                for p in self.direct_mask_decoder.parameters():
                    dummy = dummy + p.sum() * 0.0
            mask_loss = mask_loss + dummy

        loss = (
            self.cls_loss_weight * cls_loss
            + self.mask_loss_weight * mask_loss
            + self.local_loss_weight * local_loss
            + self.patch_heatmap_loss_weight * patch_heatmap_loss
            + self.noise_prior_loss_weight * noise_prior_loss
            + self.direct_mask_loss_weight * direct_mask_loss
            + effective_lga_weight * lga_loss
        )

        if inference:
            return {
                "logits": logits,
                "global_logits": global_logits,
                "aug_logits": aug_logits,
                "local_logits": local_logits,
                "lga_logits": lga_logits,
                "pred_classes": torch.argmax(logits, dim=1),
                "pred_masks": pred_masks,
                "gt_masks": gt_masks,
                "patch_scores": patch_scores,
                "clip_patch_scores": _clip_patch_scores,
                "noise_patch_scores": noise_patch_scores,
                "topk_idx": topk_idx,
                "topk_vals": _topk_vals,
                "noise_prior_loss": noise_prior_loss,
                "direct_mask_loss": direct_mask_loss,
                "mask_tversky_loss": mask_tversky_loss,
                "mask_boundary_loss": mask_boundary_loss,
            }

        return {
            "loss": loss,
            "cls_loss": cls_loss,
            "mask_bce_loss": mask_bce_loss,
            "mask_dice_loss": mask_dice_loss,
            "mask_tversky_loss": mask_tversky_loss,
            "mask_boundary_loss": mask_boundary_loss,
            "mask_loss": mask_loss,
            "local_loss": local_loss,
            "local_img_loss": local_img_loss,
            "local_patch_loss": local_patch_loss,
            "local_reg_loss": local_reg_loss,
            "patch_heatmap_loss": patch_heatmap_loss,
            "noise_prior_loss": noise_prior_loss,
            "direct_mask_loss": direct_mask_loss,
            "lga_loss": lga_loss,
            "lga_loss_weight": effective_lga_weight,
            "logits": logits,
            "global_logits": global_logits,
            "aug_logits": aug_logits,
            "local_logits": local_logits,
            "lga_logits": lga_logits,
            "pred_masks": pred_masks,
            "gt_masks": gt_masks,
        }

    def evaluate(
        self,
        images_clip,
        images,
        resize_list,
        original_size_list,
    ):
        out = self.forward(
            images=images,
            images_clip=images_clip,
            resize_list=resize_list,
            original_size_list=original_size_list,
            inference=True,
        )
        return out["pred_classes"], out["logits"], out["pred_masks"]
