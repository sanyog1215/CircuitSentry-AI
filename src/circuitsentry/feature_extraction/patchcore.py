"""Frozen CNN multi-scale feature extraction for PatchCore."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import (
    ResNet18_Weights,
    Wide_ResNet50_2_Weights,
    resnet18,
    wide_resnet50_2,
)


class _ResNetPatchExtractor(nn.Module):
    """Shared frozen ResNet-family layer2+layer3 patch extractor."""

    def __init__(
        self,
        backbone: nn.Module,
        embedding_dim: int,
        weights_url: str,
        backbone_name: str,
        device: torch.device | str = "cuda",
        pool_kernel_size: int = 3,
    ) -> None:
        super().__init__()
        self.device = torch.device(device)
        self.backbone_name = backbone_name
        backbone.eval()
        for param in backbone.parameters():
            param.requires_grad_(False)

        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
        )
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3

        self.pool = (
            nn.AvgPool2d(kernel_size=pool_kernel_size, stride=1, padding=pool_kernel_size // 2)
            if pool_kernel_size > 1
            else nn.Identity()
        )
        self.embedding_dim = int(embedding_dim)
        self.weights_url = str(weights_url)
        self.to(self.device)
        self.eval()

    @torch.no_grad()
    def forward_feature_maps(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return raw (layer2, layer3) feature maps on self.device."""
        if x.ndim != 4:
            raise ValueError(f"Expected 4D BCHW tensor, got shape {tuple(x.shape)}")
        x = x.to(self.device, dtype=torch.float32)
        h = self.stem(x)
        f1 = self.layer1(h)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        return f2, f3

    @torch.no_grad()
    def extract_patch_embeddings(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[int, int]]:
        """Extract locally pooled, bilinearly aligned layer2+layer3 patch embeddings."""
        f2, f3 = self.forward_feature_maps(x)
        f2_p = self.pool(f2)
        f3_p = self.pool(f3)

        h2, w2 = int(f2_p.shape[2]), int(f2_p.shape[3])
        f3_up = F.interpolate(f3_p, size=(h2, w2), mode="bilinear", align_corners=False)
        combined = torch.cat([f2_p, f3_up], dim=1)
        if not torch.isfinite(combined).all():
            raise RuntimeError(f"Non-finite features detected in {self.backbone_name} feature extraction.")

        patches = combined.permute(0, 2, 3, 1).reshape(-1, self.embedding_dim).contiguous()
        return patches, (h2, w2)


class ResNet18FeatureExtractor(_ResNetPatchExtractor):
    """Frozen ImageNet ResNet18 extracting spatially aligned layer2+layer3 patch embeddings (384-D)."""

    def __init__(
        self,
        device: torch.device | str = "cuda",
        pool_kernel_size: int = 3,
        weights_path: Path | str | None = None,
    ) -> None:
        weights = ResNet18_Weights.IMAGENET1K_V1
        if weights_path is not None:
            backbone = resnet18(weights=None)
            state_dict = torch.load(Path(weights_path), map_location="cpu", weights_only=True)
            backbone.load_state_dict(state_dict, strict=True)
        else:
            backbone = resnet18(weights=weights)
        super().__init__(
            backbone=backbone,
            embedding_dim=128 + 256,
            weights_url=weights.url,
            backbone_name="resnet18",
            device=device,
            pool_kernel_size=pool_kernel_size,
        )


class WideResNet50_2FeatureExtractor(_ResNetPatchExtractor):
    """Frozen ImageNet WideResNet50_2 extracting spatially aligned layer2+layer3 patch embeddings (1536-D)."""

    def __init__(self, device: torch.device | str = "cuda", pool_kernel_size: int = 3) -> None:
        weights = Wide_ResNet50_2_Weights.IMAGENET1K_V1
        backbone = wide_resnet50_2(weights=weights)
        super().__init__(
            backbone=backbone,
            embedding_dim=512 + 1024,
            weights_url=weights.url,
            backbone_name="wide_resnet50_2",
            device=device,
            pool_kernel_size=pool_kernel_size,
        )


def build_patchcore_extractor(
    backbone_name: str,
    device: torch.device | str = "cuda",
    pool_kernel_size: int = 3,
) -> _ResNetPatchExtractor:
    """Factory returning the requested frozen PatchCore feature extractor."""
    norm = backbone_name.strip().lower()
    if norm == "resnet18":
        return ResNet18FeatureExtractor(device=device, pool_kernel_size=pool_kernel_size)
    if norm in {"wide_resnet50_2", "wideresnet50_2", "wrn50_2"}:
        return WideResNet50_2FeatureExtractor(device=device, pool_kernel_size=pool_kernel_size)
    raise ValueError(f"Unsupported PatchCore backbone: {backbone_name}")
