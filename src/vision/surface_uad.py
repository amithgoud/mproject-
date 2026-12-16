"""Unsupervised multi-fabric surface anomaly detection: Dinomaly (DINOv2-S/14), PatchCore, and Paper 5 Conv-AE (DSSIM)."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.metrics import structural_similarity as ssim_fn


class _LinearAttentionDecoderBlock(nn.Module):
    """Lightweight Transformer decoder block with linear attention & MLP for Dinomaly."""

    def __init__(self, dim: int = 384, num_heads: int = 6, dropout: float = 0.2) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )
        self.num_heads = num_heads

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        h_in = self.norm1(x)
        qkv = self.qkv(h_in).view(b, n, 3, self.num_heads, c // self.num_heads)
        q, k, v = qkv.unbind(dim=2)  # [B, N, H, D_h]
        # Linear attention via ELU+1 kernel feature map
        q = F.elu(q) + 1.0
        k = F.elu(k) + 1.0
        kv = torch.einsum("bnhd,bnhe->bhde", k, v)
        z = 1.0 / (torch.einsum("bnhd,bhd->bnh", q, k.sum(dim=1)) + 1e-6)
        attn = torch.einsum("bnhd,bhde,bnh->bnhe", q, kv, z).reshape(b, n, c)
        x = x + self.drop(self.proj(attn))
        x = x + self.mlp(self.norm2(x))
        return x


class DinomalyDetector(nn.Module):
    """Dinomaly (CVPR 2025 style): Frozen DINOv2 ViT-S/14 + Noisy Bottleneck + Linear-Attention Decoder.

    Solves Paper 5's organic-fiber & multi-texture failure with a single RGB model.
    """

    def __init__(
        self,
        backbone_name: str = "vit_small_patch14_dinov2.lvd142m",
        img_size: int = 392,
        bottleneck_dropout: float = 0.20,
        decoder_layers: int = 4,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        if backbone_name == "dinov2_vits14":
            backbone_name = "vit_small_patch14_dinov2.lvd142m"
        self.img_size = img_size
        self.encoder = timm.create_model(
            backbone_name, pretrained=pretrained, num_classes=0, img_size=img_size, dynamic_img_size=True
        )
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.encoder.eval()

        dim = self.encoder.embed_dim  # 384 for ViT-S/14
        self.bottleneck = nn.Sequential(
            nn.Dropout(bottleneck_dropout),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(bottleneck_dropout),
        )
        self.decoder = nn.ModuleList(
            [_LinearAttentionDecoderBlock(dim=dim, num_heads=6, dropout=bottleneck_dropout) for _ in range(decoder_layers)]
        )
        self.out_proj = nn.Linear(dim, dim)

    def _extract_patch_tokens(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            feats = self.encoder.forward_features(x)  # [B, 1+N_patches, D]
            return feats[:, 1:, :]  # drop CLS token

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        target_tokens = self._extract_patch_tokens(x)
        z = self.bottleneck(target_tokens)
        for blk in self.decoder:
            z = blk(z)
        recon_tokens = self.out_proj(z)
        return target_tokens, recon_tokens

    def compute_loss_and_maps(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Loose point-wise cosine loss with hard-mining top-10% weighting + spatial anomaly map."""
        tgt, rec = self.forward(x)
        cos_sim = F.cosine_similarity(tgt, rec, dim=-1)  # [B, N_patches]
        dist = 1.0 - cos_sim
        # Hard-mining factor focusing on subtle discrepancies without overfitting background noise
        with torch.no_grad():
            mean_d = dist.mean(dim=1, keepdim=True)
            weight = torch.where(dist >= mean_d, 1.0, 0.2)
        loss = (dist * weight).mean()

        n_patches = dist.shape[1]
        side = int(math.isqrt(n_patches))
        amap = dist.view(x.shape[0], 1, side, side)
        amap_up = F.interpolate(amap, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        # Image-level anomaly score = top 2% patch mean
        k_top = max(1, int(0.02 * n_patches))
        img_score = torch.topk(dist, k=k_top, dim=1).values.mean(dim=1)
        return loss, img_score, amap_up


class PatchCoreDINOv2:
    """Training-free DINOv2-S/14 PatchCore memory-bank baseline."""

    def __init__(self, backbone_name: str = "vit_small_patch14_dinov2.lvd142m", img_size: int = 392, coreset_frac: float = 0.10, device: str = "cuda") -> None:
        if backbone_name == "dinov2_vits14":
            backbone_name = "vit_small_patch14_dinov2.lvd142m"
        self.device = device
        self.coreset_frac = coreset_frac
        self.encoder = timm.create_model(
            backbone_name, pretrained=True, num_classes=0, img_size=img_size, dynamic_img_size=True
        ).to(device)
        self.encoder.eval()
        self.memory_bank: torch.Tensor | None = None

    @torch.no_grad()
    def fit(self, normal_images: torch.Tensor, max_bank: int = 4096) -> "PatchCoreDINOv2":
        all_patches = []
        for start in range(0, len(normal_images), 16):
            bx = normal_images[start : start + 16].to(self.device)
            toks = self.encoder.forward_features(bx)[:, 1:, :]
            toks = F.normalize(toks, dim=-1)
            all_patches.append(toks.reshape(-1, toks.shape[-1]).cpu())
        bank = torch.cat(all_patches, dim=0)
        n_keep = min(max_bank, max(256, int(len(bank) * self.coreset_frac)))
        perm = torch.randperm(len(bank))[:n_keep]
        self.memory_bank = bank[perm].to(self.device)
        return self

    @torch.no_grad()
    def predict(self, images: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        assert self.memory_bank is not None
        scores, maps = [], []
        for start in range(0, len(images), 16):
            bx = images[start : start + 16].to(self.device)
            toks = F.normalize(self.encoder.forward_features(bx)[:, 1:, :], dim=-1)  # [B, N, D]
            b, n_p, d = toks.shape
            dists = torch.cdist(toks.reshape(-1, d), self.memory_bank).min(dim=1).values.view(b, n_p)
            k_top = max(1, int(0.02 * n_p))
            img_s = torch.topk(dists, k=k_top, dim=1).values.mean(dim=1)
            side = int(math.isqrt(n_p))
            amap = F.interpolate(dists.view(b, 1, side, side), size=bx.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
            scores.append(img_s.cpu().numpy())
            maps.append(amap.cpu().numpy())
        return np.concatenate(scores), np.concatenate(maps)


class ConvAEDSSIMBaseline(nn.Module):
    """Paper 5 (Ferreira et al. 2024) symmetric Convolutional Autoencoder trained on 128x128 grayscale patches."""

    def __init__(self, latent_dim: int = 100) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 4, stride=2, padding=1), nn.LeakyReLU(0.2),   # 64
            nn.Conv2d(32, 32, 4, stride=2, padding=1), nn.LeakyReLU(0.2),  # 32
            nn.Conv2d(32, 32, 3, stride=1, padding=1), nn.LeakyReLU(0.2),
            nn.Conv2d(32, 64, 4, stride=2, padding=1), nn.LeakyReLU(0.2),  # 16
            nn.Conv2d(64, 64, 3, stride=1, padding=1), nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, stride=2, padding=1), nn.LeakyReLU(0.2), # 8
            nn.Conv2d(128, 64, 3, stride=1, padding=1), nn.LeakyReLU(0.2),
            nn.Conv2d(64, 32, 3, stride=1, padding=1), nn.LeakyReLU(0.2),
            nn.Conv2d(32, latent_dim, 8, stride=1, padding=0), nn.LeakyReLU(0.2),  # 1x1
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 100, 8, stride=1, padding=0), nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(100, 32, 3, stride=1, padding=1), nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(32, 64, 3, stride=1, padding=1), nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(64, 128, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(128, 64, 3, stride=1, padding=1), nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(64, 64, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(64, 32, 3, stride=1, padding=1), nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(32, 32, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(32, 32, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
            nn.Conv2d(32, 1, 3, stride=1, padding=1), nn.Sigmoid(),
        )

    def forward(self, x_gray: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x_gray))

    @staticmethod
    def dssim_loss(x_gray: torch.Tensor, recon: torch.Tensor) -> torch.Tensor:
        """Differentiable SSIM approximation over 11x11 window: (1 - SSIM) / 2."""
        c1, c2 = 0.01**2, 0.03**2
        mu_x = F.avg_pool2d(x_gray, 11, stride=1, padding=5)
        mu_y = F.avg_pool2d(recon, 11, stride=1, padding=5)
        sigma_x = F.avg_pool2d(x_gray * x_gray, 11, stride=1, padding=5) - mu_x * mu_x
        sigma_y = F.avg_pool2d(recon * recon, 11, stride=1, padding=5) - mu_y * mu_y
        sigma_xy = F.avg_pool2d(x_gray * recon, 11, stride=1, padding=5) - mu_x * mu_y
        ssim_map = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
            (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2) + 1e-8
        )
        return ((1.0 - ssim_map.clamp(-1.0, 1.0)) * 0.5).mean()

    @torch.no_grad()
    def anomaly_map(self, x_gray: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        self.eval()
        rec = self.forward(x_gray)
        x_np = x_gray[:, 0].cpu().numpy()
        r_np = rec[:, 0].cpu().numpy()
        maps, scores = [], []
        for a, b in zip(x_np, r_np):
            _, ssim_full = ssim_fn(a, b, data_range=1.0, win_size=11, full=True)
            dssim = (1.0 - ssim_full) * 0.5
            maps.append(dssim)
            scores.append(float(np.quantile(dssim, 0.98)))
        return np.array(scores, dtype=np.float32), np.stack(maps, axis=0)
