"""Multi-Task TabM (ICLR 2025) with PLR Numerical Embeddings and BatchEnsemble Sub-Models."""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PLRNumericalEmbedding(nn.Module):
    """Piecewise-Linear + Periodic (PLR) feature embedding for tabular continuous features."""

    def __init__(
        self,
        bin_edges: list[np.ndarray],
        d_embedding: int = 16,
        sigma: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_num = len(bin_edges)
        self.n_bins = len(bin_edges[0]) - 1
        edges_tensor = torch.tensor(np.stack(bin_edges, axis=0), dtype=torch.float32)  # [D_num, B+1]
        self.register_buffer("edges", edges_tensor)

        # Periodic frequencies + piecewise linear projection per feature
        n_freq = max(4, d_embedding // 2)
        self.freqs = nn.Parameter(torch.randn(self.n_num, n_freq) * sigma)
        in_dim = self.n_bins + 2 * n_freq
        self.proj = nn.Parameter(torch.empty(self.n_num, in_dim, d_embedding))
        self.bias = nn.Parameter(torch.zeros(self.n_num, d_embedding))
        nn.init.kaiming_uniform_(self.proj, a=math.sqrt(5))
        self.d_embedding = d_embedding

    def forward(self, x_num: torch.Tensor) -> torch.Tensor:
        # x_num: [B, D_num]
        lo = self.edges[:, :-1].unsqueeze(0)  # [1, D, n_bins]
        hi = self.edges[:, 1:].unsqueeze(0)   # [1, D, n_bins]
        width = (hi - lo).clamp(min=1e-5)
        ple = ((x_num.unsqueeze(-1) - lo) / width).clamp(0.0, 1.0)  # [B, D, n_bins]

        angles = 2.0 * math.pi * x_num.unsqueeze(-1) * self.freqs.unsqueeze(0)
        periodic = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)  # [B, D, 2*n_freq]
        feat = torch.cat([ple, periodic], dim=-1)  # [B, D, n_bins + 2*n_freq]
        out = torch.einsum("bdi,dio->bdo", feat, self.proj) + self.bias.unsqueeze(0)
        return F.relu(out)  # [B, D_num, d_embedding]


class BatchEnsembleLinear(nn.Module):
    """Parameter-efficient BatchEnsemble linear layer operating on [B, M, in_features]."""

    def __init__(self, in_features: int, out_features: int, k_ensemble: int) -> None:
        super().__init__()
        self.k = k_ensemble
        self.linear = nn.Linear(in_features, out_features, bias=False)
        self.r = nn.Parameter(torch.empty(k_ensemble, in_features))
        self.s = nn.Parameter(torch.empty(k_ensemble, out_features))
        self.bias = nn.Parameter(torch.zeros(k_ensemble, out_features))
        # TabM initialization: random +/-1 signs for R, ones for S
        with torch.no_grad():
            self.r.copy_(torch.randint(0, 2, (k_ensemble, in_features)).float() * 2.0 - 1.0)
            self.s.fill_(1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, M, in_features]
        xr = x * self.r.unsqueeze(0)
        h = self.linear(xr)
        out = h * self.s.unsqueeze(0) + self.bias.unsqueeze(0)
        return out


class MultiTaskTabM(nn.Module):
    """Multi-Task TabM predicting defect probabilities and continuous quantiles across M=32 submodels."""

    def __init__(
        self,
        bin_edges: list[np.ndarray],
        cat_cardinalities: list[int],
        n_defect_tasks: int = 4,
        n_cont_targets: int = 2,
        n_quantiles: int = 3,
        k_ensemble: int = 32,
        plr_d_embedding: int = 16,
        plr_sigma: float = 0.1,
        cat_d_embedding: int = 8,
        hidden_dims: tuple[int, ...] = (256, 256, 128),
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.k_ensemble = k_ensemble
        self.n_defect_tasks = n_defect_tasks
        self.n_cont_targets = n_cont_targets
        self.n_quantiles = n_quantiles

        self.num_emb = PLRNumericalEmbedding(bin_edges, d_embedding=plr_d_embedding, sigma=plr_sigma)
        self.cat_embs = nn.ModuleList([nn.Embedding(card, cat_d_embedding) for card in cat_cardinalities])

        in_dim = len(bin_edges) * plr_d_embedding + len(cat_cardinalities) * cat_d_embedding
        layers: list[nn.Module] = []
        prev = in_dim
        for hdim in hidden_dims:
            layers.append(BatchEnsembleLinear(prev, hdim, k_ensemble))
            layers.append(nn.SiLU())
            layers.append(nn.Dropout(dropout))
            prev = hdim
        self.trunk = nn.Sequential(*layers)
        self.latent_dim = prev

        self.cls_head = BatchEnsembleLinear(prev, n_defect_tasks, k_ensemble)
        self.quant_head = BatchEnsembleLinear(prev, n_cont_targets * n_quantiles, k_ensemble)

    def encode_inputs(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        e_num = self.num_emb(x_num).flatten(start_dim=1)
        e_cats = [emb(x_cat[:, i]) for i, emb in enumerate(self.cat_embs)]
        x = torch.cat([e_num] + e_cats, dim=1)  # [B, in_dim]
        return x.unsqueeze(1).expand(-1, self.k_ensemble, -1)  # [B, M, in_dim]

    def extract_latent(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        """Return mean ensemble latent vector [B, latent_dim] for DG (CORAL/MMD/DANN)."""
        x_rep = self.encode_inputs(x_num, x_cat)
        h = self.trunk(x_rep)
        return h.mean(dim=1)

    def forward(
        self, x_num: torch.Tensor, x_cat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_rep = self.encode_inputs(x_num, x_cat)
        h = self.trunk(x_rep)  # [B, M, D_lat]
        logits = self.cls_head(h)  # [B, M, K]
        q_raw = self.quant_head(h).view(
            x_num.shape[0], self.k_ensemble, self.n_cont_targets, self.n_quantiles
        )
        # Enforce non-crossing quantiles via cumulative softplus increments
        q0 = q_raw[..., :1]
        deltas = F.softplus(q_raw[..., 1:])
        quantiles = torch.cat([q0, q0 + torch.cumsum(deltas, dim=-1)], dim=-1)
        return logits, quantiles, h.mean(dim=1)

    @torch.no_grad()
    def predict_with_uncertainty(
        self,
        x_num: torch.Tensor,
        x_cat: torch.Tensor,
        temperatures: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Single-pass ensemble inference decomposing aleatoric vs epistemic uncertainty."""
        self.eval()
        logits, quantiles, latent = self.forward(x_num, x_cat)
        if temperatures is not None:
            logits = logits / temperatures.view(1, 1, -1).to(logits.device)
        probs_m = torch.sigmoid(logits)  # [B, M, K]
        probs_mean = probs_m.mean(dim=1)  # [B, K]

        eps = 1e-7
        p_c = probs_mean.clamp(eps, 1.0 - eps)
        total_entropy = -(p_c * torch.log(p_c) + (1.0 - p_c) * torch.log(1.0 - p_c))
        pm_c = probs_m.clamp(eps, 1.0 - eps)
        aleatoric_entropy = -(pm_c * torch.log(pm_c) + (1.0 - pm_c) * torch.log(1.0 - pm_c)).mean(dim=1)
        epistemic_mi = (total_entropy - aleatoric_entropy).clamp(min=0.0)
        epistemic_std = probs_m.std(dim=1)

        return {
            "logits_mean": logits.mean(dim=1),
            "probs_mean": probs_mean,
            "probs_members": probs_m,
            "epistemic_mi": epistemic_mi,
            "epistemic_std": epistemic_std,
            "aleatoric_entropy": aleatoric_entropy,
            "quantiles_mean": quantiles.mean(dim=1),  # [B, C, 3]
            "quantiles_epistemic_std": quantiles[:, :, :, 1].std(dim=1),  # median std [B, C]
            "latent": latent,
        }
