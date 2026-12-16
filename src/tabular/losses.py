"""Multi-task imbalanced classification and quantile regression losses for TabM and baselines."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalBCEWithLogitsLoss(nn.Module):
    """Binary focal loss with positive-class weighting and optional missing-task masking."""

    def __init__(self, gamma: float = 2.0) -> None:
        super().__init__()
        self.gamma = gamma

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        pos_weight: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=pos_weight, reduction="none"
        )
        if self.gamma <= 0.0:
            if mask is not None:
                return (bce * mask).sum() / mask.sum().clamp(min=1.0)
            return bce.mean()
        probs = torch.sigmoid(logits)
        pt = probs * targets + (1.0 - probs) * (1.0 - targets)
        focal = ((1.0 - pt).clamp(min=1e-6) ** self.gamma) * bce
        if mask is not None:
            focal = focal * mask
            return focal.sum() / mask.sum().clamp(min=1.0)
        return focal.mean()


class PinballQuantileLoss(nn.Module):
    """Pinball loss across multiple quantiles for Conformalized Quantile Regression (CQR)."""

    def __init__(self, quantiles: tuple[float, ...] = (0.05, 0.50, 0.95)) -> None:
        super().__init__()
        self.register_buffer("quantiles", torch.tensor(quantiles, dtype=torch.float32))

    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # preds: [..., Q], targets: [...]
        diff = targets.unsqueeze(-1) - preds
        q = self.quantiles.view(*([1] * (preds.ndim - 1)), -1).to(preds.device, preds.dtype)
        loss = torch.maximum(q * diff, (q - 1.0) * diff)
        return loss.mean()


class MultiTaskTabMLoss(nn.Module):
    """Member-averaged multi-task BCE (focal only if gamma>0) + pinball quantile loss with FIXED task weights.

    v2: the Kendall-style learned log-variance weighting was removed (it saturated at its clamp because focal losses are
    tiny, producing negative total losses and a ~27x gradient inflation). pos_weight is optional and OFF by default
    because it shifts the logit intercept and hurts calibration (we recalibrate with Venn-Abers instead).
    """

    def __init__(
        self,
        n_defect_tasks: int = 4,
        quantiles: tuple[float, ...] = (0.05, 0.50, 0.95),
        focal_gamma: float = 0.0,
        cont_weight: float = 0.2,
    ) -> None:
        super().__init__()
        self.n_defect_tasks = n_defect_tasks
        self.cont_weight = cont_weight
        self.focal = FocalBCEWithLogitsLoss(gamma=focal_gamma)
        self.pinball = PinballQuantileLoss(quantiles=quantiles)

    def forward(
        self,
        member_logits: torch.Tensor,  # [B, M, K]
        member_quantiles: torch.Tensor,  # [B, M, C, Q]
        y_bin: torch.Tensor,  # [B, K]
        y_cont: torch.Tensor,  # [B, C]
        pos_weights: torch.Tensor | None = None,  # [K]
        task_mask: torch.Tensor | None = None,  # [B, K]
    ) -> tuple[torch.Tensor, dict[str, float]]:
        bsz, n_members, n_tasks = member_logits.shape
        total_cls_loss = member_logits.new_zeros(())
        per_task = []
        for k in range(n_tasks):
            pw_k = pos_weights[k] if pos_weights is not None else None
            mk = task_mask[:, k].unsqueeze(1).expand(bsz, n_members) if task_mask is not None else None
            yk = y_bin[:, k].unsqueeze(1).expand(bsz, n_members)
            lk = self.focal(member_logits[:, :, k], yk, pos_weight=pw_k, mask=mk)
            total_cls_loss = total_cls_loss + lk / n_tasks
            per_task.append(float(lk.detach().item()))
        y_cont_exp = y_cont.unsqueeze(1).expand(bsz, n_members, y_cont.shape[1])
        cont_loss = self.pinball(member_quantiles, y_cont_exp)
        total = total_cls_loss + self.cont_weight * cont_loss
        breakdown = {f"task_{k}_loss": v for k, v in enumerate(per_task)}
        breakdown["cls_loss"] = float(total_cls_loss.detach().item())
        breakdown["cont_pinball"] = float(cont_loss.detach().item())
        breakdown["total_loss"] = float(total.detach().item())
        return total, breakdown
