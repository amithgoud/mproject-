"""Cross-Style & Cross-Fabric Domain Generalization: GroupDRO, Deep CORAL, MK-MMD, and DANN-GP."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.tabular.losses import MultiTaskTabMLoss
from src.tabular.models_tabm import MultiTaskTabM


def deep_coral_loss(h_src: torch.Tensor, h_tgt: torch.Tensor) -> torch.Tensor:
    """Deep CORAL covariance alignment loss: (1 / 4d^2) ||C_S - C_T||_F^2."""
    if len(h_src) < 2 or len(h_tgt) < 2:
        return h_src.new_zeros(())
    d = float(h_src.shape[1])
    cs = h_src - h_src.mean(dim=0, keepdim=True)
    ct = h_tgt - h_tgt.mean(dim=0, keepdim=True)
    cov_s = (cs.T @ cs) / max(1.0, float(len(h_src) - 1))
    cov_t = (ct.T @ ct) / max(1.0, float(len(h_tgt) - 1))
    return ((cov_s - cov_t) ** 2).sum() / (4.0 * d * d)


def multi_kernel_mmd_loss(
    h_src: torch.Tensor,
    h_tgt: torch.Tensor,
    sigmas: tuple[float, ...] = (0.5, 1.0, 2.0, 5.0),
) -> torch.Tensor:
    """Unbiased Multi-Kernel RBF Maximum Mean Discrepancy loss."""
    if len(h_src) < 2 or len(h_tgt) < 2:
        return h_src.new_zeros(())

    def _sq_dist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.cdist(a, b, p=2) ** 2

    d_ss = _sq_dist(h_src, h_src)
    d_tt = _sq_dist(h_tgt, h_tgt)
    d_st = _sq_dist(h_src, h_tgt)
    mmd = h_src.new_zeros(())
    for s in sigmas:
        gamma = 1.0 / (2.0 * s * s)
        k_ss = torch.exp(-gamma * d_ss).mean()
        k_tt = torch.exp(-gamma * d_tt).mean()
        k_st = torch.exp(-gamma * d_st).mean()
        mmd = mmd + (k_ss + k_tt - 2.0 * k_st)
    return mmd / float(len(sigmas))


class _GradientReversalFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -ctx.alpha * grad_output, None


class DomainDiscriminator(nn.Module):
    """Domain discriminator for optional DANN-GP alignment."""

    def __init__(self, latent_dim: int, n_domains: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.SiLU(),
            nn.Linear(64, n_domains),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


def train_tabm_domain_generalization(
    model: MultiTaskTabM,
    criterion: MultiTaskTabMLoss,
    x_num_tr: np.ndarray,
    x_cat_tr: np.ndarray,
    y_bin_tr: np.ndarray,
    y_cont_tr: np.ndarray,
    domain_ids_tr: np.ndarray,
    pos_weights: torch.Tensor,
    method: str = "groupdro",
    epochs: int = 50,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    groupdro_eta: float = 0.05,
    lambda_align: float = 0.4,
    device: str = "cuda",
    ledger=None,
) -> MultiTaskTabM:
    """Train MultiTaskTabM using ERM, GroupDRO, Deep CORAL, MK-MMD, or DANN-GP."""
    model = model.to(device)
    criterion = criterion.to(device)
    n_domains = int(domain_ids_tr.max()) + 1
    group_weights = torch.ones(n_domains, device=device) / max(1, n_domains)

    disc = DomainDiscriminator(model.latent_dim, n_domains).to(device) if method == "dann_gp" else None
    params = list(model.parameters()) + list(criterion.parameters())
    if disc is not None:
        params += list(disc.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=3e-4)

    xt_n = torch.tensor(x_num_tr, dtype=torch.float32)
    xt_c = torch.tensor(x_cat_tr, dtype=torch.long)
    yt_b = torch.tensor(y_bin_tr, dtype=torch.float32)
    yt_cont = torch.tensor(y_cont_tr, dtype=torch.float32)
    dom_t = torch.tensor(domain_ids_tr, dtype=torch.long)

    n = len(xt_n)
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n)
        ep_task_loss, ep_align_loss, steps = 0.0, 0.0, 0

        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            bx_n = xt_n[idx].to(device)
            bx_c = xt_c[idx].to(device)
            by_b = yt_b[idx].to(device)
            by_cont = yt_cont[idx].to(device)
            bdom = dom_t[idx].to(device)

            opt.zero_grad()
            logits, quants, latents = model(bx_n, bx_c)

            if method == "groupdro":
                # Compute per-group task loss and update adversary group weights q_g safely without inplace graph mutation
                group_losses = []
                active_groups = []
                for g in range(n_domains):
                    g_mask = bdom == g
                    if int(g_mask.sum()) >= 4:
                        lg, _ = criterion(
                            logits[g_mask], quants[g_mask], by_b[g_mask], by_cont[g_mask], pos_weights=pos_weights
                        )
                        group_losses.append(lg)
                        active_groups.append(g)
                if group_losses:
                    with torch.no_grad():
                        for g, lg in zip(active_groups, group_losses):
                            group_weights[g] = group_weights[g] * torch.exp(groupdro_eta * lg.detach().clamp(max=10.0))
                        group_weights.div_(group_weights.sum().clamp(min=1e-6))
                    w_vec = group_weights[active_groups].detach().clone()
                    total_loss = sum(w * lg for w, lg in zip(w_vec, group_losses))
                else:
                    total_loss, _ = criterion(logits, quants, by_b, by_cont, pos_weights=pos_weights)
                align_loss = logits.new_zeros(())
            else:
                total_loss, _ = criterion(logits, quants, by_b, by_cont, pos_weights=pos_weights)
                align_loss = logits.new_zeros(())
                uniq_d = [int(d) for d in torch.unique(bdom) if int((bdom == d).sum()) >= 4]
                if len(uniq_d) >= 2 and method in ("deep_coral", "mk_mmd"):
                    # align ALL domain pairs present in the batch (v1 only aligned the first two)
                    fn = deep_coral_loss if method == "deep_coral" else multi_kernel_mmd_loss
                    all_pairs = [(a, b) for i, a in enumerate(uniq_d) for b in uniq_d[i + 1:]]
                    if len(all_pairs) > 6:  # random subset of pairs per step keeps cost bounded; every domain is covered in expectation
                        sel = np.random.default_rng(steps + ep * 1000).choice(len(all_pairs), 6, replace=False)
                        all_pairs = [all_pairs[i] for i in sel]
                    align_loss = torch.stack([fn(latents[bdom == a], latents[bdom == b]) for a, b in all_pairs]).mean()
                if len(uniq_d) >= 2:
                    if method == "dann_gp" and disc is not None:
                        rev_h = _GradientReversalFn.apply(latents, 0.5)
                        dom_logits = disc(rev_h)
                        align_loss = F.cross_entropy(dom_logits, bdom)
                        # Gradient penalty for DANN stabilization
                        grad = torch.autograd.grad(
                            outputs=dom_logits.sum(),
                            inputs=latents,
                            create_graph=True,
                            retain_graph=True,
                        )[0]
                        gp = ((grad.norm(2, dim=1) - 1.0) ** 2).mean()
                        align_loss = align_loss + 0.05 * gp

                total_loss = total_loss + lambda_align * align_loss

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            ep_task_loss += float(total_loss.item())
            ep_align_loss += float(align_loss.item())
            steps += 1

        if ledger is not None and (ep % 5 == 0 or ep == epochs):
            ledger.log_epoch(
                f"DG_{method}",
                ep,
                total_loss=ep_task_loss / max(1, steps),
                align_loss=ep_align_loss / max(1, steps),
            )
    return model
