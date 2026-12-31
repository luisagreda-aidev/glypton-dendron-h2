"""MuonHybridOpt: Polar-Express orthogonalized matrix updates paired with AdamW."""
from __future__ import annotations

import math
import torch
import torch.distributed as dist
import torch.nn as nn


@torch.no_grad()
def polar_express_tensor(mat: torch.Tensor, n_iters: int = 4) -> torch.Tensor:
    orig = mat.dtype
    X = mat.float()
    X = X / (X.norm() + 1e-7)
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    for it in range(n_iters):
        A = X @ X.T
        if it + 1 < n_iters:
            a, b, c = 3.4445, -4.7750, 2.0315
        else:
            a, b, c = 1.8750, -1.2500, 0.3750
        X = a * X + (b * A + c * (A @ A)) @ X
    if transposed:
        X = X.T
    return X.to(orig)


class MuonHybridOpt:
    def __init__(self, model: nn.Module, lr: float = 3.5e-4, wd: float = 0.01):
        self.lr, self.wd = lr, wd
        self.mat_params, self.vec_params, self.buf = [], [], {}
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim == 2 and min(p.shape) >= 32 and "embed" not in name and "lm_head" not in name:
                self.mat_params.append(p)
                self.buf[id(p)] = torch.zeros_like(p, dtype=torch.float32)
            else:
                self.vec_params.append(p)
        self.adamw = torch.optim.AdamW(self.vec_params, lr=lr, betas=(0.9, 0.95), weight_decay=wd)

    def zero_grad(self) -> None:
        self.adamw.zero_grad(set_to_none=True)
        for p in self.mat_params:
            p.grad = None

    def set_lr(self, lr: float) -> None:
        self.lr = lr
        for g in self.adamw.param_groups:
            g["lr"] = lr

    def reset_buffers(self) -> None:
        for b in self.buf.values():
            b.zero_()

    @torch.no_grad()
    def step(self, scaler=None, ddp_active: bool = False) -> bool:
        finite_ok = 1.0
        for p in self.mat_params:
            if p.grad is not None and not torch.isfinite(p.grad).all():
                finite_ok = 0.0
                break
        if finite_ok > 0.5:
            for p in self.vec_params:
                if p.grad is not None and not torch.isfinite(p.grad).all():
                    finite_ok = 0.0
                    break
        if ddp_active:
            flag = torch.tensor([finite_ok], device=self.mat_params[0].device)
            dist.all_reduce(flag, op=dist.ReduceOp.MIN)
            finite_ok = float(flag.item())

        if scaler is not None:
            scaler.step(self.adamw)
            if finite_ok < 0.5:
                return False
        else:
            if finite_ok < 0.5:
                return False
            self.adamw.step()

        lr_m = self.lr * 2.5
        for p in self.mat_params:
            if p.grad is None:
                continue
            g = p.grad.float()
            b = self.buf[id(p)]
            b.mul_(0.95).add_(g)
            u = polar_express_tensor(g + 0.95 * b, n_iters=4)
            scale = math.sqrt(max(1.0, p.shape[0] / max(1, p.shape[1])))
            p.data.mul_(1.0 - self.lr * self.wd).add_(u.to(p.dtype), alpha=-lr_m * scale)
        return True
