"""Glypton-Dendron-H2 v3 Backbone Architecture (6 DendronM2+SwiGLU + 2 Global Attn+SwiGLU)."""
from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelCfg:
    arch: str = "dendron_h2"
    vocab_size: int = 2048
    width: int = 512
    n_layers: int = 8
    n_heads: int = 8
    dendron_heads: int = 4
    global_attn_layers: Tuple[int, ...] = (2, 6)
    window: int = 128
    chunk_size: int = 64
    delays: Tuple[int, ...] = (1, 2, 4, 8)
    max_seq_len: int = 1024
    ff_dim: Optional[int] = None
    dendron_v2: bool = True
    use_triton: bool = False
    triton_ieee: bool = True
    # Controlled biophysical ablation toggles (all True = full Glypton-Dendron-H2;
    # all False = iso-parameter Plain Gated DeltaNet-H2 comparator)
    use_delays: bool = True
    use_dcaap: bool = True
    use_coincidence: bool = True
    use_ampa_nmda_init: bool = True
    tie_embeddings: bool = False

    @classmethod
    def plain_gdn_h2(cls, **overrides) -> "ModelCfg":
        """Exact iso-topology 3:1 Plain Gated DeltaNet-H2 baseline (0 biophysical primitives)."""
        kw = dict(
            arch="dendron_h2",
            use_delays=False,
            use_dcaap=False,
            use_coincidence=False,
            use_ampa_nmda_init=False,
        )
        kw.update(overrides)
        return cls(**kw)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.dtype
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv).to(orig) * self.weight


class HeadRMSNorm(nn.Module):
    """Per-head homeostatic RMSNorm on shape (B, H, T, dh)."""

    def __init__(self, n_heads: int, head_dim: int, eps: float = 1e-4, init_scale: float = 0.5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.full((1, n_heads, 1, head_dim), init_scale))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.dtype
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv).to(orig) * self.weight.to(orig)


def dendron_dcaap(z: torch.Tensor) -> torch.Tensor:
    """Biophysical non-monotonic dendritic calcium action potential activation."""
    zc = z.clamp(-12.0, 12.0)
    return torch.tanh(zc) + 0.25 * zc * torch.exp(-0.5 * zc * zc)


def build_rope_cache(max_len: int, head_dim: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=device, dtype=torch.float32) * 2.0 / head_dim))
    pos = torch.arange(max_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    T = x.shape[2]
    c = cos[:T].view(1, 1, T, -1).to(x.dtype)
    s = sin[:T].view(1, 1, T, -1).to(x.dtype)
    x0, x1 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x0 * c - x1 * s, x0 * s + x1 * c), dim=-1).flatten(-2)


def sequential_gated_deltanet(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_lam: torch.Tensor,
    beta: torch.Tensor,
    init_state: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reference exact O(1)-state sequential recurrence for verification and token-by-token decoding."""
    B, H, T, dh = q.shape
    device = q.device
    qf, kf, vf = q.float(), k.float(), v.float()
    lam = torch.exp(log_lam.float().clamp(-6.0, -1e-6))
    bf = beta.float().clamp(0.0, 1.999)
    S = torch.zeros(B, H, dh, dh, device=device, dtype=torch.float32) if init_state is None else init_state.float().clone()
    outs = []
    for t in range(T):
        kt = kf[:, :, t, :]
        vt = vf[:, :, t, :]
        qt = qf[:, :, t, :]
        lt = lam[:, :, t].unsqueeze(-1).unsqueeze(-1)
        bt = bf[:, :, t].unsqueeze(-1)
        sk = torch.matmul(S, kt.unsqueeze(-1)).squeeze(-1)
        u_t = bt * (vt - lt.squeeze(-1) * sk)
        S = lt * S + torch.matmul(u_t.unsqueeze(-1), kt.unsqueeze(-2))
        o_t = torch.matmul(S, qt.unsqueeze(-1)).squeeze(-1)
        outs.append(o_t)
    return torch.stack(outs, dim=2).to(q.dtype), S


def chunkwise_wy_gated_deltanet(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_lam: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    init_state: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Zero-cancellation chunkwise WY Gated DeltaNet via unit-lower-triangular solve_triangular.
    Supports negative Householder eigenvalues beta in (0, 2) with strict spectral contraction:
      S_t = lam_t * S_{t-1} * (I - beta_t k_t k_t^T) + beta_t v_t k_t^T,  o_t = S_t @ q_t
    """
    B, H, T, dh = q.shape
    device = q.device
    with torch.amp.autocast(device_type=device.type, enabled=False):
        qf, kf, vf = q.float(), k.float(), v.float()
        log_lf = log_lam.float().clamp(-6.0, -1e-6)
        bf = beta.float().clamp(0.0, 1.999)
        S = torch.zeros(B, H, dh, dh, device=device, dtype=torch.float32) if init_state is None else init_state.float()
        outs = []
        for start in range(0, T, chunk_size):
            end = min(start + chunk_size, T)
            C = end - start
            qc, kc, vc = qf[:, :, start:end, :], kf[:, :, start:end, :], vf[:, :, start:end, :]
            ll_c, bc = log_lf[:, :, start:end], bf[:, :, start:end]

            g = torch.cumsum(ll_c, dim=-1)
            g_end = g[:, :, -1]

            tril_inc = torch.tril(torch.ones(C, C, device=device, dtype=torch.bool), diagonal=0)
            tril_strict = torch.tril(torch.ones(C, C, device=device, dtype=torch.bool), diagonal=-1)

            diff = (g.unsqueeze(-1) - g.unsqueeze(-2)).clamp(max=0.0)
            D_inc = torch.where(tril_inc, torch.exp(diff), torch.zeros_like(diff))
            D_strict = torch.where(tril_strict, torch.exp(diff), torch.zeros_like(diff))

            kk = torch.matmul(kc, kc.transpose(-1, -2))
            eye = torch.eye(C, device=device, dtype=torch.float32).view(1, 1, C, C)
            L = eye + bc.unsqueeze(-1) * (D_strict * kk)

            exp_g = torch.exp(g)
            rhs = torch.cat([bc.unsqueeze(-1) * vc, (bc * exp_g).unsqueeze(-1) * kc], dim=-1)
            sol = torch.linalg.solve_triangular(L, rhs, upper=False, unitriangular=True)
            U_val, W_key = sol.split(dh, dim=-1)

            U = U_val - torch.matmul(W_key, S.transpose(-1, -2))
            term0 = exp_g.unsqueeze(-1) * torch.matmul(qc, S.transpose(-1, -2))
            term1 = torch.matmul(torch.matmul(qc, kc.transpose(-1, -2)) * D_inc, U)
            outs.append(term0 + term1)

            d_end = torch.exp((g_end.unsqueeze(-1) - g).clamp(max=0.0))
            S = torch.exp(g_end).unsqueeze(-1).unsqueeze(-1) * S + torch.matmul(
                (U * d_end.unsqueeze(-1)).transpose(-1, -2), kc
            )
        return torch.cat(outs, dim=2).to(q.dtype), S


class CausalDepthwiseConv4(nn.Module):
    """Strictly causal 4-tap depthwise phrase convolution initialized to identity [0, 0, 0, 1]."""

    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim, 1, 4))
        with torch.no_grad():
            self.weight[:, 0, 3] = 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = F.pad(x.transpose(1, 2), (3, 0))
        return F.conv1d(xt, self.weight, bias=None, groups=x.shape[-1]).transpose(1, 2)


class DendronM2BlockV2(nn.Module):
    """Active-dendrite Gated DeltaNet v3 block with full SwiGLU FFN."""

    def __init__(self, cfg: ModelCfg):
        super().__init__()
        d = cfg.width
        h = cfg.dendron_heads if cfg.arch in ("dendron_h2", "gdn_h2_plain") else cfg.n_heads
        self.width, self.n_heads, self.head_dim = d, h, d // h
        self.use_delays = bool(cfg.use_delays) and (cfg.arch != "gdn_h2_plain")
        self.use_dcaap = bool(cfg.use_dcaap) and (cfg.arch != "gdn_h2_plain")
        self.use_coincidence = bool(cfg.use_coincidence) and (cfg.arch != "gdn_h2_plain")
        self.use_ampa_nmda_init = bool(cfg.use_ampa_nmda_init) and (cfg.arch != "gdn_h2_plain")
        self.delays = tuple(cfg.delays) if self.use_delays else ()
        self.chunk_size = cfg.chunk_size
        self.use_triton = bool(cfg.use_triton)
        self.triton_ieee = bool(cfg.triton_ieee)
        ff_dim = int(cfg.ff_dim) if cfg.ff_dim is not None else max(64, ((int((d * 7) / 3) + 31) // 32) * 32)

        self.norm1 = RMSNorm(d)
        if self.use_delays:
            self.w_delay = nn.Parameter(torch.randn(len(self.delays), d) * (0.15 / math.sqrt(len(self.delays))))
        else:
            self.register_parameter("w_delay", None)
        self.w_qkv = nn.Linear(d, 3 * d, bias=False)
        self.conv_q = CausalDepthwiseConv4(d)
        self.conv_k = CausalDepthwiseConv4(d)
        self.conv_v = CausalDepthwiseConv4(d)

        self.w_lam = nn.Linear(d, h, bias=True)
        self.w_eta = nn.Linear(d, h, bias=True)
        if self.use_ampa_nmda_init:
            if h == 4:
                taus = torch.tensor([8.0, 64.0, 512.0, 4096.0], dtype=torch.float32)
            else:
                taus = torch.logspace(math.log10(4.0), math.log10(4500.0), h)
            self.log_A = nn.Parameter(torch.log(1.0 / (taus * math.log(2.0))))
        else:
            # Standard uniform Gated DeltaNet decay rate initialization (A_h = 1.0 -> log_A = 0.0)
            self.log_A = nn.Parameter(torch.zeros(h, dtype=torch.float32))

        self.o_norm = HeadRMSNorm(h, self.head_dim, eps=1e-4, init_scale=0.5)
        if self.use_coincidence:
            self.alpha = nn.Parameter(torch.full((h,), 0.4))
        else:
            self.register_parameter("alpha", None)
        self.w_ogate = nn.Linear(d, h, bias=True)
        self.w_o = nn.Linear(d, d, bias=False)

        self.norm2 = RMSNorm(d)
        self.w_g = nn.Linear(d, ff_dim, bias=False)
        self.w_u = nn.Linear(d, ff_dim, bias=False)
        self.w_d = nn.Linear(ff_dim, d, bias=False)

        self._init_v2_gates()
        self.last_beta_long_mean: Optional[torch.Tensor] = None

    def _init_v2_gates(self) -> None:
        with torch.no_grad():
            nn.init.normal_(self.w_lam.weight, std=0.02)
            nn.init.zeros_(self.w_lam.bias)
            nn.init.normal_(self.w_eta.weight, std=0.02)
            if self.use_ampa_nmda_init:
                b_beta = torch.tensor([-0.6, -1.6, -2.8, -4.0], dtype=torch.float32) if self.n_heads == 4 else torch.linspace(-0.4, -3.2, self.n_heads)
                self.w_eta.bias.copy_(b_beta)
            else:
                nn.init.zeros_(self.w_eta.bias)
            nn.init.normal_(self.w_ogate.weight, std=0.02)
            nn.init.constant_(self.w_ogate.bias, 1.0)

    def forward(self, x: torch.Tensor, ablate_memory: bool = False) -> torch.Tensor:
        B, T, D = x.shape
        H, dh = self.n_heads, self.head_dim
        self.last_beta_long_mean = None

        if not ablate_memory:
            xn = self.norm1(x)
            if self.use_delays and self.w_delay is not None:
                c_t = torch.zeros_like(xn)
                for k, del_k in enumerate(self.delays):
                    if del_k < T:
                        shifted = F.pad(xn[:, :-del_k, :], (0, 0, del_k, 0))
                        c_t = c_t + shifted * self.w_delay[k].view(1, 1, -1)
                u_d = xn + c_t
            else:
                u_d = xn

            q_in, k_in, v_in = self.w_qkv(u_d).chunk(3, dim=-1)
            q_c = F.silu(self.conv_q(q_in))
            k_c = F.silu(self.conv_k(k_in))
            v_conv = self.conv_v(v_in)
            if self.use_dcaap:
                if self.use_triton:
                    from .triton_wy_deltanet import triton_dcaap

                    v_c = triton_dcaap(v_conv)
                else:
                    v_c = dendron_dcaap(v_conv)
            else:
                v_c = F.silu(v_conv)

            q_raw = q_c.view(B, T, H, dh).transpose(1, 2)
            k_raw = k_c.view(B, T, H, dh).transpose(1, 2)
            v_raw = v_c.view(B, T, H, dh).transpose(1, 2)

            q_hat = q_raw * torch.rsqrt(q_raw.float().pow(2).sum(dim=-1, keepdim=True) + 1e-5).to(q_raw.dtype)
            k_hat = k_raw * torch.rsqrt(k_raw.float().pow(2).sum(dim=-1, keepdim=True) + 1e-5).to(k_raw.dtype)

            A = torch.exp(self.log_A.float().clamp(-10.0, 2.0)).view(1, H, 1)
            log_lam = -A * F.softplus(self.w_lam(u_d).float().transpose(1, 2))
            beta = 1.999 * torch.sigmoid(self.w_eta(u_d).float().transpose(1, 2))
            if self.training and self.use_ampa_nmda_init:
                self.last_beta_long_mean = beta[:, H // 2 :, :].mean()

            if self.use_triton:
                from .triton_wy_deltanet import fused_wy_gated_deltanet

                a_raw_h, _ = fused_wy_gated_deltanet(
                    q_hat, k_hat, v_raw, log_lam, beta,
                    chunk_size=self.chunk_size, use_triton=True, use_ieee=self.triton_ieee,
                )
            else:
                a_raw_h, _ = chunkwise_wy_gated_deltanet(q_hat, k_hat, v_raw, log_lam, beta, chunk_size=self.chunk_size)
            a_norm_h = self.o_norm(a_raw_h)

            if self.use_coincidence and self.alpha is not None:
                if self.use_dcaap:
                    if self.use_triton:
                        from .triton_wy_deltanet import triton_dcaap

                        basal_act = triton_dcaap(u_d)
                    else:
                        basal_act = dendron_dcaap(u_d)
                else:
                    basal_act = F.silu(u_d)
                basal_h = basal_act.view(B, T, H, dh).transpose(1, 2)
                alp = self.alpha.clamp(-2.0, 2.0).view(1, H, 1, 1)
                coinc_h = a_norm_h + alp * (basal_h * torch.tanh(a_norm_h))
            else:
                coinc_h = a_norm_h
            og = torch.sigmoid(self.w_ogate(xn)).transpose(1, 2).unsqueeze(-1)
            mem_out = (coinc_h * og).transpose(1, 2).contiguous().view(B, T, D)
            x = x + self.w_o(mem_out)

        xn2 = self.norm2(x)
        return x + self.w_d(F.silu(self.w_g(xn2)) * self.w_u(xn2))


class WindowAttnBlock(nn.Module):
    def __init__(self, cfg: ModelCfg):
        super().__init__()
        d, h = cfg.width, cfg.n_heads
        self.width, self.n_heads, self.head_dim, self.window = d, h, d // h, cfg.window
        ff_dim = int(cfg.ff_dim) if cfg.ff_dim is not None else max(64, ((int((d * 7) / 3) + 31) // 32) * 32)
        self.norm1 = RMSNorm(d)
        self.w_qkv = nn.Linear(d, 3 * d, bias=False)
        self.w_o = nn.Linear(d, d, bias=False)
        self.norm2 = RMSNorm(d)
        self.w_g = nn.Linear(d, ff_dim, bias=False)
        self.w_u = nn.Linear(d, ff_dim, bias=False)
        self.w_d = nn.Linear(ff_dim, d, bias=False)
        self._mask_cache: Dict[Tuple[int, torch.device], torch.Tensor] = {}

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, ablate_attn: bool = False) -> torch.Tensor:
        B, T, D = x.shape
        H, dh = self.n_heads, self.head_dim
        if not ablate_attn:
            xn = self.norm1(x)
            qkv = self.w_qkv(xn).view(B, T, 3, H, dh)
            q = apply_rope(qkv[:, :, 0].transpose(1, 2), cos, sin)
            k = apply_rope(qkv[:, :, 1].transpose(1, 2), cos, sin)
            v = qkv[:, :, 2].transpose(1, 2)
            if self.window >= T:
                ctx = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                key = (T, x.device)
                mask = self._mask_cache.get(key)
                if mask is None:
                    idx = torch.arange(T, device=x.device)
                    diff = idx.unsqueeze(1) - idx.unsqueeze(0)
                    mask = (diff >= 0) & (diff < self.window)
                    self._mask_cache[key] = mask
                ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            x = x + self.w_o(ctx.transpose(1, 2).contiguous().view(B, T, D))
        xn2 = self.norm2(x)
        return x + self.w_d(F.silu(self.w_g(xn2)) * self.w_u(xn2))


class GlyptonDualBackboneV2(nn.Module):
    """6+2 Hybrid Active-Dendrite Language Model (0.25x KV-cache) or 8G Transformer comparator."""

    def __init__(self, cfg: ModelCfg):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.width)
        layers = []
        global_set = set(cfg.global_attn_layers)
        for i in range(cfg.n_layers):
            if cfg.arch in ("dendron_h2", "gdn_h2_plain"):
                if i in global_set:
                    gcfg = ModelCfg(**{**asdict(cfg), "window": max(cfg.window, cfg.max_seq_len)})
                    layers.append(WindowAttnBlock(gcfg))
                else:
                    layers.append(DendronM2BlockV2(cfg))
            elif cfg.arch == "hybrid_dendron":
                layers.append(DendronM2BlockV2(cfg) if i % 2 == 0 else WindowAttnBlock(cfg))
            elif cfg.arch == "dendron_m2":
                layers.append(DendronM2BlockV2(cfg))
            else:
                tcfg = ModelCfg(**{**asdict(cfg), "window": max(cfg.window, cfg.max_seq_len)})
                layers.append(WindowAttnBlock(tcfg))
        self.layers = nn.ModuleList(layers)
        self.out_norm = RMSNorm(cfg.width)
        self.lm_head = nn.Linear(cfg.width, cfg.vocab_size, bias=not cfg.tie_embeddings)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed.weight
        cos, sin = build_rope_cache(max(cfg.max_seq_len * 2, 4096), cfg.width // cfg.n_heads, torch.device("cpu"))
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def kv_cache_layers(self) -> int:
        return sum(1 for lay in self.layers if isinstance(lay, WindowAttnBlock))

    def dendron_layers(self) -> int:
        return sum(1 for lay in self.layers if isinstance(lay, DendronM2BlockV2))

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def weights_sha256(self) -> str:
        h = hashlib.sha256()
        for k in sorted(self.state_dict().keys()):
            h.update(k.encode())
            h.update(self.state_dict()[k].detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    def long_write_sparsity_loss(self) -> torch.Tensor:
        vals = [lay.last_beta_long_mean for lay in self.layers if isinstance(lay, DendronM2BlockV2) and lay.last_beta_long_mean is not None]
        if not vals:
            return torch.tensor(0.0, device=self.embed.weight.device)
        return torch.stack(vals).mean()

    @torch.no_grad()
    def gate_telemetry(self) -> Dict:
        out = {}
        for idx, lay in enumerate(self.layers):
            if isinstance(lay, DendronM2BlockV2):
                A = torch.exp(lay.log_A.float().clamp(-10.0, 2.0))
                eff_tau = (1.0 / (A * F.softplus(lay.w_lam.bias.float()))).cpu().tolist()
                beta_b = (1.999 * torch.sigmoid(lay.w_eta.bias.float())).cpu().tolist()
                out[f"L{idx}"] = {
                    "tau_base": [round(x, 1) for x in eff_tau],
                    "beta_base": [round(x, 3) for x in beta_b],
                    "o_norm_rms": round(float(lay.o_norm.weight.float().pow(2).mean().sqrt().item()), 3),
                }
        return out

    def forward(
        self,
        tokens: torch.Tensor,
        ablate_memory: bool = False,
        ablate_global_attn: bool = False,
        return_hidden: bool = False,
    ):
        x = self.embed(tokens)
        for lay in self.layers:
            if isinstance(lay, DendronM2BlockV2):
                x = lay(x, ablate_memory=ablate_memory)
            else:
                x = lay(x, self.rope_cos, self.rope_sin, ablate_attn=ablate_global_attn)
        h_norm = self.out_norm(x)
        logits = self.lm_head(h_norm)
        return (logits, h_norm) if return_hidden else logits
