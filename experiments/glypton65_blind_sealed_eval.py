#!/usr/bin/env python3
"""
Glypton 6.5 (Paper II) — SINGLE OFFICIAL BLIND SEALED EVALUATION (2x Tesla T4)
==============================================================================
Evaluates the four frozen from-scratch checkpoints (Track F 85M & Track G 180M:
Dendron-H2 v3 [6+2, 0.25x KV] vs. Transformer-25M [8G, 1.00x KV]) ONCE AND ONLY
ONCE on the completely untouched sealed test sets:
  1. banco_mara_nilo_v2_sellado.json (3,500 pairs = 7,000 items across 6 families,
     including 500 pairs each at d16, d64, d256, d1024 and 250 absent-info pairs)
  2. wiki_test.txt (4.20 MB, 1,576 held-out Wikipedia ES articles — 100% of blocks)
  3. relatos_test.txt (1.80 MB — 100% of blocks)
  4. explicaciones_test.txt (203 KB — 100% of blocks)
  5. Dual Causal Ablation on BOTH 85M and 180M Dendron-H2 v3 models:
       - ablate_memory=True (mute all 6 DendronM2 layers)
       - ablate_global_attn=True (mute both Global Attention layers -> 0 attention!)
  6. Phase-2 0-BP Continual Learning Sealed-Test Drift & SHA-256 Immutability Audit
  7. Exact Paired Statistical Significance (two-sided exact McNemar p-values +
     95% Wilson CIs) comparing Dendron-H2 v3 vs. Transformer-25M on identical pairs
  8. Real Tesla T4 CUDA KV-Cache Memory & Throughput Scaling Benchmark (L=128..4096)

ZERO training, ZERO hyperparameter tuning, ZERO peeking. Cryptographic SHA-256 ledger
of all sealed inputs and frozen checkpoints is embedded in resultados_blind_sealed_eval.json.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. Exact Lossless Byte-Level BPE-2048 Tokenizer (verbatim from Track F / G)
# =============================================================================
_PUNCT_BYTES = set(b".,;:!?()[]{}\"'/-")
_NL_BYTES = {10, 13}
_SP_BYTES = {32, 9}


def _pretokenize_bytes(data: bytes) -> List[bytes]:
    n = len(data)
    if n == 0:
        return []
    out: List[bytes] = []
    i = 0
    while i < n:
        b = data[i]
        if b in _NL_BYTES or b in _PUNCT_BYTES:
            out.append(data[i : i + 1])
            i += 1
        elif b in _SP_BYTES:
            s = i
            i += 1
            if i < n and data[i] not in _NL_BYTES and data[i] not in _PUNCT_BYTES and data[i] not in _SP_BYTES:
                while i < n and data[i] not in _NL_BYTES and data[i] not in _PUNCT_BYTES and data[i] not in _SP_BYTES:
                    i += 1
            out.append(data[s:i])
        else:
            s = i
            i += 1
            while i < n and data[i] not in _NL_BYTES and data[i] not in _PUNCT_BYTES and data[i] not in _SP_BYTES:
                i += 1
            out.append(data[s:i])
    return out


class ByteBpeTokenizer:
    def __init__(self, json_path: Path):
        cfg = json.loads(Path(json_path).read_text(encoding="utf-8"))
        self.vocab_size = int(cfg["vocab_size"])
        sp = cfg.get("special_tokens", {})
        self.bos_id = sp.get("<BOS>", 256)
        self.eos_id = sp.get("<EOS>", 257)
        self.pretok = cfg.get("pretokenizer", "") == "ascii_space_prefix_punct_v1"
        self.id_to_bytes = [b""] * self.vocab_size
        for b in range(256):
            self.id_to_bytes[b] = bytes([b])
        self.merge_rank: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for rank, triple in enumerate(cfg.get("merges", [])):
            a, b, mid = int(triple[0]), int(triple[1]), int(triple[2])
            self.merge_rank[(a, b)] = (rank, mid)
            self.id_to_bytes[mid] = self.id_to_bytes[a] + self.id_to_bytes[b]
        self.token_byte_lens = np.array([len(x) for x in self.id_to_bytes], dtype=np.int32)
        self._chunk_cache: Dict[bytes, List[int]] = {}

    def _encode_chunk(self, chunk: bytes) -> List[int]:
        cached = self._chunk_cache.get(chunk)
        if cached is not None:
            return cached
        ids = list(chunk)
        mr = self.merge_rank
        while len(ids) >= 2:
            best_rank, best_pair, best_new = 10**9, None, -1
            for i in range(len(ids) - 1):
                r = mr.get((ids[i], ids[i + 1]))
                if r is not None and r[0] < best_rank:
                    best_rank, best_pair, best_new = r[0], (ids[i], ids[i + 1]), r[1]
            if best_pair is None:
                break
            a, b = best_pair
            nxt, i, n = [], 0, len(ids)
            while i < n:
                if i + 1 < n and ids[i] == a and ids[i + 1] == b:
                    nxt.append(best_new)
                    i += 2
                else:
                    nxt.append(ids[i])
                    i += 1
            ids = nxt
        if len(self._chunk_cache) < 500_000:
            self._chunk_cache[chunk] = ids
        return ids

    def encode(self, text: str) -> List[int]:
        raw = text.encode("utf-8", errors="replace")
        if not raw:
            return []
        out: List[int] = []
        if self.pretok:
            for ch in _pretokenize_bytes(raw):
                out.extend(self._encode_chunk(ch))
        else:
            out.extend(self._encode_chunk(raw))
        return out

    def encode_doc(self, text: str, add_bos: bool = True, add_eos: bool = True) -> List[int]:
        out: List[int] = []
        if add_bos and self.bos_id is not None:
            out.append(self.bos_id)
        out.extend(self.encode(text))
        if add_eos and self.eos_id is not None:
            out.append(self.eos_id)
        return out


def split_raw_docs(text: str) -> List[str]:
    for sep in ("\n<EOS>\n", "\n<DOC>\n", "\n<|endoftext|>\n"):
        if sep in text:
            return [d.strip() for d in text.split(sep) if len(d.strip()) > 20]
    return [d.strip() for d in text.split("\n\n") if len(d.strip()) > 20]


# =============================================================================
# 2. Exact Architecture (verbatim from Track F / Track G)
# =============================================================================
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
    dendron_v2: bool = True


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
    zc = z.clamp(-12.0, 12.0)
    return torch.tanh(zc) + 0.25 * zc * torch.exp(-0.5 * zc * zc)


def build_rope_cache(max_len: int, head_dim: int, device: torch.device):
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


def chunkwise_wy_gated_deltanet(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    log_lam: torch.Tensor, beta: torch.Tensor,
    chunk_size: int = 64, init_state: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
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
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim, 1, 4))
        with torch.no_grad():
            self.weight[:, 0, 3] = 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = F.pad(x.transpose(1, 2), (3, 0))
        return F.conv1d(xt, self.weight, bias=None, groups=x.shape[-1]).transpose(1, 2)


class DendronM2BlockV2(nn.Module):
    def __init__(self, cfg: ModelCfg):
        super().__init__()
        d = cfg.width
        h = cfg.dendron_heads if cfg.arch == "dendron_h2" else cfg.n_heads
        self.width, self.n_heads, self.head_dim = d, h, d // h
        self.delays, self.chunk_size = tuple(cfg.delays), cfg.chunk_size
        ff_dim = max(64, ((int((d * 7) / 3) + 31) // 32) * 32)

        self.norm1 = RMSNorm(d)
        self.w_delay = nn.Parameter(torch.randn(len(self.delays), d) * (0.15 / math.sqrt(len(self.delays))))
        self.w_qkv = nn.Linear(d, 3 * d, bias=False)
        self.conv_q = CausalDepthwiseConv4(d)
        self.conv_k = CausalDepthwiseConv4(d)
        self.conv_v = CausalDepthwiseConv4(d)

        self.w_lam = nn.Linear(d, h, bias=True)
        self.w_eta = nn.Linear(d, h, bias=True)
        taus = torch.tensor([8.0, 64.0, 512.0, 4096.0], dtype=torch.float32) if h == 4 else torch.logspace(math.log10(4.0), math.log10(4500.0), h)
        self.log_A = nn.Parameter(torch.log(1.0 / (taus * math.log(2.0))))

        self.o_norm = HeadRMSNorm(h, self.head_dim, eps=1e-4, init_scale=0.5)
        self.alpha = nn.Parameter(torch.full((h,), 0.4))
        self.w_ogate = nn.Linear(d, h, bias=True)
        self.w_o = nn.Linear(d, d, bias=False)

        self.norm2 = RMSNorm(d)
        self.w_g = nn.Linear(d, ff_dim, bias=False)
        self.w_u = nn.Linear(d, ff_dim, bias=False)
        self.w_d = nn.Linear(ff_dim, d, bias=False)

    def forward(self, x: torch.Tensor, ablate_memory: bool = False) -> torch.Tensor:
        B, T, D = x.shape
        H, dh = self.n_heads, self.head_dim
        if not ablate_memory:
            xn = self.norm1(x)
            c_t = torch.zeros_like(xn)
            for k, del_k in enumerate(self.delays):
                if del_k < T:
                    shifted = F.pad(xn[:, :-del_k, :], (0, 0, del_k, 0))
                    c_t = c_t + shifted * self.w_delay[k].view(1, 1, -1)
            u_d = xn + c_t

            q_in, k_in, v_in = self.w_qkv(u_d).chunk(3, dim=-1)
            q_c = F.silu(self.conv_q(q_in))
            k_c = F.silu(self.conv_k(k_in))
            v_c = dendron_dcaap(self.conv_v(v_in))

            q_raw = q_c.view(B, T, H, dh).transpose(1, 2)
            k_raw = k_c.view(B, T, H, dh).transpose(1, 2)
            v_raw = v_c.view(B, T, H, dh).transpose(1, 2)

            q_hat = q_raw * torch.rsqrt(q_raw.float().pow(2).sum(dim=-1, keepdim=True) + 1e-5).to(q_raw.dtype)
            k_hat = k_raw * torch.rsqrt(k_raw.float().pow(2).sum(dim=-1, keepdim=True) + 1e-5).to(k_raw.dtype)

            A = torch.exp(self.log_A.float().clamp(-10.0, 2.0)).view(1, H, 1)
            log_lam = -A * F.softplus(self.w_lam(u_d).float().transpose(1, 2))
            beta = 1.999 * torch.sigmoid(self.w_eta(u_d).float().transpose(1, 2))

            a_raw_h, _ = chunkwise_wy_gated_deltanet(q_hat, k_hat, v_raw, log_lam, beta, chunk_size=self.chunk_size)
            a_norm_h = self.o_norm(a_raw_h)

            basal_h = dendron_dcaap(u_d).view(B, T, H, dh).transpose(1, 2)
            alp = self.alpha.clamp(-2.0, 2.0).view(1, H, 1, 1)
            coinc_h = a_norm_h + alp * (basal_h * torch.tanh(a_norm_h))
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
        ff_dim = max(64, ((int((d * 7) / 3) + 31) // 32) * 32)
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
    def __init__(self, cfg: ModelCfg):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.width)
        layers = []
        global_set = set(cfg.global_attn_layers)
        for i in range(cfg.n_layers):
            if cfg.arch == "dendron_h2":
                if i in global_set:
                    gcfg = ModelCfg(**{**asdict(cfg), "window": max(cfg.window, cfg.max_seq_len)})
                    layers.append(WindowAttnBlock(gcfg))
                else:
                    layers.append(DendronM2BlockV2(cfg))
            else:
                tcfg = ModelCfg(**{**asdict(cfg), "window": max(cfg.window, cfg.max_seq_len)})
                layers.append(WindowAttnBlock(tcfg))
        self.layers = nn.ModuleList(layers)
        self.out_norm = RMSNorm(cfg.width)
        self.lm_head = nn.Linear(cfg.width, cfg.vocab_size, bias=True)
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

    def forward(self, tokens: torch.Tensor, ablate_memory: bool = False, ablate_global_attn: bool = False, return_hidden: bool = False):
        x = self.embed(tokens)
        for lay in self.layers:
            if isinstance(lay, DendronM2BlockV2):
                x = lay(x, ablate_memory=ablate_memory)
            else:
                x = lay(x, self.rope_cos, self.rope_sin, ablate_attn=ablate_global_attn)
        h_norm = self.out_norm(x)
        logits = self.lm_head(h_norm)
        return (logits, h_norm) if return_hidden else logits


class Phase2BankV2:
    def __init__(self, width: int, vocab_size: int, dev: torch.device):
        self.width, self.vocab_size, self.feat_dim, self.dev = width, vocab_size, 2 * width + 1, dev
        self.tau_gate, self.ema_decay, self.plateau_decay, self.min_ctx, self.gain = 0.36, 0.88, 0.85, 3, 2.6
        self.mu_h = torch.zeros(width, device=dev)
        self.mu_e = torch.zeros(width, device=dev)
        self.sig_h, self.sig_e = 0.25, 0.25
        self.comps: List[Dict] = []

    @torch.no_grad()
    def _apical(self, hf: torch.Tensor, ef: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        he, ee = torch.empty_like(hf), torch.empty_like(ef)
        hc, ec = hf[0], ef[0]
        he[0], ee[0] = hc, ec
        for t in range(1, hf.shape[0]):
            hc = self.ema_decay * hc + (1.0 - self.ema_decay) * hf[t]
            ec = self.ema_decay * ec + (1.0 - self.ema_decay) * ef[t]
            he[t], ee[t] = hc, ec
        dh, de = he - self.mu_h, ee - self.mu_e
        ih = torch.rsqrt(dh.pow(2).sum(-1, keepdim=True) + max(0.15, 0.75 * self.sig_h) ** 2)
        ie = torch.rsqrt(de.pow(2).sum(-1, keepdim=True) + max(0.15, 0.75 * self.sig_e) ** 2)
        ap = torch.cat([0.65 * dh * ih, 0.76 * de * ie], dim=-1)
        hh = hf * torch.rsqrt(hf.pow(2).sum(-1, keepdim=True) + 1e-5)
        return ap, hh

    @torch.no_grad()
    def _psi(self, comp: Dict, hh: torch.Tensor) -> torch.Tensor:
        return torch.cat([hh, dendron_dcaap(1.5 * hh * comp["signs"]), torch.full(hh.shape[:-1] + (1,), 0.5, device=self.dev)], dim=-1)

    @torch.no_grad()
    def forward_combined(self, base: GlyptonDualBackboneV2, seq_ids: List[int]) -> torch.Tensor:
        inp = torch.tensor(seq_ids, dtype=torch.long, device=self.dev).unsqueeze(0)
        bl, h = base(inp, return_hidden=True)
        emb = base.embed(inp)
        lg = bl[0].float()
        if not self.comps:
            return lg
        ap, hh = self._apical(h[0].float(), emb[0].float())
        brs, owners = [], []
        for idx, c in enumerate(self.comps):
            brs.append(c["branches"])
            owners.extend([idx] * c["branches"].shape[0])
        sims = ap @ torch.cat(brs, dim=0).T
        bvals, bcols = sims.max(dim=-1)
        latched_comp: Optional[int] = None
        plateau_g: float = 0.0
        for t in range(lg.shape[0]):
            w = min(1.0, (t + 1) / self.min_ctx)
            s = float(bvals[t].item())
            cid = owners[int(bcols[t].item())]
            if s > self.tau_gate:
                g_raw = min(1.0, ((s - self.tau_gate) / (1.0 - self.tau_gate)) * self.gain) * w
                if latched_comp == cid:
                    plateau_g = max(g_raw, self.plateau_decay * plateau_g)
                else:
                    latched_comp, plateau_g = cid, g_raw
            else:
                plateau_g *= self.plateau_decay
                if plateau_g < 0.15:
                    plateau_g, latched_comp = 0.0, None
            if latched_comp is not None and plateau_g > 0.0:
                c = self.comps[latched_comp]
                lg[t] = lg[t] + plateau_g * (c["U"] @ self._psi(c, hh[t]))
        return lg

    @torch.no_grad()
    def eval_docs_bpb(self, base: GlyptonDualBackboneV2, docs_tok: List[List[int]], tok: ByteBpeTokenizer, max_tokens: int = 32_768) -> Dict:
        nats, nbytes, nt = 0.0, 0, 0
        for seq in docs_tok:
            if nt >= max_tokens or len(seq) < 2:
                continue
            seq = seq[:256]
            lg = self.forward_combined(base, seq[:-1])
            tgts = seq[1:]
            nats += float(F.cross_entropy(lg, torch.tensor(tgts, device=self.dev), reduction="sum").item())
            nbytes += int(tok.token_byte_lens[tgts].sum())
            nt += len(tgts)
        return {"bpb": round((nats / math.log(2.0)) / max(1, nbytes), 6), "tokens": nt, "bytes": nbytes}


# =============================================================================
# 3. Exact Statistics (Wilson 95% CI & Exact Two-Sided McNemar Test)
# =============================================================================
def wilson_ci95(k: int, n: int) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def exact_mcnemar(a_ok: List[bool], b_ok: List[bool]) -> Dict:
    """Exact two-sided binomial McNemar test comparing model A vs model B on identical pairs."""
    assert len(a_ok) == len(b_ok)
    n = len(a_ok)
    n_both = sum(1 for x, y in zip(a_ok, b_ok) if x and y)
    n_a_only = sum(1 for x, y in zip(a_ok, b_ok) if x and not y)
    n_b_only = sum(1 for x, y in zip(a_ok, b_ok) if not x and y)
    n_neither = n - n_both - n_a_only - n_b_only
    m = n_a_only + n_b_only
    if m == 0:
        p_val = 1.0
    else:
        k = min(n_a_only, n_b_only)
        # Exact binomial tail using log-space lgamma to prevent overflow for large m
        log_2m = m * math.log(2.0)
        tail = 0.0
        for i in range(0, k + 1):
            log_c = math.lgamma(m + 1) - math.lgamma(i + 1) - math.lgamma(m - i + 1)
            tail += math.exp(log_c - log_2m)
        p_val = min(1.0, 2.0 * tail)
    rate_a = sum(a_ok) / max(1, n)
    rate_b = sum(b_ok) / max(1, n)
    return {
        "n_pairs": n,
        "a_rate": round(rate_a, 4),
        "b_rate": round(rate_b, 4),
        "diff_pp": round((rate_a - rate_b) * 100.0, 2),
        "a_only": n_a_only,
        "b_only": n_b_only,
        "both_ok": n_both,
        "neither_ok": n_neither,
        "mcnemar_exact_p": float(f"{p_val:.4e}"),
        "significant_p001": bool(p_val < 0.01),
        "significant_p005": bool(p_val < 0.05),
    }


# =============================================================================
# 4. Exact Sealed Evaluators
# =============================================================================
def file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_file(filename: str) -> Path:
    for root in (Path("/kaggle/input"), Path(".")):
        if root.exists():
            hits = list(root.rglob(filename))
            if hits:
                return hits[0]
    raise FileNotFoundError(f"Missing required file: {filename}")


def load_ckpt_model(ckpt_path: Path, device: torch.device) -> Tuple[GlyptonDualBackboneV2, Dict]:
    raw = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg_d = dict(raw["cfg"])
    if "delays" in cfg_d:
        cfg_d["delays"] = tuple(cfg_d["delays"])
    if "global_attn_layers" in cfg_d:
        cfg_d["global_attn_layers"] = tuple(cfg_d["global_attn_layers"])
    cfg = ModelCfg(**cfg_d)
    model = GlyptonDualBackboneV2(cfg).to(device)
    sd_key = "state_dict" if "state_dict" in raw else next(k for k in raw.keys() if k.endswith("state_dict"))
    model.load_state_dict(raw[sd_key], strict=True)
    model.eval()
    return model, raw


@torch.no_grad()
def eval_bpb_full(
    model: nn.Module, tok_arr: np.ndarray, tok: ByteBpeTokenizer, device: torch.device,
    seq_len: int = 1024, batch_size: int = 16,
    ablate_memory: bool = False, ablate_global_attn: bool = False,
) -> Dict:
    model.eval()
    n_seqs = (len(tok_arr) - 1) // seq_len
    tot_nats, tot_bytes, tot_toks = 0.0, 0, 0
    for s0 in range(0, n_seqs, batch_size):
        s1 = min(s0 + batch_size, n_seqs)
        xs = np.stack([tok_arr[k * seq_len : (k + 1) * seq_len] for k in range(s0, s1)]).astype(np.int64)
        ys = np.stack([tok_arr[k * seq_len + 1 : (k + 1) * seq_len + 1] for k in range(s0, s1)]).astype(np.int64)
        x_t = torch.from_numpy(xs).to(device)
        y_t = torch.from_numpy(ys).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
            lg = model(x_t, ablate_memory=ablate_memory, ablate_global_attn=ablate_global_attn)
        tot_nats += float(F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), y_t.reshape(-1), reduction="sum").item())
        tot_bytes += int(tok.token_byte_lens[ys].sum())
        tot_toks += int(ys.size)
    bpb = (tot_nats / math.log(2.0)) / max(1, tot_bytes)
    npt = tot_nats / max(1, tot_toks)
    return {
        "bpb": round(bpb, 6),
        "ppl_tok": round(math.exp(min(30.0, npt)), 4),
        "n_blocks": n_seqs,
        "total_tokens": tot_toks,
        "total_bytes": tot_bytes,
    }


@torch.no_grad()
def score_candidates_batched(
    model: nn.Module, tok: ByteBpeTokenizer, device: torch.device,
    items: List[Tuple[str, str]],
    ablate_memory: bool = False, ablate_global_attn: bool = False,
) -> List[Tuple[float, float]]:
    """Strictly causal right-padded batched scorer — bit-exact parity with bs=1."""
    model.eval()
    max_len = model.cfg.max_seq_len
    encoded = []
    for idx, (prompt, cand) in enumerate(items):
        p_ids = tok.encode_doc(prompt, add_bos=True, add_eos=False)
        c_ids = tok.encode(cand)
        full = (p_ids + c_ids)[-max_len:]
        encoded.append((len(full), idx, full, len(c_ids)))

    encoded.sort(key=lambda t: t[0])
    results: List[Tuple[float, float]] = [(0.0, 0.0)] * len(items)

    pos = 0
    n = len(encoded)
    while pos < n:
        cur_max_l = encoded[min(n - 1, pos + 15)][0]
        bs = 12 if cur_max_l > 600 else (24 if cur_max_l > 300 else 48)
        chunk = encoded[pos : pos + bs]
        pos += len(chunk)

        max_inp = max(len(t[2]) - 1 for t in chunk)
        inp = torch.full((len(chunk), max_inp), tok.eos_id, dtype=torch.long, device=device)
        for bi, (_, _, full, _) in enumerate(chunk):
            L = len(full) - 1
            inp[bi, :L] = torch.tensor(full[:-1], dtype=torch.long, device=device)

        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
            lg = model(inp, ablate_memory=ablate_memory, ablate_global_attn=ablate_global_attn).float()

        for bi, (_, orig_idx, full, clen) in enumerate(chunk):
            start_p = len(full) - 1 - clen
            lp = F.log_softmax(lg[bi, start_p : start_p + clen], dim=-1)
            tgt = torch.tensor(full[len(full) - clen :], dtype=torch.long, device=device)
            s = float(lp[torch.arange(clen, device=device), tgt].sum().item())
            results[orig_idx] = (s, s / max(1, clen))
    return results


@torch.no_grad()
def eval_sealed_mara_nilo(
    model: nn.Module, pairs: List[Dict], tok: ByteBpeTokenizer, device: torch.device,
    ablate_memory: bool = False, ablate_global_attn: bool = False,
) -> Tuple[Dict, Dict[str, Dict]]:
    items: List[Tuple[str, str]] = []
    meta = []
    for p in pairs:
        pid = str(p.get("pair_id", len(meta)))
        fam = p.get("family", "unknown")
        sub = str(p.get("subfamily", ""))
        inv = p.get("invariants", {}) or {}
        voice = str(inv.get("voice") or ("pasiva" if "pasiv" in sub.lower() else ("activa" if "activ" in sub.lower() else "")))
        if fam == "informacion_ausente":
            idx0 = len(items)
            for arm in (p["a"], p["b"]):
                items.append((arm["prompt"], arm["expected"]))
                items.append((arm["prompt"], arm["rival"]))
            meta.append(("absent", pid, fam, voice, 0, idx0, False))
        else:
            idx0 = len(items)
            has_qa = bool(p["a"].get("prompt_qa") and p["b"].get("prompt_qa"))
            for arm in (p["a"], p["b"]):
                items.append((arm["prompt"], arm["expected"]))
                items.append((arm["prompt"], arm["rival"]))
                if has_qa:
                    items.append((arm["prompt_qa"], arm["expected"]))
                    items.append((arm["prompt_qa"], arm["rival"]))
            meta.append(("active", pid, fam, voice, int(p.get("target_distance", 0) or 0), idx0, has_qa))

    scores = score_candidates_batched(model, tok, device, items, ablate_memory=ablate_memory, ablate_global_attn=ablate_global_attn)

    def new_b():
        return {"n": 0, "arm_ok": 0, "both_ok": 0, "both_wrong": 0, "same_choice": 0}

    ov_sum, ov_mean, ov_qa = new_b(), new_b(), new_b()
    by_fam_sum: Dict[str, Dict] = {}
    by_fam_mean: Dict[str, Dict] = {}
    by_fam_qa: Dict[str, Dict] = {}
    by_dist_sum: Dict[str, Dict] = {}
    by_dist_qa: Dict[str, Dict] = {}
    by_voice_sum: Dict[str, Dict] = {}
    absent_gaps: List[float] = []
    absent_m0: List[float] = []
    absent_m1: List[float] = []
    per_pair: Dict[str, Dict] = {}

    def upd(b, r0: bool, r1: bool):
        b["n"] += 1
        b["arm_ok"] += int(r0) + int(r1)
        b["both_ok"] += int(r0 and r1)
        b["both_wrong"] += int((not r0) and (not r1))
        b["same_choice"] += int(r0 != r1)

    for kind, pid, fam, voice, dist_v, idx0, has_qa in meta:
        if kind == "absent":
            m0 = abs(scores[idx0][0] - scores[idx0 + 1][0])
            m1 = abs(scores[idx0 + 2][0] - scores[idx0 + 3][0])
            absent_m0.append(m0)
            absent_m1.append(m1)
            absent_gaps.append(m0 - m1)
            continue
        stride = 4 if has_qa else 2
        rs_sum, rs_mean, rs_qa = [], [], []
        for ai in range(2):
            base = idx0 + ai * stride
            se, me = scores[base]
            sr, mr = scores[base + 1]
            rs_sum.append(se > sr)
            rs_mean.append(me > mr)
            if has_qa:
                qe = scores[base + 2][0]
                qr = scores[base + 3][0]
                rs_qa.append(qe > qr)
        upd(ov_sum, rs_sum[0], rs_sum[1])
        upd(ov_mean, rs_mean[0], rs_mean[1])
        if has_qa:
            upd(ov_qa, rs_qa[0], rs_qa[1])
        upd(by_fam_sum.setdefault(fam, new_b()), rs_sum[0], rs_sum[1])
        upd(by_fam_mean.setdefault(fam, new_b()), rs_mean[0], rs_mean[1])
        if has_qa:
            upd(by_fam_qa.setdefault(fam, new_b()), rs_qa[0], rs_qa[1])
        if fam == "memoria_distancia":
            dk = f"d{dist_v}"
            upd(by_dist_sum.setdefault(dk, new_b()), rs_sum[0], rs_sum[1])
            if has_qa:
                upd(by_dist_qa.setdefault(dk, new_b()), rs_qa[0], rs_qa[1])
        if voice:
            upd(by_voice_sum.setdefault(voice, new_b()), rs_sum[0], rs_sum[1])

        per_pair[pid] = {
            "family": fam,
            "dist": dist_v if fam == "memoria_distancia" else 0,
            "sum_both": bool(rs_sum[0] and rs_sum[1]),
            "mean_both": bool(rs_mean[0] and rs_mean[1]),
            "qa_both": bool(rs_qa[0] and rs_qa[1]) if has_qa else False,
        }

    def fmt(b):
        n = max(1, b["n"])
        ci_lo, ci_hi = wilson_ci95(b["both_ok"], n)
        return {
            "n_pairs": n,
            "arm_mean": round(b["arm_ok"] / (2 * n), 4),
            "both_ok": round(b["both_ok"] / n, 4),
            "both_ok_ci95": [ci_lo, ci_hi],
            "both_wrong": round(b["both_wrong"] / n, 4),
            "same_choice": round(b["same_choice"] / n, 4),
        }

    summary = {
        "official_sum": fmt(ov_sum),
        "diag_mean": fmt(ov_mean),
        "diag_qa": fmt(ov_qa),
        "by_family_sum": {k: fmt(v) for k, v in sorted(by_fam_sum.items())},
        "by_family_mean": {k: fmt(v) for k, v in sorted(by_fam_mean.items())},
        "by_family_qa": {k: fmt(v) for k, v in sorted(by_fam_qa.items())},
        "memoria_by_distance_sum": {k: fmt(v) for k, v in sorted(by_dist_sum.items(), key=lambda kv: int(kv[0][1:]))},
        "memoria_by_distance_qa": {k: fmt(v) for k, v in sorted(by_dist_qa.items(), key=lambda kv: int(kv[0][1:]))},
        "by_voice_sum": {k: fmt(v) for k, v in sorted(by_voice_sum.items())},
        "absent_info": {
            "n_pairs": len(absent_gaps),
            "margin_present_mean": round(float(np.mean(absent_m0)), 4) if absent_m0 else 0.0,
            "margin_absent_mean": round(float(np.mean(absent_m1)), 4) if absent_m1 else 0.0,
            "margin_drop_mean": round(float(np.mean(absent_gaps)), 4) if absent_gaps else 0.0,
            "margin_drop_std": round(float(np.std(absent_gaps)), 4) if absent_gaps else 0.0,
        },
    }
    return summary, per_pair


@torch.no_grad()
def eval_phase2_sealed_drift(
    base: GlyptonDualBackboneV2, dual_path: Path, docs_tok_by_split: Dict[str, List[List[int]]],
    tok: ByteBpeTokenizer, device: torch.device,
) -> Dict:
    base_sha = base.weights_sha256()
    dual_model, raw = load_ckpt_model(dual_path, device)
    dual_sha = dual_model.weights_sha256()
    immutable_exact = (base_sha == dual_sha)

    empty_bank = Phase2BankV2(base.cfg.width, base.cfg.vocab_size, device)
    full_bank = Phase2BankV2(base.cfg.width, base.cfg.vocab_size, device)
    full_bank.mu_h = raw["mu_h"].to(device)
    full_bank.mu_e = raw["mu_e"].to(device)
    full_bank.sig_h = float(raw["sig_h"])
    full_bank.sig_e = float(raw["sig_e"])
    full_bank.comps = [{k: (v.to(device) if torch.is_tensor(v) else v) for k, v in c.items()} for c in raw.get("phase2_comps", [])]

    splits = {}
    for sname, docs in docs_tok_by_split.items():
        r0 = empty_bank.eval_docs_bpb(dual_model, docs, tok, max_tokens=32_768)
        r1 = full_bank.eval_docs_bpb(dual_model, docs, tok, max_tokens=32_768)
        splits[sname] = {
            "phase1_frozen_bpb": r0["bpb"],
            "phase2_dual_bpb": r1["bpb"],
            "drift_bpb": round(r1["bpb"] - r0["bpb"], 6),
            "tokens_evaluated": r0["tokens"],
        }
    return {
        "base_weights_sha256": base_sha,
        "dual_base_weights_sha256": dual_sha,
        "base_immutable_exact": immutable_exact,
        "n_phase2_compartments": len(full_bank.comps),
        "sealed_test_drift": splits,
    }


@torch.no_grad()
def run_cuda_kv_and_throughput_benchmark(device: torch.device) -> Dict:
    """Exact analytical + measured Tesla T4 CUDA memory & throughput scaling across L=128..4096."""
    # Analytical inference state memory (FP16, 2 bytes/element)
    # Transformer (8 Global layers, width=512): KV = 8 * 2(K,V) * 512 * L * 2B = 16,384 * L bytes/seq
    # Dendron-H2 v3 (2 Global layers + 6 DendronM2 layers H=4, d_head=128):
    #   KV = 2 * 2(K,V) * 512 * L * 2B = 4,096 * L bytes/seq (exact 0.25x KV-cache!)
    #   Fixed O(1) recurrent state S: 6 * 4 * 128 * 128 * 2B = 786,432 B (0.75 MB/seq)
    #   Fixed O(1) delay+conv ring buffers: 6 * (8 + 3*3) * 512 * 2B = 104,448 B (0.10 MB/seq)
    analytical = []
    for L in [128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]:
        trf_kv_mb = (8 * 2 * 512 * L * 2) / (1024 ** 2)
        den_kv_mb = (2 * 2 * 512 * L * 2) / (1024 ** 2)
        den_rec_mb = (6 * 4 * 128 * 128 * 2 + 6 * 17 * 512 * 2) / (1024 ** 2)
        den_tot_mb = den_kv_mb + den_rec_mb
        analytical.append({
            "seq_len": L,
            "trf_kv_mb_per_seq": round(trf_kv_mb, 4),
            "dendron_kv_mb_per_seq": round(den_kv_mb, 4),
            "dendron_o1_state_mb_per_seq": round(den_rec_mb, 4),
            "dendron_total_state_mb_per_seq": round(den_tot_mb, 4),
            "kv_only_ratio": round(den_kv_mb / trf_kv_mb, 4),
            "total_state_ratio_vs_trf": round(den_tot_mb / trf_kv_mb, 4),
            "total_state_savings_x": round(trf_kv_mb / den_tot_mb, 3),
            "batch32_trf_mb": round(trf_kv_mb * 32, 2),
            "batch32_dendron_mb": round(den_tot_mb * 32, 2),
        })

    # Real Tesla T4 CUDA forward pass benchmark across L=128..4096 (B=4, fp16)
    cfg_d = ModelCfg(arch="dendron_h2", max_seq_len=4096)
    cfg_t = ModelCfg(arch="transformer", max_seq_len=4096)
    m_d = GlyptonDualBackboneV2(cfg_d).to(device).eval()
    m_t = GlyptonDualBackboneV2(cfg_t).to(device).eval()
    measured = []
    B = 4
    for L in [128, 256, 512, 1024, 2048, 4096]:
        row = {"seq_len": L, "batch_size": B}
        x = torch.randint(0, 2048, (B, L), device=device)
        for tag, m in (("dendron_h2_v3", m_d), ("transformer_25m", m_t)):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            for _ in range(3):
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    _ = m(x)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            n_iters = 10
            for _ in range(n_iters):
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    _ = m(x)
            torch.cuda.synchronize(device)
            dt_ms = ((time.perf_counter() - t0) / n_iters) * 1000.0
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            row[f"{tag}_ms"] = round(dt_ms, 2)
            row[f"{tag}_tok_s"] = round((B * L) / (dt_ms / 1000.0), 1)
            row[f"{tag}_peak_vram_mb"] = round(peak_mb, 1)
        measured.append(row)
    del m_d, m_t
    torch.cuda.empty_cache()
    return {
        "gpu_name": torch.cuda.get_device_name(device),
        "analytical_fp16_state": analytical,
        "measured_cuda_forward_b4_fp16": measured,
    }


def worker_eval_budget(args_tuple):
    gpu_id, budget_tag, den_ckpt, dual_ckpt, trf_ckpt, paths_dict, run_cuda_bench = args_tuple
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)
    t0 = time.perf_counter()
    print(f"[{budget_tag} | {device}] Starting sealed blind evaluation...", flush=True)

    tok = ByteBpeTokenizer(Path(paths_dict["bpe"]))
    sealed_raw = json.loads(Path(paths_dict["sealed_mn"]).read_text(encoding="utf-8"))
    sealed_pairs = sealed_raw["pairs"]

    # Tokenize sealed test texts (100% of each file!)
    test_flat: Dict[str, np.ndarray] = {}
    test_docs: Dict[str, List[List[int]]] = {}
    for sname in ("wiki_test", "relatos_test", "explicaciones_test"):
        txt = Path(paths_dict[sname]).read_text(encoding="utf-8", errors="ignore")
        docs = split_raw_docs(txt)
        enc_docs = [tok.encode_doc(d, add_bos=True, add_eos=True) for d in docs]
        test_docs[sname] = enc_docs
        flat = []
        for ed in enc_docs:
            flat.extend(ed)
        test_flat[sname] = np.asarray(flat, dtype=np.uint16)

    # Load frozen checkpoints
    m_den, _ = load_ckpt_model(Path(den_ckpt), device)
    m_trf, _ = load_ckpt_model(Path(trf_ckpt), device)

    out = {
        "budget": budget_tag,
        "device": str(device),
        "checkpoints": {
            "dendron_file": Path(den_ckpt).name,
            "dendron_file_sha256": file_sha256(Path(den_ckpt)),
            "dendron_weights_sha256": m_den.weights_sha256(),
            "dendron_params": m_den.param_count(),
            "dendron_layers": m_den.dendron_layers(),
            "dendron_kv_layers": m_den.kv_cache_layers(),
            "transformer_file": Path(trf_ckpt).name,
            "transformer_file_sha256": file_sha256(Path(trf_ckpt)),
            "transformer_weights_sha256": m_trf.weights_sha256(),
            "transformer_params": m_trf.param_count(),
            "transformer_kv_layers": m_trf.kv_cache_layers(),
        },
        "models": {},
    }

    per_pair_store: Dict[str, Dict[str, Dict]] = {}

    eval_specs = [
        ("dendron_h2_v3", m_den, False, False),
        ("transformer_25m", m_trf, False, False),
        ("dendron_ablate_no_dendron", m_den, True, False),
        ("dendron_ablate_no_global_attn", m_den, False, True),
    ]
    for tag, model, abl_mem, abl_glob in eval_specs:
        ts = time.perf_counter()
        bpbs = {}
        for sname in ("wiki_test", "relatos_test", "explicaciones_test"):
            bpbs[sname] = eval_bpb_full(model, test_flat[sname], tok, device, seq_len=1024, batch_size=16, ablate_memory=abl_mem, ablate_global_attn=abl_glob)
        mn_sum, pp = eval_sealed_mara_nilo(model, sealed_pairs, tok, device, ablate_memory=abl_mem, ablate_global_attn=abl_glob)
        dt = time.perf_counter() - ts
        out["models"][tag] = {
            "sealed_bpb": bpbs,
            "sealed_mara_nilo": mn_sum,
            "elapsed_sec": round(dt, 1),
        }
        per_pair_store[tag] = pp
        dist = mn_sum["memoria_by_distance_sum"]
        print(
            f"[{budget_tag} | {tag:30s}] ({dt:.1f}s) "
            f"wiki={bpbs['wiki_test']['bpb']:.4f} rel={bpbs['relatos_test']['bpb']:.4f} exp={bpbs['explicaciones_test']['bpb']:.4f} | "
            f"MN_sum={mn_sum['official_sum']['both_ok']*100:.2f}% (arm={mn_sum['official_sum']['arm_mean']*100:.2f}%) "
            f"MN_qa={mn_sum['diag_qa']['both_ok']*100:.2f}% | "
            f"d16={dist['d16']['both_ok']*100:.1f}% d64={dist['d64']['both_ok']*100:.1f}% "
            f"d256={dist['d256']['both_ok']*100:.1f}% d1024={dist['d1024']['both_ok']*100:.1f}%",
            flush=True,
        )

    # Exact paired McNemar tests: Dendron-H2 v3 vs Transformer-25M on identical 3,250 active pairs
    pp_d = per_pair_store["dendron_h2_v3"]
    pp_t = per_pair_store["transformer_25m"]
    pids = sorted(pp_d.keys())
    mcnemar = {
        "overall_sum": exact_mcnemar([pp_d[i]["sum_both"] for i in pids], [pp_t[i]["sum_both"] for i in pids]),
        "overall_mean": exact_mcnemar([pp_d[i]["mean_both"] for i in pids], [pp_t[i]["mean_both"] for i in pids]),
        "overall_qa": exact_mcnemar([pp_d[i]["qa_both"] for i in pids], [pp_t[i]["qa_both"] for i in pids]),
        "by_family_sum": {},
        "by_distance_sum": {},
    }
    for fam in sorted({pp_d[i]["family"] for i in pids}):
        fpids = [i for i in pids if pp_d[i]["family"] == fam]
        mcnemar["by_family_sum"][fam] = exact_mcnemar([pp_d[i]["sum_both"] for i in fpids], [pp_t[i]["sum_both"] for i in fpids])
    for dv in (16, 64, 256, 1024):
        dpids = [i for i in pids if pp_d[i]["family"] == "memoria_distancia" and pp_d[i]["dist"] == dv]
        mcnemar["by_distance_sum"][f"d{dv}"] = exact_mcnemar([pp_d[i]["sum_both"] for i in dpids], [pp_t[i]["sum_both"] for i in dpids])
    out["paired_significance_dendron_vs_transformer"] = mcnemar

    # Phase-2 0-BP sealed test drift & immutability audit
    out["phase2_sealed_audit"] = eval_phase2_sealed_drift(m_den, Path(dual_ckpt), test_docs, tok, device)
    print(f"[{budget_tag} | Phase-2 0-BP Sealed Audit] {out['phase2_sealed_audit']['sealed_test_drift']}", flush=True)

    # CUDA KV-cache & latency scaling benchmark (once on GPU 0)
    if run_cuda_bench and torch.cuda.is_available():
        out["cuda_scaling_benchmark"] = run_cuda_kv_and_throughput_benchmark(device)
        print(f"[{budget_tag} | CUDA Scaling Benchmark] Done.", flush=True)

    out["total_worker_sec"] = round(time.perf_counter() - t0, 1)
    part_path = Path(f"/kaggle/working/part_{budget_tag}.json") if Path("/kaggle/working").exists() else Path(f"part_{budget_tag}.json")
    part_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{budget_tag}] Finished cleanly in {out['total_worker_sec']}s -> {part_path}", flush=True)
    return str(part_path)


def main():
    t_all = time.perf_counter()
    paths = {
        "bpe": str(find_file("bpe_2048.json")),
        "sealed_mn": str(find_file("banco_mara_nilo_v2_sellado.json")),
        "wiki_test": str(find_file("wiki_test.txt")),
        "relatos_test": str(find_file("relatos_test.txt")),
        "explicaciones_test": str(find_file("explicaciones_test.txt")),
        "trackf_den": str(find_file("glypton65_dendron_h2_v3_25m_trackf.pt")),
        "trackf_dual": str(find_file("glypton65_dendron_h2_v3_25m_trackf_dual.pt")),
        "trackf_trf": str(find_file("glypton65_transformer_25m_trackf.pt")),
        "trackg_den": str(find_file("glypton65_dendron_h2_v3_25m_trackg.pt")),
        "trackg_dual": str(find_file("glypton65_dendron_h2_v3_25m_trackg_dual.pt")),
        "trackg_trf": str(find_file("glypton65_transformer_25m_trackg.pt")),
    }
    print("=== SINGLE OFFICIAL BLIND SEALED EVALUATION ===", flush=True)
    for k, v in paths.items():
        print(f"  {k:20s}: {v}", flush=True)

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    print(f"Detected GPUs: {n_gpus}", flush=True)

    job_g = (0, "track_g_180m", paths["trackg_den"], paths["trackg_dual"], paths["trackg_trf"], paths, True)
    job_f = (1 if n_gpus >= 2 else 0, "track_f_85m", paths["trackf_den"], paths["trackf_dual"], paths["trackf_trf"], paths, False)

    if n_gpus >= 2:
        ctx = mp.get_context("spawn")
        p_g = ctx.Process(target=worker_eval_budget, args=(job_g,))
        p_f = ctx.Process(target=worker_eval_budget, args=(job_f,))
        p_g.start()
        p_f.start()
        p_g.join()
        p_f.join()
        assert p_g.exitcode == 0, f"Track G worker failed with exit code {p_g.exitcode}"
        assert p_f.exitcode == 0, f"Track F worker failed with exit code {p_f.exitcode}"
    else:
        worker_eval_budget(job_g)
        worker_eval_budget(job_f)

    work_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
    res_g = json.loads((work_dir / "part_track_g_180m.json").read_text(encoding="utf-8"))
    res_f = json.loads((work_dir / "part_track_f_85m.json").read_text(encoding="utf-8"))

    sealed_ledger = {}
    for k in ("bpe", "sealed_mn", "wiki_test", "relatos_test", "explicaciones_test"):
        p = Path(paths[k])
        sealed_ledger[k] = {"filename": p.name, "size_bytes": p.stat().st_size, "sha256": file_sha256(p)}

    final_report = {
        "evaluation": "Glypton 6.5 (Paper II) — Single Official Blind Sealed Evaluation",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "total_elapsed_sec": round(time.perf_counter() - t_all, 1),
        "n_gpus": n_gpus,
        "sealed_inputs_sha256_ledger": sealed_ledger,
        "track_f_85m_sealed": res_f,
        "track_g_180m_sealed": res_g,
        "cuda_scaling_benchmark": res_g.pop("cuda_scaling_benchmark", None),
    }

    out_path = work_dir / "resultados_blind_sealed_eval.json"
    out_path.write_text(json.dumps(final_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== ALL DONE in {final_report['total_elapsed_sec']}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
