"""Exact causal evaluation utilities, Wilson 95% confidence intervals, and exact McNemar test."""
from __future__ import annotations

import math
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .tokenizer import ByteBpeTokenizer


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
        log_2m = m * math.log(2.0)
        tail = sum(math.exp(math.lgamma(m + 1) - math.lgamma(i + 1) - math.lgamma(m - i + 1) - log_2m) for i in range(k + 1))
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


@torch.no_grad()
def eval_bpb_full(
    model: nn.Module,
    tok_arr: np.ndarray,
    tok: ByteBpeTokenizer,
    device: torch.device,
    seq_len: int = 1024,
    batch_size: int = 16,
    ablate_memory: bool = False,
    ablate_global_attn: bool = False,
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
    model: nn.Module,
    tok: ByteBpeTokenizer,
    device: torch.device,
    items: List[Tuple[str, str]],
    ablate_memory: bool = False,
    ablate_global_attn: bool = False,
) -> List[Tuple[float, float]]:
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
    pos, n = 0, len(encoded)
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
