#!/usr/bin/env python3
"""
Glypton-Dendron-H2 — TMLR Journal-Hardening Experimental Suite
==============================================================
Directly resolves Reviewer Objections #1 and #2 with rigorous, iso-parameter,
multi-seed, leave-one-out, and standard public English + Spanish benchmarks:

  STAGE A — 3-Way x 3-Seed Biophysical Ablation (25.5M, seeds=42/137/2026, 85M tok @ 1024-ctx):
    - dendron_h2    (25.53M, 6+2, 0.25x KV, full biophysical active dendrites)
    - gdn_h2_plain  (25.52M, 6+2, 0.25x KV, exact Plain Gated DeltaNet-H2: 0 delays, SiLU, 0 coinc, uniform init)
    - transformer   (25.44M, 8G,  1.00x KV, standard RoPE Transformer)
    Evaluated on BOTH validation AND the full untouched 3,500-pair sealed Mara/Nilo v2 + 3 test corpora,
    reporting Mean +/- Std across 3 seeds and exact pooled paired McNemar p-values.

  STAGE B — Leave-One-Out Single-Primitive Biophysical Ablations (25.5M, seed=42, 85M tok):
    - ablate_no_delays       (use_delays=False)
    - ablate_no_dcaap        (use_dcaap=False)
    - ablate_no_coincidence  (use_coincidence=False)
    - ablate_no_ampa_nmda    (use_ampa_nmda_init=False)
    Evaluated on validation AND full sealed test suite to isolate each biophysical mechanism's exact causal contribution.

  STAGE C — Public Standard Spanish Benchmarks on Frozen 154M Track H Checkpoints (0 extra training):
    - BELEBELE (spa_Latn, 900 reading-comprehension 4-way MC items)
    - PAWS-X (es test, 2,000 paraphrase pairs)
    - XNLI (es test, 1,500 NLI items)
    Evaluates Dendron-H2-150M, Transformer-150M, and Dendron-H2-150M (0-Attn ablated).

  STAGE D — Pure Standard Public English Benchmark (Official GPT-2 BPE V=50,257, tied weights, 100M tok):
    - 100% pure WikiText-103 training (no synthetic data!), 3 arms: dendron_h2 vs gdn_h2_plain vs transformer
    - Evaluated on official WikiText-103 validation & test PPL/BPB + OpenAI/EleutherAI LAMBADA zero-shot!

Auto-resumable after EVERY arm; streams clean progress logs and writes audited JSON ledgers.
"""
from __future__ import annotations

import argparse
import datetime
import gc
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from glypton_dendron_h2 import (
    HAS_TRITON,
    ByteBpeTokenizer,
    GlyptonDualBackboneV2,
    ModelCfg,
    MuonHybridOpt,
    exact_mcnemar,
    split_raw_docs,
    wilson_ci95,
)
from glypton65_track_h_150m import (
    InfinitePairedSpanishStreamV3,
    eval_bpb,
    pack_conv_docs,
    parallel_tokenize_flat,
)
from glypton65_blind_sealed_eval_150m import (
    ensure_checkpoints,
    eval_bpb_full_bf16,
    eval_sealed_mara_nilo,
    load_model_from_ckpt,
    score_candidates_batched_bf16,
)


# =============================================================================
# 1. Model Builders (25.5M Spanish & ~49M Tied-GPT2 English)
# =============================================================================
def build_25m_variant(
    variant: str,
    vocab_size: int,
    device: torch.device,
    seed: int,
    seq_len: int = 1024,
    dry_run: bool = False,
) -> GlyptonDualBackboneV2:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    base_kw = dict(
        vocab_size=vocab_size,
        width=128 if dry_run else 512,
        ff_dim=320 if dry_run else 1216,
        n_layers=4 if dry_run else 8,
        n_heads=4 if dry_run else 8,
        dendron_heads=2 if dry_run else 4,
        global_attn_layers=(1, 3) if dry_run else (2, 6),
        window=128,
        chunk_size=64,
        delays=(1, 2, 4, 8),
        max_seq_len=seq_len,
        dendron_v2=(variant != "transformer"),
        use_triton=(variant != "transformer" and device.type == "cuda" and HAS_TRITON),
        triton_ieee=False,
    )

    if variant == "dendron_h2":
        cfg = ModelCfg(arch="dendron_h2", **base_kw)
    elif variant == "gdn_h2_plain":
        cfg = ModelCfg.plain_gdn_h2(**base_kw)
    elif variant == "transformer":
        cfg = ModelCfg(arch="transformer", **base_kw)
    elif variant == "ablate_no_delays":
        cfg = ModelCfg(arch="dendron_h2", use_delays=False, **base_kw)
    elif variant == "ablate_no_dcaap":
        cfg = ModelCfg(arch="dendron_h2", use_dcaap=False, **base_kw)
    elif variant == "ablate_no_coincidence":
        cfg = ModelCfg(arch="dendron_h2", use_coincidence=False, **base_kw)
    elif variant == "ablate_no_ampa_nmda":
        cfg = ModelCfg(arch="dendron_h2", use_ampa_nmda_init=False, **base_kw)
    else:
        raise ValueError(f"Unknown variant: {variant}")

    m = GlyptonDualBackboneV2(cfg).to(device)
    scale = 1.0 / math.sqrt(2.0 * cfg.n_layers)
    with torch.no_grad():
        # Standard GPT-2 embedding scale (critical for tied lm_head so initial loss ~= ln(50257) = 10.82, not >25!)
        nn.init.normal_(m.embed.weight, mean=0.0, std=0.02)
        for lay in m.layers:
            lay.w_o.weight.mul_(scale)
            lay.w_d.weight.mul_(scale)
    return m


def build_english_gpt2_variant(
    variant: str,
    vocab_size: int,
    device: torch.device,
    seed: int,
    seq_len: int = 1024,
    dry_run: bool = False,
) -> GlyptonDualBackboneV2:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    base_kw = dict(
        vocab_size=vocab_size,
        width=128 if dry_run else 512,
        ff_dim=320 if dry_run else 1216,
        n_layers=4 if dry_run else 8,
        n_heads=4 if dry_run else 8,
        dendron_heads=2 if dry_run else 4,
        global_attn_layers=(1, 3) if dry_run else (2, 6),
        window=128,
        chunk_size=64,
        delays=(1, 2, 4, 8),
        max_seq_len=seq_len,
        dendron_v2=(variant != "transformer"),
        use_triton=(variant != "transformer" and device.type == "cuda" and HAS_TRITON),
        triton_ieee=False,
        tie_embeddings=True,
    )
    if variant == "dendron_h2":
        cfg = ModelCfg(arch="dendron_h2", **base_kw)
    elif variant == "gdn_h2_plain":
        cfg = ModelCfg.plain_gdn_h2(**base_kw)
    elif variant == "transformer":
        cfg = ModelCfg(arch="transformer", **base_kw)
    else:
        raise ValueError(f"Unknown English variant: {variant}")

    m = GlyptonDualBackboneV2(cfg).to(device)
    scale = 1.0 / math.sqrt(2.0 * cfg.n_layers)
    with torch.no_grad():
        # Standard GPT-2 embedding scale (critical for tied lm_head so initial loss ~= ln(50257) = 10.82, not >25!)
        nn.init.normal_(m.embed.weight, mean=0.0, std=0.02)
        for lay in m.layers:
            lay.w_o.weight.mul_(scale)
            lay.w_d.weight.mul_(scale)
    return m


# =============================================================================
# 2. Core 25.5M Spanish Trainer + Full Sealed Blind Evaluator
# =============================================================================
def train_and_eval_spanish_25m(
    run_id: str,
    variant: str,
    seed: int,
    gen_arr: np.ndarray,
    conv_t: np.ndarray,
    conv_w: np.ndarray,
    val_wiki: np.ndarray,
    val_rel: np.ndarray,
    sealed_toks: Dict[str, np.ndarray],
    sealed_pairs: List[Dict],
    wiki_sents: List[str],
    val_mn_path: Path,
    tok: ByteBpeTokenizer,
    device: torch.device,
    out_dir: Path,
    f1_tokens: int = 60_000_000,
    f2_tokens: int = 25_000_000,
    lr_f1: float = 1.4e-3,
    lr_f2: float = 3.5e-4,
    dry_run: bool = False,
) -> Dict:
    res_json = out_dir / f"res_{run_id}.json"
    pp_json = out_dir / f"perpair_{run_id}.json"
    ckpt_path = out_dir / f"ckpt_{run_id}.pt"
    if res_json.exists() and pp_json.exists() and not dry_run:
        print(f"[SKIP DONE] {run_id} already verified in {res_json.name}", flush=True)
        return json.loads(res_json.read_text(encoding="utf-8"))

    SEQ_LEN = 256 if dry_run else 1024
    model = build_25m_variant(variant, tok.vocab_size, device, seed=seed, seq_len=SEQ_LEN, dry_run=dry_run)
    opt = MuonHybridOpt(model, lr=lr_f1, wd=0.02)

    if dry_run:
        micro_bs, grad_accum = 2, 2
        f1_steps, f2_steps = 4, 4
        warmup_f1, warmup_f2 = 1, 1
    else:
        micro_bs, grad_accum = 8, 2  # 8 * 2 * 1024 = 16,384 tok/step (optimal Triton-TF32 throughput on RTX 4090!)
        toks_per_step = micro_bs * grad_accum * SEQ_LEN
        f1_steps = max(1, f1_tokens // toks_per_step)
        f2_steps = max(1, f2_tokens // toks_per_step)
        warmup_f1, warmup_f2 = 120, 40

    toks_per_step = micro_bs * grad_accum * SEQ_LEN
    total_steps = f1_steps + f2_steps
    f2_polish_start = f1_steps + int(f2_steps * 0.80)

    print(
        f"\n=== [{run_id}] variant={variant} seed={seed} | params={model.param_count():,} | "
        f"dendron={model.dendron_layers()} kv={model.kv_cache_layers()} | "
        f"F1={f1_steps} ({f1_steps*toks_per_step/1e6:.1f}M) + F2={f2_steps} ({f2_steps*toks_per_step/1e6:.1f}M) ===",
        flush=True,
    )

    rng = np.random.default_rng(seed * 1009 + 7)
    train_stream = InfinitePairedSpanishStreamV3(tok, wiki_sents, val_mn_path, seed=seed * 1009 + 91)
    n_gen, n_conv = len(gen_arr) - SEQ_LEN - 1, len(conv_t)
    use_bf16 = device.type == "cuda"
    use_sp_reg = (variant not in ("transformer", "gdn_h2_plain", "ablate_no_ampa_nmda"))

    last_good_sd = {k: v.detach().to(dtype=torch.bfloat16, device="cpu").clone() for k, v in model.state_dict().items()}
    rollbacks, lr_scale = 0, 1.0
    t0 = time.perf_counter()

    def sample_mb(in_f1: bool, in_pol: bool, ga: int) -> Tuple[np.ndarray, np.ndarray]:
        if in_f1:
            n_chat = 1 if (ga == 1) else 0
            n_es = micro_bs - n_chat
            gs = rng.integers(0, n_gen, size=n_es)
            seqs = np.stack([gen_arr[s : s + SEQ_LEN + 1] for s in gs]).astype(np.int64)
            wts = np.ones((n_es, SEQ_LEN), dtype=np.float32)
            if n_chat > 0:
                di = rng.integers(0, n_conv, size=n_chat)
                return np.concatenate([seqs, conv_t[di].astype(np.int64)], axis=0), np.concatenate([wts, conv_w[di, 1:].astype(np.float32)], axis=0)
            return seqs, wts
        elif not in_pol:
            # 25% counterfactual pairs (2 seqs per 8 = 1 pair per microbatch), 12.5% chat, 62.5% clean ES
            ps, pw = train_stream.sample_paired_blocks(n_pairs=1, seq_len=SEQ_LEN, ans_weight=4.0)
            n_chat = 1 if (ga == 1 and micro_bs >= 4) else 0
            n_es = micro_bs - 2 - n_chat
            parts_t = [ps]
            parts_w = [pw[:, 1:]]
            if n_chat > 0:
                di = rng.integers(0, n_conv, size=n_chat)
                parts_t.append(conv_t[di].astype(np.int64))
                parts_w.append(conv_w[di, 1:].astype(np.float32))
            if n_es > 0:
                gs = rng.integers(0, n_gen, size=n_es)
                parts_t.append(np.stack([gen_arr[s : s + SEQ_LEN + 1] for s in gs]).astype(np.int64))
                parts_w.append(np.ones((n_es, SEQ_LEN), dtype=np.float32))
            return np.concatenate(parts_t, axis=0), np.concatenate(parts_w, axis=0)
        else:
            # Polish: 12.5% mirrors (1 pair every 2 microbatches), 12.5% chat, 75% clean ES
            parts_t, parts_w = [], []
            rem = micro_bs
            if ga == 0 and rem >= 2:
                ps, pw = train_stream.sample_paired_blocks(n_pairs=1, seq_len=SEQ_LEN, ans_weight=3.0)
                parts_t.append(ps)
                parts_w.append(pw[:, 1:])
                rem -= 2
            if ga == 1 and rem >= 1:
                di = rng.integers(0, n_conv, size=1)
                parts_t.append(conv_t[di].astype(np.int64))
                parts_w.append(conv_w[di, 1:].astype(np.float32))
                rem -= 1
            if rem > 0:
                gs = rng.integers(0, n_gen, size=rem)
                parts_t.append(np.stack([gen_arr[s : s + SEQ_LEN + 1] for s in gs]).astype(np.int64))
                parts_w.append(np.ones((rem, SEQ_LEN), dtype=np.float32))
            return np.concatenate(parts_t, axis=0), np.concatenate(parts_w, axis=0)

    log_every = 2 if dry_run else 500
    for step in range(1, total_steps + 1):
        in_f1 = step <= f1_steps
        in_pol = step > f2_polish_start
        model.train()
        opt.zero_grad()

        if in_f1:
            base_lr = (
                lr_f1 * (step / max(1, warmup_f1))
                if step <= warmup_f1
                else (3.0e-4 + 0.5 * (lr_f1 - 3.0e-4) * (1.0 + math.cos(math.pi * (step - warmup_f1) / max(1, f1_steps - warmup_f1))))
            )
        else:
            s2 = step - f1_steps
            base_lr = (
                3.0e-4 + (lr_f2 - 3.0e-4) * (s2 / max(1, warmup_f2))
                if s2 <= warmup_f2
                else (3.0e-5 + 0.5 * (lr_f2 - 3.0e-5) * (1.0 + math.cos(math.pi * (s2 - warmup_f2) / max(1, f2_steps - warmup_f2))))
            )
        opt.set_lr(base_lr * lr_scale)

        acc_loss = 0.0
        for ga in range(grad_accum):
            batch, w_batch = sample_mb(in_f1, in_pol, ga)
            x_t = torch.from_numpy(batch[:, :-1]).to(device, non_blocking=True)
            y_t = torch.from_numpy(batch[:, 1:]).to(device, non_blocking=True)
            w_t = torch.from_numpy(w_batch).to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                lg = model(x_t)
                ce = F.cross_entropy(lg.float().reshape(-1, model.cfg.vocab_size), y_t.reshape(-1), reduction="none").view_as(w_t)
                ce_loss = (ce * w_t).sum() / w_t.sum().clamp_min(1.0)
                sp_reg = 2e-4 * model.long_write_sparsity_loss() if use_sp_reg else 0.0
                loss = (ce_loss + sp_reg) / grad_accum
            loss.backward()
            acc_loss += float(ce_loss.detach().item()) / grad_accum

        if (not math.isfinite(acc_loss)) or acc_loss > 14.0:
            opt.zero_grad()
            model.load_state_dict({k: v.to(device=device, dtype=torch.float32) for k, v in last_good_sd.items()}, strict=True)
            rollbacks += 1
            lr_scale = max(0.25, lr_scale * 0.7)
            print(f"  [ROLLBACK {run_id} step={step}] loss={acc_loss:.3f} lr_scale={lr_scale:.2f}", flush=True)
            continue

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 250 == 0:
            last_good_sd = {k: v.detach().to(dtype=torch.bfloat16, device="cpu").clone() for k, v in model.state_dict().items()}

        if step == 1 or step % log_every == 0 or step == f1_steps or step == total_steps:
            el = time.perf_counter() - t0
            toks_seen = step * toks_per_step
            tag = "F1-ES" if in_f1 else ("F2-POL" if in_pol else "F2-MID")
            print(f"  [{run_id} {tag}] step {step:4d}/{total_steps} | tok={toks_seen/1e6:5.1f}M | {el:6.1f}s ({toks_seen/max(el,1e-3):7.0f} tok/s) | wloss={acc_loss:.4f}", flush=True)

    train_sec = time.perf_counter() - t0
    avg_tok_s = (total_steps * toks_per_step) / max(train_sec, 1e-3)

    # Save BF16 checkpoint for archival/reproducibility
    torch.save(
        {
            "run_id": run_id,
            "variant": variant,
            "seed": seed,
            "cfg": asdict(model.cfg),
            "state_dict": {k: v.detach().to(dtype=torch.bfloat16, device="cpu") for k, v in model.state_dict().items()},
            "params": model.param_count(),
            "tokens": total_steps * toks_per_step,
            "rollbacks": rollbacks,
        },
        ckpt_path,
    )

    # Evaluate on validation + FULL UNTOUCHED SEALED BLIND SUITE!
    t_ev = time.perf_counter()
    wiki_val_bpb = round(eval_bpb(model, val_wiki, tok, device, seq_len=SEQ_LEN, max_tokens=262_144), 5)
    rel_val_bpb = round(eval_bpb(model, val_rel, tok, device, seq_len=SEQ_LEN, max_tokens=262_144), 5)

    sealed_bpb = {}
    for cname, arr in sealed_toks.items():
        if dry_run:
            sealed_bpb[cname] = {"bpb": round(eval_bpb(model, arr, tok, device, seq_len=SEQ_LEN, max_tokens=8192), 6)}
        else:
            sealed_bpb[cname] = eval_bpb_full_bf16(model, arr, tok, device, seq_len=1024, batch_size=16)

    eval_pairs = sealed_pairs[:24] if dry_run else sealed_pairs
    sealed_mn, per_pair = eval_sealed_mara_nilo(model, eval_pairs, tok, device)

    eval_sec = time.perf_counter() - t_ev
    res = {
        "run_id": run_id,
        "variant": variant,
        "seed": seed,
        "params": model.param_count(),
        "dendron_layers": model.dendron_layers(),
        "kv_cache_layers": model.kv_cache_layers(),
        "tokens": total_steps * toks_per_step,
        "train_sec": round(train_sec, 1),
        "avg_tok_s": round(avg_tok_s, 0),
        "eval_sec": round(eval_sec, 1),
        "rollbacks": rollbacks,
        "wiki_val_bpb": wiki_val_bpb,
        "relatos_val_bpb": rel_val_bpb,
        "sealed_bpb": sealed_bpb,
        "sealed_mara_nilo": sealed_mn,
        "gate_telemetry": model.gate_telemetry() if variant != "transformer" else {},
    }
    res_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    pp_json.write_text(json.dumps(per_pair, ensure_ascii=False), encoding="utf-8")

    s_wiki = sealed_bpb["wiki_test"]["bpb"]
    s_mn = sealed_mn["official_sum"]["both_ok"] * 100.0
    s_qa = sealed_mn["diag_qa"]["both_ok"] * 100.0
    s_upd = sealed_mn["by_family_sum"].get("actualizacion_estado", {}).get("both_ok", 0.0) * 100.0
    s_d1k = sealed_mn["memoria_by_distance_sum"].get("d1024", {}).get("both_ok", 0.0) * 100.0
    print(
        f"  >>> [SEALED {run_id}] wiki_test={s_wiki:.4f} | MN_sum={s_mn:.2f}% | MN_qa={s_qa:.2f}% | "
        f"upd={s_upd:.1f}% | d1024={s_d1k:.1f}% | eval={eval_sec:.1f}s",
        flush=True,
    )

    del model, opt, last_good_sd
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


# =============================================================================
# 3. Stage C — Public Standard Spanish Benchmarks on Frozen 154M Track H Weights
# =============================================================================
@torch.no_grad()
def score_mc_choices_bf16(
    model: nn.Module,
    tok: ByteBpeTokenizer,
    device: torch.device,
    prompts_and_choices: List[Tuple[str, List[str]]],
    ablate_global_attn: bool = False,
) -> Tuple[List[int], List[int]]:
    """Score multiple-choice options by both total sum and length-normalized mean log-prob."""
    flat_items: List[Tuple[str, str]] = []
    offsets: List[Tuple[int, int]] = []
    for prompt, choices in prompts_and_choices:
        i0 = len(flat_items)
        for ch in choices:
            flat_items.append((prompt, ch))
        offsets.append((i0, len(choices)))

    scores = score_candidates_batched_bf16(
        model, tok, device, flat_items, ablate_memory=False, ablate_global_attn=ablate_global_attn
    )
    preds_sum, preds_mean = [], []
    for i0, n_c in offsets:
        chunk = scores[i0 : i0 + n_c]
        preds_sum.append(int(np.argmax([s[0] for s in chunk])))
        preds_mean.append(int(np.argmax([s[1] for s in chunk])))
    return preds_sum, preds_mean


def run_stage_c_public_spanish_154m(
    bpe_path: Path,
    ckpt_dir: Path,
    hf_repo: str,
    device: torch.device,
    out_dir: Path,
    dry_run: bool = False,
) -> Dict:
    out_path = out_dir / "stage_c_public_spanish_154m.json"
    if out_path.exists() and not dry_run:
        print(f"[SKIP DONE] Stage C already saved in {out_path.name}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    print("\n================ STAGE C: PUBLIC SPANISH BENCHMARKS (154M FROZEN TRACK H) ================", flush=True)
    tok = ByteBpeTokenizer(bpe_path)
    try:
        from datasets import load_dataset
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasets"], check=True)
        from datasets import load_dataset

    # Build standardized public Spanish evaluation items
    bench_items: Dict[str, Tuple[List[Tuple[str, List[str]]], List[int]]] = {}

    # 1. BELEBELE (Meta AI, Spanish reading comprehension, 4-way multiple choice, 900 items)
    try:
        ds_bel = load_dataset("facebook/belebele", "spa_Latn", split="test")
        n_lim = 20 if dry_run else len(ds_bel)
        p_bel, y_bel = [], []
        for i in range(n_lim):
            r = ds_bel[i]
            prompt = f"Texto: {r['flores_passage'].strip()}\nPregunta: {r['question'].strip()}\nRespuesta:"
            choices = [
                " " + r["mc_answer1"].strip(),
                " " + r["mc_answer2"].strip(),
                " " + r["mc_answer3"].strip(),
                " " + r["mc_answer4"].strip(),
            ]
            p_bel.append((prompt, choices))
            y_bel.append(int(r["correct_answer_num"]) - 1)
        bench_items["belebele_spa_Latn"] = (p_bel, y_bel)
        print(f"  [PUBLIC DATA] BELEBELE spa_Latn: {len(y_bel)} items (4-way, chance=25.0%)", flush=True)
    except Exception as e:
        print(f"  [WARN] BELEBELE load failed: {e}", flush=True)

    # 2. PAWS-X (Spanish test, 2,000 paraphrase pairs, 2-way)
    try:
        ds_paws = load_dataset("google-research-datasets/paws-x", "es", split="test")
        n_lim = 20 if dry_run else len(ds_paws)
        p_paws, y_paws = [], []
        for i in range(n_lim):
            r = ds_paws[i]
            prompt = f"Oración 1: {r['sentence1'].strip()}\nOración 2: {r['sentence2'].strip()}\n¿Tienen el mismo significado? Respuesta:"
            p_paws.append((prompt, [" No.", " Sí."]))
            y_paws.append(int(r["label"]))
        bench_items["paws_x_es"] = (p_paws, y_paws)
        print(f"  [PUBLIC DATA] PAWS-X es: {len(y_paws)} items (2-way, chance=50.0%)", flush=True)
    except Exception as e:
        print(f"  [WARN] PAWS-X load failed: {e}", flush=True)

    # 3. XNLI (Spanish test, first 1,500 items, 3-way entailment/neutral/contradiction)
    try:
        ds_xnli = load_dataset("facebook/xnli", "es", split="test")
        n_lim = 20 if dry_run else min(1500, len(ds_xnli))
        p_xnli, y_xnli = [], []
        for i in range(n_lim):
            r = ds_xnli[i]
            prompt = f"Premisa: {r['premise'].strip()}\nHipótesis: {r['hypothesis'].strip()}\nRelación:"
            p_xnli.append((prompt, [" implica.", " es neutral.", " contradice."]))
            y_xnli.append(int(r["label"]))
        bench_items["xnli_es"] = (p_xnli, y_xnli)
        print(f"  [PUBLIC DATA] XNLI es: {len(y_xnli)} items (3-way, chance=33.3%)", flush=True)
    except Exception as e:
        print(f"  [WARN] XNLI load failed: {e}", flush=True)

    # Load 154M checkpoints (in dry_run build tiny dummy models so CPU smoke test works offline!)
    results: Dict[str, Dict] = {"benchmarks": list(bench_items.keys()), "models": {}, "paired_mcnemar": {}}
    per_item_ok: Dict[str, Dict[str, List[bool]]] = {}

    if dry_run:
        eval_specs = [
            ("dendron_h2_150m", build_25m_variant("dendron_h2", tok.vocab_size, device, seed=1, seq_len=512, dry_run=True), False),
            ("transformer_150m", build_25m_variant("transformer", tok.vocab_size, device, seed=1, seq_len=512, dry_run=True), False),
        ]
        for mname, mod, ab_g in eval_specs:
            results["models"][mname] = {}
            per_item_ok[mname] = {}
            for bname, (p_list, y_list) in bench_items.items():
                ps, pm = score_mc_choices_bf16(mod, tok, device, p_list, ablate_global_attn=ab_g)
                ok_s = [a == b for a, b in zip(ps, y_list)]
                ok_m = [a == b for a, b in zip(pm, y_list)]
                n = max(1, len(y_list))
                results["models"][mname][bname] = {
                    "n": n,
                    "acc_sum": round(sum(ok_s) / n, 4),
                    "acc_mean_norm": round(sum(ok_m) / n, 4),
                    "ci95_mean_norm": list(wilson_ci95(sum(ok_m), n)),
                }
                per_item_ok[mname][bname] = ok_m
    else:
        ckpts = ensure_checkpoints(ckpt_dir, hf_repo)
        # Evaluate Dendron-H2-150M (Full + 0-Attn) and Transformer-150M
        m_den, _ = load_model_from_ckpt(ckpts["glypton_trackh_dendron_h2_150m.pt"], device, use_triton=True)
        for mname, ab_g in [("dendron_h2_150m", False), ("dendron_h2_150m_0attn", True)]:
            results["models"][mname] = {}
            per_item_ok[mname] = {}
            for bname, (p_list, y_list) in bench_items.items():
                ps, pm = score_mc_choices_bf16(m_den, tok, device, p_list, ablate_global_attn=ab_g)
                ok_s = [a == b for a, b in zip(ps, y_list)]
                ok_m = [a == b for a, b in zip(pm, y_list)]
                n = max(1, len(y_list))
                results["models"][mname][bname] = {
                    "n": n,
                    "acc_sum": round(sum(ok_s) / n, 4),
                    "acc_mean_norm": round(sum(ok_m) / n, 4),
                    "ci95_mean_norm": list(wilson_ci95(sum(ok_m), n)),
                }
                per_item_ok[mname][bname] = ok_m
                print(f"  [{mname} | {bname}] acc_mean={sum(ok_m)/n*100:.2f}% | acc_sum={sum(ok_s)/n*100:.2f}% (n={n})", flush=True)
        del m_den
        gc.collect()
        torch.cuda.empty_cache()

        m_trf, _ = load_model_from_ckpt(ckpts["glypton_trackh_transformer_150m.pt"], device, use_triton=False)
        results["models"]["transformer_150m"] = {}
        per_item_ok["transformer_150m"] = {}
        for bname, (p_list, y_list) in bench_items.items():
            ps, pm = score_mc_choices_bf16(m_trf, tok, device, p_list, ablate_global_attn=False)
            ok_s = [a == b for a, b in zip(ps, y_list)]
            ok_m = [a == b for a, b in zip(pm, y_list)]
            n = max(1, len(y_list))
            results["models"]["transformer_150m"][bname] = {
                "n": n,
                "acc_sum": round(sum(ok_s) / n, 4),
                "acc_mean_norm": round(sum(ok_m) / n, 4),
                "ci95_mean_norm": list(wilson_ci95(sum(ok_m), n)),
            }
            per_item_ok["transformer_150m"][bname] = ok_m
            print(f"  [transformer_150m | {bname}] acc_mean={sum(ok_m)/n*100:.2f}% | acc_sum={sum(ok_s)/n*100:.2f}% (n={n})", flush=True)
        del m_trf
        gc.collect()
        torch.cuda.empty_cache()

    for bname in bench_items:
        results["paired_mcnemar"][bname] = exact_mcnemar(
            per_item_ok["dendron_h2_150m"][bname],
            per_item_ok["transformer_150m"][bname],
        )

    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return results


# =============================================================================
# 4. Stage D — Pure Standard Public English Benchmark (WikiText-103 + LAMBADA)
#    Official GPT-2 Tokenizer (V=50,257, tied embeddings), ZERO synthetic data!
# =============================================================================
@torch.no_grad()
def eval_en_lm_full(
    model: nn.Module,
    tok_arr: np.ndarray,
    total_utf8_bytes: int,
    device: torch.device,
    seq_len: int = 1024,
    batch_size: int = 8,
) -> Dict:
    model.eval()
    use_bf16 = device.type == "cuda"
    n_seqs = (len(tok_arr) - 1) // seq_len
    tot_nats, tot_toks = 0.0, 0
    for s0 in range(0, n_seqs, batch_size):
        s1 = min(s0 + batch_size, n_seqs)
        xs = np.stack([tok_arr[k * seq_len : (k + 1) * seq_len] for k in range(s0, s1)]).astype(np.int64)
        ys = np.stack([tok_arr[k * seq_len + 1 : (k + 1) * seq_len + 1] for k in range(s0, s1)]).astype(np.int64)
        x_t = torch.from_numpy(xs).to(device)
        y_t = torch.from_numpy(ys).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            lg = model(x_t)
        tot_nats += float(F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), y_t.reshape(-1), reduction="sum").item())
        tot_toks += int(ys.size)
    eval_bytes = int(total_utf8_bytes * (tot_toks / max(1, len(tok_arr))))
    npt = tot_nats / max(1, tot_toks)
    bpb = (tot_nats / math.log(2.0)) / max(1, eval_bytes)
    return {
        "ppl_tok": round(math.exp(min(30.0, npt)), 4),
        "bpb": round(bpb, 6),
        "loss_nats": round(npt, 6),
        "n_blocks": n_seqs,
        "total_tokens": tot_toks,
    }


@torch.no_grad()
def eval_lambada_openai(
    model: nn.Module,
    enc_fn,
    eos_id: int,
    texts: List[str],
    device: torch.device,
) -> Dict:
    """Standard OpenAI LAMBADA last-word exact match + target-word perplexity."""
    model.eval()
    use_bf16 = device.type == "cuda"
    max_len = model.cfg.max_seq_len
    n_exact, tot_nats, tot_toks, n_eval = 0, 0.0, 0, 0
    for txt in texts:
        t = txt.strip()
        idx = t.rfind(" ")
        if idx <= 0:
            continue
        ctx_str, tgt_str = t[:idx], t[idx:]  # Keep leading space for GPT-2 BPE!
        ctx_ids = enc_fn(ctx_str)
        tgt_ids = enc_fn(tgt_str)
        if not ctx_ids or not tgt_ids:
            continue
        full = (ctx_ids + tgt_ids)[-max_len:]
        clen = len(tgt_ids)
        if len(full) <= clen:
            continue
        inp = torch.tensor([full[:-1]], dtype=torch.long, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            lg = model(inp).float()
        start_p = len(full) - 1 - clen
        logits_tgt = lg[0, start_p : start_p + clen]
        tgt_t = torch.tensor(full[-clen:], dtype=torch.long, device=device)
        preds = logits_tgt.argmax(dim=-1)
        if torch.equal(preds, tgt_t):
            n_exact += 1
        tot_nats += float(F.cross_entropy(logits_tgt, tgt_t, reduction="sum").item())
        tot_toks += clen
        n_eval += 1
    acc = n_exact / max(1, n_eval)
    ci = wilson_ci95(n_exact, max(1, n_eval))
    return {
        "n_items": n_eval,
        "exact_match": round(acc, 4),
        "ci95": list(ci),
        "target_ppl": round(math.exp(min(30.0, tot_nats / max(1, tot_toks))), 4),
    }


def run_stage_d_public_english(
    cache_dir: Path,
    device: torch.device,
    out_dir: Path,
    en_tokens: int = 100_000_000,
    seed: int = 42,
    dry_run: bool = False,
) -> Dict:
    out_path = out_dir / "stage_d_public_english_wikitext103.json"
    if out_path.exists() and not dry_run:
        print(f"[SKIP DONE] Stage D already saved in {out_path.name}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    print("\n================ STAGE D: PUBLIC ENGLISH BENCHMARK (WIKITEXT-103 + LAMBADA, GPT-2 BPE) ================", flush=True)
    try:
        import tiktoken
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tiktoken"], check=True)
        import tiktoken
    try:
        from datasets import load_dataset
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasets"], check=True)
        from datasets import load_dataset

    enc = tiktoken.get_encoding("gpt2")
    vocab_size = enc.n_vocab  # Exact 50,257 official GPT-2 vocabulary!
    eos_id = enc.eot_token

    def enc_fn(s: str) -> List[int]:
        return enc.encode(s, disallowed_special=())

    wt_tr_npy = cache_dir / "wt103_train_gpt2.npy"
    wt_va_npy = cache_dir / "wt103_val_gpt2.npy"
    wt_te_npy = cache_dir / "wt103_test_gpt2.npy"
    wt_meta_json = cache_dir / "wt103_meta.json"

    if not wt_tr_npy.exists() or dry_run:
        t0 = time.perf_counter()
        if dry_run:
            dummy_txt = ("The quick brown fox jumps over the lazy dog in standard English prose. " * 200)
            arr = np.asarray(enc_fn(dummy_txt), dtype=np.uint16)
            wt_tr, wt_va, wt_te = arr, arr[:2048], arr[:2048]
            meta = {"val_bytes": len(dummy_txt.encode("utf-8")) // 2, "test_bytes": len(dummy_txt.encode("utf-8")) // 2}
        else:
            ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")
            def encode_split(split_name: str) -> Tuple[np.ndarray, int]:
                lines = [t for t in ds[split_name]["text"] if t]
                joined = "".join(lines)
                n_bytes = len(joined.encode("utf-8"))
                # Encode in chunks of 2,000 lines for speed & low RAM
                ids: List[int] = []
                for i in range(0, len(lines), 2000):
                    ids.extend(enc_fn("".join(lines[i : i + 2000])))
                return np.asarray(ids, dtype=np.uint16), n_bytes
            wt_tr, tr_b = encode_split("train")
            wt_va, va_b = encode_split("validation")
            wt_te, te_b = encode_split("test")
            np.save(wt_tr_npy, wt_tr)
            np.save(wt_va_npy, wt_va)
            np.save(wt_te_npy, wt_te)
            meta = {"train_bytes": tr_b, "val_bytes": va_b, "test_bytes": te_b}
            wt_meta_json.write_text(json.dumps(meta), encoding="utf-8")
            print(f"  [WT-103 OK] {time.perf_counter()-t0:.1f}s | train={len(wt_tr)/1e6:.2f}M tok | val={len(wt_va):,} | test={len(wt_te):,}", flush=True)
    else:
        wt_tr = np.load(wt_tr_npy, mmap_mode="r")
        wt_va = np.load(wt_va_npy)
        wt_te = np.load(wt_te_npy)
        meta = json.loads(wt_meta_json.read_text(encoding="utf-8"))

    # Load LAMBADA OpenAI test set (1,500 items for clean speed & narrow CIs)
    lambada_texts: List[str] = []
    if dry_run:
        lambada_texts = ["The astronomer pointed the telescope toward the bright silver moon"] * 12
    else:
        for repo_c, cfg_c, sp_c in [("EleutherAI/lambada_openai", "en", "test"), ("cimec/lambada", None, "test")]:
            try:
                ds_l = load_dataset(repo_c, cfg_c, split=sp_c) if cfg_c else load_dataset(repo_c, split=sp_c)
                lambada_texts = [r["text"] for r in ds_l][:1500]
                print(f"  [LAMBADA OK] Loaded {len(lambada_texts)} items from {repo_c}", flush=True)
                break
            except Exception as e:
                print(f"  [LAMBADA WARN] {repo_c} failed: {e}", flush=True)

    SEQ_LEN = 256 if dry_run else 1024
    use_bf16 = device.type == "cuda"
    stage_d_res = {"tokenizer": "official_gpt2_tiktoken", "vocab_size": vocab_size, "en_tokens": en_tokens, "seed": seed, "models": {}}

    for variant in ["dendron_h2", "gdn_h2_plain", "transformer"]:
        v_json = out_dir / f"stage_d_en_{variant}.json"
        if v_json.exists() and not dry_run:
            stage_d_res["models"][variant] = json.loads(v_json.read_text(encoding="utf-8"))
            print(f"[SKIP DONE] English {variant} already saved", flush=True)
            continue

        model = build_english_gpt2_variant(variant, vocab_size, device, seed=seed, seq_len=SEQ_LEN, dry_run=dry_run)
        opt = MuonHybridOpt(model, lr=1.2e-3, wd=0.02)
        micro_bs = 2 if dry_run else 8
        grad_accum = 2 if dry_run else 2  # 16,384 tok/step
        toks_per_step = micro_bs * grad_accum * SEQ_LEN
        total_steps = 6 if dry_run else max(1, en_tokens // toks_per_step)
        warmup = 1 if dry_run else 150
        n_tr = len(wt_tr) - SEQ_LEN - 1
        rng = np.random.default_rng(seed * 733 + 19)
        use_sp_reg = (variant == "dendron_h2")

        print(f"\n=== [ENGLISH WT-103 | {variant}] params={model.param_count():,} (tied GPT-2) | kv={model.kv_cache_layers()} | steps={total_steps} ({total_steps*toks_per_step/1e6:.1f}M tok) ===", flush=True)
        t0 = time.perf_counter()
        rollbacks, lr_scale = 0, 1.0
        last_good_sd = {k: v.detach().to(dtype=torch.bfloat16, device="cpu").clone() for k, v in model.state_dict().items()}

        for step in range(1, total_steps + 1):
            model.train()
            opt.zero_grad()
            base_lr = (
                1.2e-3 * (step / max(1, warmup))
                if step <= warmup
                else (1.2e-4 + 0.5 * (1.2e-3 - 1.2e-4) * (1.0 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup))))
            )
            opt.set_lr(base_lr * lr_scale)
            acc_loss = 0.0
            for _ in range(grad_accum):
                gs = rng.integers(0, n_tr, size=micro_bs)
                batch = np.stack([wt_tr[s : s + SEQ_LEN + 1] for s in gs]).astype(np.int64)
                x_t = torch.from_numpy(batch[:, :-1]).to(device, non_blocking=True)
                y_t = torch.from_numpy(batch[:, 1:]).to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    lg = model(x_t)
                    ce_loss = F.cross_entropy(lg.float().reshape(-1, vocab_size), y_t.reshape(-1))
                    sp_reg = 2e-4 * model.long_write_sparsity_loss() if use_sp_reg else 0.0
                    loss = (ce_loss + sp_reg) / grad_accum
                loss.backward()
                acc_loss += float(ce_loss.detach().item()) / grad_accum

            if (not math.isfinite(acc_loss)) or acc_loss > 25.0:
                opt.zero_grad()
                model.load_state_dict({k: v.to(device=device, dtype=torch.float32) for k, v in last_good_sd.items()}, strict=True)
                rollbacks += 1
                lr_scale = max(0.25, lr_scale * 0.7)
                print(f"  [EN-ROLLBACK {variant} step={step}] loss={acc_loss:.3f} lr_scale={lr_scale:.2f}", flush=True)
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step % 300 == 0:
                last_good_sd = {k: v.detach().to(dtype=torch.bfloat16, device="cpu").clone() for k, v in model.state_dict().items()}
            if step == 1 or step % (2 if dry_run else 600) == 0 or step == total_steps:
                el = time.perf_counter() - t0
                ts = step * toks_per_step
                print(f"  [EN-{variant}] step {step:4d}/{total_steps} | tok={ts/1e6:5.1f}M | {el:6.1f}s ({ts/max(el,1e-3):7.0f} tok/s) | loss={acc_loss:.4f}", flush=True)

        train_sec = time.perf_counter() - t0
        val_m = eval_en_lm_full(model, wt_va, meta["val_bytes"], device, seq_len=SEQ_LEN)
        test_m = eval_en_lm_full(model, wt_te, meta["test_bytes"], device, seq_len=SEQ_LEN)
        lam_m = eval_lambada_openai(model, enc_fn, eos_id, lambada_texts, device) if lambada_texts else {}

        v_res = {
            "variant": variant,
            "params": model.param_count(),
            "kv_cache_layers": model.kv_cache_layers(),
            "dendron_layers": model.dendron_layers(),
            "tokens": total_steps * toks_per_step,
            "train_sec": round(train_sec, 1),
            "avg_tok_s": round((total_steps * toks_per_step) / max(train_sec, 1e-3), 0),
            "rollbacks": rollbacks,
            "wikitext103_val": val_m,
            "wikitext103_test": test_m,
            "lambada_openai": lam_m,
        }
        v_json.write_text(json.dumps(v_res, indent=2), encoding="utf-8")
        stage_d_res["models"][variant] = v_res
        print(
            f"  >>> [EN {variant}] WT-103 test PPL={test_m['ppl_tok']:.2f} (bpb={test_m['bpb']:.4f}) | "
            f"LAMBADA acc={lam_m.get('exact_match',0)*100:.2f}% (PPL={lam_m.get('target_ppl',0):.2f})",
            flush=True,
        )
        del model, opt, last_good_sd
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_path.write_text(json.dumps(stage_d_res, indent=2), encoding="utf-8")
    return stage_d_res


# =============================================================================
# 5. Master Orchestrator & Multi-Seed Statistical Aggregator
# =============================================================================
def aggregate_3seed_stats(out_dir: Path, seeds: List[int]) -> Dict:
    arms = ["dendron_h2", "gdn_h2_plain", "transformer"]
    summary: Dict[str, Dict] = {"seeds": seeds, "per_arm_mean_std": {}, "pooled_mcnemar": {}}
    per_arm_res = {a: [json.loads((out_dir / f"res_stageA_{a}_s{s}.json").read_text(encoding="utf-8")) for s in seeds] for a in arms}
    per_arm_pp = {a: [json.loads((out_dir / f"perpair_stageA_{a}_s{s}.json").read_text(encoding="utf-8")) for s in seeds] for a in arms}

    def ms(vals: List[float]) -> Dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {"mean": round(float(arr.mean()), 4), "std": round(float(arr.std(ddof=1) if len(arr) > 1 else 0.0), 4), "per_seed": [round(float(x), 4) for x in vals]}

    for a in arms:
        rs = per_arm_res[a]
        summary["per_arm_mean_std"][a] = {
            "params": rs[0]["params"],
            "kv_cache_layers": rs[0]["kv_cache_layers"],
            "wiki_val_bpb": ms([r["wiki_val_bpb"] for r in rs]),
            "wiki_test_bpb": ms([r["sealed_bpb"]["wiki_test"]["bpb"] for r in rs]),
            "relatos_test_bpb": ms([r["sealed_bpb"]["relatos_test"]["bpb"] for r in rs]),
            "explicaciones_test_bpb": ms([r["sealed_bpb"]["explicaciones_test"]["bpb"] for r in rs]),
            "sealed_mn_sum": ms([r["sealed_mara_nilo"]["official_sum"]["both_ok"] * 100.0 for r in rs]),
            "sealed_mn_qa": ms([r["sealed_mara_nilo"]["diag_qa"]["both_ok"] * 100.0 for r in rs]),
            "sealed_roles": ms([r["sealed_mara_nilo"]["by_family_sum"].get("identidad_y_roles", {}).get("both_ok", 0.0) * 100.0 for r in rs]),
            "sealed_upd": ms([r["sealed_mara_nilo"]["by_family_sum"].get("actualizacion_estado", {}).get("both_ok", 0.0) * 100.0 for r in rs]),
            "sealed_neg": ms([r["sealed_mara_nilo"]["by_family_sum"].get("composicion_y_negacion", {}).get("both_ok", 0.0) * 100.0 for r in rs]),
            "sealed_icl": ms([r["sealed_mara_nilo"]["by_family_sum"].get("aprendizaje_en_contexto", {}).get("both_ok", 0.0) * 100.0 for r in rs]),
            "sealed_d16": ms([r["sealed_mara_nilo"]["memoria_by_distance_sum"].get("d16", {}).get("both_ok", 0.0) * 100.0 for r in rs]),
            "sealed_d64": ms([r["sealed_mara_nilo"]["memoria_by_distance_sum"].get("d64", {}).get("both_ok", 0.0) * 100.0 for r in rs]),
            "sealed_d256": ms([r["sealed_mara_nilo"]["memoria_by_distance_sum"].get("d256", {}).get("both_ok", 0.0) * 100.0 for r in rs]),
            "sealed_d1024": ms([r["sealed_mara_nilo"]["memoria_by_distance_sum"].get("d1024", {}).get("both_ok", 0.0) * 100.0 for r in rs]),
            "avg_tok_s": ms([r["avg_tok_s"] for r in rs]),
        }

    # Exact pooled McNemar across all 3 seeds x 3,250 pairs (= 9,750 paired observations!)
    for a, b in [("dendron_h2", "gdn_h2_plain"), ("dendron_h2", "transformer"), ("gdn_h2_plain", "transformer")]:
        vec_a_sum, vec_b_sum, vec_a_qa, vec_b_qa = [], [], [], []
        by_fam_a: Dict[str, List[bool]] = {}
        by_fam_b: Dict[str, List[bool]] = {}
        by_dist_a: Dict[str, List[bool]] = {}
        by_dist_b: Dict[str, List[bool]] = {}
        for si in range(len(seeds)):
            pa, pb = per_arm_pp[a][si], per_arm_pp[b][si]
            for pid in sorted(pa.keys()):
                ea, eb = pa[pid], pb[pid]
                vec_a_sum.append(bool(ea["sum_both"]))
                vec_b_sum.append(bool(eb["sum_both"]))
                if "qa_both" in ea and "qa_both" in eb:
                    vec_a_qa.append(bool(ea["qa_both"]))
                    vec_b_qa.append(bool(eb["qa_both"]))
                fam = ea["family"]
                by_fam_a.setdefault(fam, []).append(bool(ea["sum_both"]))
                by_fam_b.setdefault(fam, []).append(bool(eb["sum_both"]))
                if fam == "memoria_distancia" and ea.get("dist"):
                    dk = f"d{ea['dist']}"
                    by_dist_a.setdefault(dk, []).append(bool(ea["sum_both"]))
                    by_dist_b.setdefault(dk, []).append(bool(eb["sum_both"]))
        summary["pooled_mcnemar"][f"{a}_vs_{b}"] = {
            "overall_sum": exact_mcnemar(vec_a_sum, vec_b_sum),
            "overall_qa": exact_mcnemar(vec_a_qa, vec_b_qa) if vec_a_qa else {},
            "by_family_sum": {f: exact_mcnemar(by_fam_a[f], by_fam_b[f]) for f in sorted(by_fam_a)},
            "by_distance_sum": {d: exact_mcnemar(by_dist_a[d], by_dist_b[d]) for d in sorted(by_dist_a, key=lambda x: int(x[1:]))},
        }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--sealed-dir", type=str, required=True)
    ap.add_argument("--out-dir", type=str, default=str(ROOT / "results" / "tmlr_hardening"))
    ap.add_argument("--cache-dir", type=str, default="/tmp/glypton_tmlr_cache")
    ap.add_argument("--ckpt-150m-dir", type=str, default="/tmp/glypton_150m_ckpts")
    ap.add_argument("--hf-repo", type=str, default="luisagreda-aidev/glypton-dendron-h2-150m-trackh")
    ap.add_argument("--hf-mb", type=int, default=260)
    ap.add_argument("--seeds", type=str, default="42,137,2026")
    ap.add_argument("--f1-tokens", type=int, default=60_000_000)
    ap.add_argument("--f2-tokens", type=int, default=25_000_000)
    ap.add_argument("--en-tokens", type=int, default=100_000_000)
    ap.add_argument("--stages", type=str, default="A,B,C,D", help="Comma-separated stages to execute: A,B,C,D")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    sealed_dir = Path(args.sealed_dir)
    out_dir = Path(args.out_dir)
    cache_dir = Path(args.cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    stages = {s.strip().upper() for s in args.stages.split(",") if s.strip()}
    seeds = [42, 137] if args.dry_run else [int(x.strip()) for x in args.seeds.split(",") if x.strip()]

    bpe_path = data_dir / "bpe_2048.json"
    val_mn_path = data_dir / "val_diagnostico_lm2.json"
    tok = ByteBpeTokenizer(bpe_path)
    SEQ_LEN = 256 if args.dry_run else 1024

    print(
        f"=== GLYPTON-DENDRON-H2 TMLR JOURNAL-HARDENING SUITE | dev={device} | triton={HAS_TRITON} | "
        f"stages={sorted(stages)} | seeds={seeds} | dry_run={args.dry_run} ===",
        flush=True,
    )

    master: Dict = {
        "suite": "Glypton-Dendron-H2 TMLR Journal-Hardening Suite",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "stages_run": sorted(stages),
    }

    # ---- STAGE C FIRST (fast ~5 min): Public Spanish Benchmarks on Frozen 154M Track H ----
    if "C" in stages:
        master["stage_c_public_spanish_154m"] = run_stage_c_public_spanish_154m(
            bpe_path=bpe_path, ckpt_dir=Path(args.ckpt_150m_dir),
            hf_repo=args.hf_repo, device=device, out_dir=out_dir, dry_run=args.dry_run,
        )
        (out_dir / "resultados_tmlr_hardening.json").write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---- STAGE D SECOND (~45 min): Pure Standard Public English Benchmark (WikiText-103 + LAMBADA) ----
    if "D" in stages:
        master["stage_d_public_english_wikitext103"] = run_stage_d_public_english(
            cache_dir=cache_dir, device=device, out_dir=out_dir,
            en_tokens=args.en_tokens, seed=seeds[0], dry_run=args.dry_run,
        )
        (out_dir / "resultados_tmlr_hardening.json").write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build Spanish training + sealed caches only if Stage A or B requested
    if "A" in stages or "B" in stages:
        gen_bin = cache_dir / f"gen_es_{SEQ_LEN}.npy"
        conv_t_bin = cache_dir / f"conv_t_{SEQ_LEN}.npy"
        conv_w_bin = cache_dir / f"conv_w_{SEQ_LEN}.npy"
        sents_json = cache_dir / "wiki_sents.json"
        vw_bin, vr_bin = cache_dir / "val_wiki.npy", cache_dir / "val_rel.npy"

        if not gen_bin.exists():
            t0 = time.perf_counter()
            wiki_val_docs = split_raw_docs((data_dir / "wiki_val.txt").read_text(encoding="utf-8", errors="replace"))
            rel_val_docs = split_raw_docs((data_dir / "relatos_val.txt").read_text(encoding="utf-8", errors="replace"))
            exp_val_docs = split_raw_docs((data_dir / "explicaciones_val.txt").read_text(encoding="utf-8", errors="replace"))
            # Also deduplicate against sealed test corpora strictly!
            sealed_fps: Set[str] = set()
            for sf in ("wiki_test.txt", "relatos_test.txt", "explicaciones_test.txt"):
                for d in split_raw_docs((sealed_dir / sf).read_text(encoding="utf-8", errors="replace")):
                    sealed_fps.add(d[:140].lower().strip())
            val_fps = {d[:140].lower().strip() for d in (wiki_val_docs + rel_val_docs + exp_val_docs)} | sealed_fps

            if args.dry_run:
                gen_docs = split_raw_docs((data_dir / "wiki_train.txt").read_text(encoding="utf-8", errors="replace"))[:60]
                conv_docs = split_raw_docs((data_dir / "dialogo_es_conv.txt").read_text(encoding="utf-8", errors="replace"))[:40]
                wiki_val_docs, rel_val_docs = wiki_val_docs[:10], rel_val_docs[:10]
            else:
                gen_docs = (
                    split_raw_docs((data_dir / "wiki_train.txt").read_text(encoding="utf-8", errors="replace"))
                    + split_raw_docs((data_dir / "relatos_train.txt").read_text(encoding="utf-8", errors="replace"))
                    + split_raw_docs((data_dir / "relatos_train_contrafactual.txt").read_text(encoding="utf-8", errors="replace"))
                )
                extra_conv: List[str] = []
                if args.hf_mb > 0:
                    try:
                        from datasets import load_dataset
                    except ImportError:
                        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasets"], check=True)
                        from datasets import load_dataset
                    try:
                        ds = load_dataset("wikimedia/wikipedia", "20231101.es", split="train", streaming=True)
                        tot_b, cap_b, seen_r = 0, int(args.hf_mb * 1024 * 1024), 0
                        for row in ds:
                            seen_r += 1
                            if seen_r <= 25_000:
                                continue
                            txt = (row.get("text") or "").strip()
                            title = (row.get("title") or "").strip()
                            if len(txt) < 400 or txt[:140].lower().strip() in val_fps:
                                continue
                            clip = txt[:10000]
                            gen_docs.append(clip)
                            tot_b += len(clip.encode("utf-8", errors="ignore"))
                            if len(extra_conv) < 16_000 and 4 <= len(title) <= 60 and not title[0].isdigit() and not any(c in title for c in "():/"):
                                paras = [p.strip() for p in clip.split("\n\n") if len(p.strip()) >= 110]
                                if paras:
                                    extra_conv.append(f"<USER> Explícame brevemente qué es {title}.\n<ASST> {paras[0][:500].strip()}")
                            if tot_b >= cap_b:
                                break
                        print(f"[DATA HF ES OK] +{tot_b/1e6:.1f} MB fresh Wiki ES | +{len(extra_conv):,} fresh QA", flush=True)
                    except Exception as e:
                        print(f"[DATA HF ES WARN] {e}", flush=True)
                conv_docs = split_raw_docs((data_dir / "dialogo_es_conv.txt").read_text(encoding="utf-8", errors="replace")) + extra_conv

            wiki_sents: List[str] = []
            for wd in gen_docs[:40_000]:
                for s in re.split(r"(?<=[.!?])\s+", wd):
                    s = s.strip()
                    if 48 <= len(s) <= 210 and s[0].isupper() and s.endswith(".") and "==" not in s:
                        wiki_sents.append(s)
                        if len(wiki_sents) >= (1200 if args.dry_run else 80_000):
                            break
                if len(wiki_sents) >= (1200 if args.dry_run else 80_000):
                    break
            sents_json.write_text(json.dumps(wiki_sents, ensure_ascii=False), encoding="utf-8")

            random.Random(20270901).shuffle(gen_docs)
            n_w = 1 if args.dry_run else min(8, max(2, (os.cpu_count() or 4) // 2))
            np.save(gen_bin, parallel_tokenize_flat(gen_docs, bpe_path, n_workers=n_w))
            random.Random(20270901).shuffle(conv_docs)
            ct, cw = pack_conv_docs(conv_docs, tok, SEQ_LEN, ans_weight=3.0)
            np.save(conv_t_bin, ct)
            np.save(conv_w_bin, cw)
            np.save(vw_bin, parallel_tokenize_flat(wiki_val_docs, bpe_path, n_workers=1))
            np.save(vr_bin, parallel_tokenize_flat(rel_val_docs, bpe_path, n_workers=1))
            print(f"[ES DATA CACHE OK] {time.perf_counter()-t0:.1f}s | sents={len(wiki_sents):,} | conv_blocks={ct.shape[0]:,}", flush=True)

        gen_arr = np.load(gen_bin, mmap_mode="r")
        conv_t, conv_w = np.load(conv_t_bin, mmap_mode="r"), np.load(conv_w_bin, mmap_mode="r")
        val_wiki, val_rel = np.load(vw_bin), np.load(vr_bin)
        wiki_sents = json.loads(sents_json.read_text(encoding="utf-8"))

        # Tokenize untouched sealed corpora once
        sealed_toks: Dict[str, np.ndarray] = {}
        for cname in ("wiki_test", "relatos_test", "explicaciones_test"):
            sb = cache_dir / f"sealed_{cname}.npy"
            if not sb.exists():
                sdocs = split_raw_docs((sealed_dir / f"{cname}.txt").read_text(encoding="utf-8", errors="replace"))
                np.save(sb, parallel_tokenize_flat(sdocs, bpe_path, n_workers=1))
            sealed_toks[cname] = np.load(sb)
        sealed_raw = json.loads((sealed_dir / "banco_mara_nilo_v2_sellado.json").read_text(encoding="utf-8"))
        sealed_pairs = sealed_raw.get("pairs", sealed_raw)

        # ---- STAGE A: 3-Way x 3-Seed ----
        if "A" in stages:
            print("\n================ STAGE A: 3-WAY x 3-SEED BIOPHYSICAL COMPARISON (25.5M) ================", flush=True)
            stage_a_runs = {}
            for s in seeds:
                for variant in ["dendron_h2", "gdn_h2_plain", "transformer"]:
                    rid = f"stageA_{variant}_s{s}"
                    stage_a_runs[rid] = train_and_eval_spanish_25m(
                        run_id=rid, variant=variant, seed=s,
                        gen_arr=gen_arr, conv_t=conv_t, conv_w=conv_w,
                        val_wiki=val_wiki, val_rel=val_rel,
                        sealed_toks=sealed_toks, sealed_pairs=sealed_pairs,
                        wiki_sents=wiki_sents, val_mn_path=val_mn_path,
                        tok=tok, device=device, out_dir=out_dir,
                        f1_tokens=args.f1_tokens, f2_tokens=args.f2_tokens,
                        dry_run=args.dry_run,
                    )
            master["stage_a_3seed"] = aggregate_3seed_stats(out_dir, seeds)
            (out_dir / "resultados_tmlr_hardening.json").write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")

        # ---- STAGE B: Leave-One-Out Single-Primitive Biophysical Ablations (seed=seeds[0]) ----
        if "B" in stages:
            s0 = seeds[0]
            print(f"\n================ STAGE B: LEAVE-ONE-OUT BIOPHYSICAL ABLATIONS (seed={s0}) ================", flush=True)
            loo_variants = ["ablate_no_delays", "ablate_no_dcaap", "ablate_no_coincidence", "ablate_no_ampa_nmda"]
            loo_res = {}
            for variant in loo_variants:
                rid = f"stageB_{variant}_s{s0}"
                loo_res[variant] = train_and_eval_spanish_25m(
                    run_id=rid, variant=variant, seed=s0,
                    gen_arr=gen_arr, conv_t=conv_t, conv_w=conv_w,
                    val_wiki=val_wiki, val_rel=val_rel,
                    sealed_toks=sealed_toks, sealed_pairs=sealed_pairs,
                    wiki_sents=wiki_sents, val_mn_path=val_mn_path,
                    tok=tok, device=device, out_dir=out_dir,
                    f1_tokens=args.f1_tokens, f2_tokens=args.f2_tokens,
                    dry_run=args.dry_run,
                )
            # Paired McNemar vs full dendron_h2 seed=s0 (if available)
            ref_pp_p = out_dir / f"perpair_stageA_dendron_h2_s{s0}.json"
            loo_mcnemar = {}
            if ref_pp_p.exists():
                ref_pp = json.loads(ref_pp_p.read_text(encoding="utf-8"))
                pids = sorted(ref_pp.keys())
                ref_sum = [bool(ref_pp[p]["sum_both"]) for p in pids]
                for variant in loo_variants:
                    vpp = json.loads((out_dir / f"perpair_stageB_{variant}_s{s0}.json").read_text(encoding="utf-8"))
                    v_sum = [bool(vpp[p]["sum_both"]) for p in pids]
                    loo_mcnemar[f"dendron_h2_vs_{variant}"] = exact_mcnemar(ref_sum, v_sum)
            master["stage_b_leave_one_out"] = {"seed": s0, "runs": loo_res, "mcnemar_vs_full_dendron": loo_mcnemar}
            (out_dir / "resultados_tmlr_hardening.json").write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")

    final_p = out_dir / "resultados_tmlr_hardening.json"
    final_p.write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[ALL TMLR HARDENING STAGES COMPLETE] Master ledger saved to {final_p}", flush=True)


if __name__ == "__main__":
    main()
