#!/usr/bin/env python3
"""
Glypton-Dendron-H2 (Paper II v2.0.0) — SINGLE OFFICIAL BLIND SEALED EVALUATION (154M Scale)
===========================================================================================
Evaluates the frozen from-scratch 154M Track H checkpoints (Dendron-H2-150M [9+3, 0.25x KV,
fused Triton-TF32] vs. Transformer-150M [12G, 1.00x KV]) ONCE AND ONLY ONCE on the untouched
sealed test suite from Paper II:
  1. banco_mara_nilo_v2_sellado.json (3,500 pairs = 7,000 items across 6 families,
     including 500 pairs each at d16, d64, d256, d1024 and 250 absent-info pairs)
  2. wiki_test.txt, relatos_test.txt, explicaciones_test.txt (100% of blocks at BOTH
     seq_len=1024 [direct parity with Paper II v1.0.0 25.5M] and native seq_len=2048)
  3. Dual Causal Ablation on Dendron-H2-150M on the sealed test sets:
       - ablate_memory=True (mute all 9 DendronM2 layers)
       - ablate_global_attn=True (mute all 3 Global Attention layers -> 0 attention!)
  4. Phase-2 0-BP (Phase2BankV3) Sealed-Test Drift, False-Latch & SHA-256 Immutability Audit
  5. Exact Paired Statistical Significance (two-sided exact McNemar p-values + 95% Wilson CIs)
     comparing Dendron-H2-150M vs. Transformer-150M on identical 3,250 active sealed pairs

ZERO training, ZERO hyperparameter tuning, ZERO peeking. Full SHA-256 ledger embedded.
"""
from __future__ import annotations

import argparse
import datetime
import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from glypton_dendron_h2 import (
    HAS_TRITON,
    ByteBpeTokenizer,
    GlyptonDualBackboneV2,
    ModelCfg,
    Phase2BankV3,
    exact_mcnemar,
    split_raw_docs,
    wilson_ci95,
)

EXPECTED_CKPT_SHAS = {
    "glypton_trackh_dendron_h2_150m.pt": "590107a170befb192e8dd023f13e5d4c7dabba694fb74f5ccf7145cd39a5eef0",
    "glypton_trackh_transformer_150m.pt": "8969ecb8e0e34762b2cbc11bf1bb398852628663b7c937d594c2b16b5e2d1ba0",
    "glypton_dendron_h2_150m_trackh_dual_v3.pt": "999d6f0510345d17382165ff88de3ebf7b7252fc5ffad50e47c1ffeea8425528",
}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_checkpoints(ckpt_dir: Path, hf_repo: str) -> Dict[str, Path]:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}
    for fname, exp_sha in EXPECTED_CKPT_SHAS.items():
        local_p = ckpt_dir / fname
        if not local_p.is_file():
            from huggingface_hub import hf_hub_download
            print(f"[HF] Downloading {fname} from {hf_repo}...", flush=True)
            dl = hf_hub_download(repo_id=hf_repo, filename=fname, local_dir=str(ckpt_dir))
            local_p = Path(dl)
        got_sha = file_sha256(local_p)
        assert got_sha == exp_sha, f"SHA-256 mismatch for {fname}: got {got_sha}, expected {exp_sha}"
        print(f"[CKPT SHA-256 OK] {fname} ({got_sha[:16]}...)", flush=True)
        paths[fname] = local_p
    return paths


def load_model_from_ckpt(ckpt_path: Path, device: torch.device, use_triton: bool = True) -> Tuple[GlyptonDualBackboneV2, Dict]:
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_d = dict(raw["cfg"])
    if isinstance(cfg_d.get("global_attn_layers"), list):
        cfg_d["global_attn_layers"] = tuple(cfg_d["global_attn_layers"])
    if isinstance(cfg_d.get("delays"), list):
        cfg_d["delays"] = tuple(cfg_d["delays"])
    cfg_d["use_triton"] = bool(use_triton and cfg_d.get("arch") == "dendron_h2" and device.type == "cuda" and HAS_TRITON)
    cfg_d["triton_ieee"] = False
    cfg = ModelCfg(**cfg_d)
    model = GlyptonDualBackboneV2(cfg).to(device)
    sd = raw.get("state_dict") or raw.get("phase1_trackh_state_dict")
    model.load_state_dict({k: v.to(device=device, dtype=torch.float32) for k, v in sd.items()}, strict=True)
    model.eval()
    return model, raw


@torch.no_grad()
def eval_bpb_full_bf16(
    model: nn.Module,
    tok_arr: np.ndarray,
    tok: ByteBpeTokenizer,
    device: torch.device,
    seq_len: int = 1024,
    batch_size: int = 8,
    ablate_memory: bool = False,
    ablate_global_attn: bool = False,
) -> Dict:
    model.eval()
    use_bf16 = device.type == "cuda"
    n_seqs = (len(tok_arr) - 1) // seq_len
    tot_nats, tot_bytes, tot_toks = 0.0, 0, 0
    for s0 in range(0, n_seqs, batch_size):
        s1 = min(s0 + batch_size, n_seqs)
        xs = np.stack([tok_arr[k * seq_len : (k + 1) * seq_len] for k in range(s0, s1)]).astype(np.int64)
        ys = np.stack([tok_arr[k * seq_len + 1 : (k + 1) * seq_len + 1] for k in range(s0, s1)]).astype(np.int64)
        x_t = torch.from_numpy(xs).to(device)
        y_t = torch.from_numpy(ys).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            lg = model(x_t, ablate_memory=ablate_memory, ablate_global_attn=ablate_global_attn)
        tot_nats += float(F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), y_t.reshape(-1), reduction="sum").item())
        tot_bytes += int(tok.token_byte_lens[ys].sum())
        tot_toks += int(ys.size)
    bpb = (tot_nats / math.log(2.0)) / max(1, tot_bytes)
    npt = tot_nats / max(1, tot_toks)
    return {
        "bpb": round(bpb, 6),
        "ppl_tok": round(math.exp(min(30.0, npt)), 4),
        "seq_len": seq_len,
        "n_blocks": n_seqs,
        "total_tokens": tot_toks,
        "total_bytes": tot_bytes,
    }


@torch.no_grad()
def score_candidates_batched_bf16(
    model: nn.Module,
    tok: ByteBpeTokenizer,
    device: torch.device,
    items: List[Tuple[str, str]],
    ablate_memory: bool = False,
    ablate_global_attn: bool = False,
) -> List[Tuple[float, float]]:
    model.eval()
    use_bf16 = device.type == "cuda"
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
        bs = 4 if cur_max_l > 900 else (8 if cur_max_l > 450 else 16)
        chunk = encoded[pos : pos + bs]
        pos += len(chunk)
        max_inp = max(len(t[2]) - 1 for t in chunk)
        inp = torch.full((len(chunk), max_inp), tok.eos_id, dtype=torch.long, device=device)
        for bi, (_, _, full, _) in enumerate(chunk):
            L = len(full) - 1
            inp[bi, :L] = torch.tensor(full[:-1], dtype=torch.long, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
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
    model: nn.Module,
    sealed_pairs: List[Dict],
    tok: ByteBpeTokenizer,
    device: torch.device,
    ablate_memory: bool = False,
    ablate_global_attn: bool = False,
) -> Tuple[Dict, Dict[str, Dict]]:
    items: List[Tuple[str, str]] = []
    meta = []
    for i, p in enumerate(sealed_pairs):
        pid = str(p.get("id", f"p{i:05d}"))
        fam = p.get("family", "unknown")
        voice = p.get("voice")
        dist_v = int(p.get("target_distance", 0) or 0)
        if fam == "informacion_ausente":
            idx0 = len(items)
            for arm in (p["a"], p["b"]):
                items.append((arm["prompt"], arm["expected"]))
                items.append((arm["prompt"], arm["rival"]))
            meta.append(("absent", pid, fam, dist_v, voice, idx0, False))
        else:
            idx0 = len(items)
            has_qa = bool(p["a"].get("prompt_qa") and p["b"].get("prompt_qa"))
            for arm in (p["a"], p["b"]):
                items.append((arm["prompt"], arm["expected"]))
                items.append((arm["prompt"], arm["rival"]))
                if has_qa:
                    items.append((arm["prompt_qa"], arm["expected"]))
                    items.append((arm["prompt_qa"], arm["rival"]))
            meta.append(("active", pid, fam, dist_v, voice, idx0, has_qa))

    scores = score_candidates_batched_bf16(
        model, tok, device, items, ablate_memory=ablate_memory, ablate_global_attn=ablate_global_attn
    )

    def new_b():
        return {"n": 0, "arm_ok": 0, "both_ok": 0, "both_wrong": 0, "same_choice": 0}

    def upd(b, r0: bool, r1: bool):
        b["n"] += 1
        b["arm_ok"] += int(r0) + int(r1)
        b["both_ok"] += int(r0 and r1)
        b["both_wrong"] += int((not r0) and (not r1))
        b["same_choice"] += int(r0 != r1)

    ov_sum, ov_mean, ov_qa = new_b(), new_b(), new_b()
    by_fam_sum: Dict[str, Dict] = {}
    by_fam_mean: Dict[str, Dict] = {}
    by_fam_qa: Dict[str, Dict] = {}
    by_dist_sum: Dict[str, Dict] = {}
    by_dist_qa: Dict[str, Dict] = {}
    by_voice_sum: Dict[str, Dict] = {}
    absent_m0, absent_m1, absent_gaps = [], [], []
    per_pair: Dict[str, Dict] = {}

    for kind, pid, fam, dist_v, voice, idx0, has_qa in meta:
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
                qe, qr = scores[base + 2][0], scores[base + 3][0]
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

    return {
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
    }, per_pair


@torch.no_grad()
def eval_phase2_v3_sealed_drift(
    base_model: GlyptonDualBackboneV2,
    dual_path: Path,
    docs_tok_by_split: Dict[str, List[List[int]]],
    tok: ByteBpeTokenizer,
    device: torch.device,
) -> Dict:
    base_sha = base_model.weights_sha256()
    dual_model, raw = load_model_from_ckpt(dual_path, device, use_triton=True)
    dual_sha = dual_model.weights_sha256()
    immutable_exact = (base_sha == dual_sha)

    empty_bank = Phase2BankV3(base_model.cfg.width, base_model.cfg.vocab_size, device)
    full_bank = Phase2BankV3(base_model.cfg.width, base_model.cfg.vocab_size, device)
    full_bank.mu_h = raw["mu_h"].to(device)
    full_bank.mu_e = raw["mu_e"].to(device)
    full_bank.sig_h = float(raw["sig_h"])
    full_bank.sig_e = float(raw["sig_e"])
    full_bank.comps = [{k: (v.to(device) if torch.is_tensor(v) else v) for k, v in c.items()} for c in raw.get("phase2_v3_comps", [])]

    splits = {}
    for sname, docs in docs_tok_by_split.items():
        nats0, nats1, nbytes, nt, latched = 0.0, 0.0, 0, 0, 0
        for seq in docs:
            if nt >= 32_768 or len(seq) < 6:
                continue
            sc = seq[:256]
            tgts = sc[1:]
            t_t = torch.tensor(tgts, device=device)
            lg0 = empty_bank.forward_combined(dual_model, sc[:-1])
            lg1 = full_bank.forward_combined(dual_model, sc[:-1])
            latched += int(full_bank.last_telemetry.get("latched_tokens", 0))
            nats0 += float(F.cross_entropy(lg0, t_t, reduction="sum").item())
            nats1 += float(F.cross_entropy(lg1, t_t, reduction="sum").item())
            nbytes += int(tok.token_byte_lens[tgts].sum())
            nt += len(tgts)
        b0 = (nats0 / math.log(2.0)) / max(1, nbytes)
        b1 = (nats1 / math.log(2.0)) / max(1, nbytes)
        splits[sname] = {
            "phase1_frozen_bpb": round(b0, 6),
            "phase2_v3_dual_bpb": round(b1, 6),
            "drift_bpb": round(b1 - b0, 6),
            "tokens_evaluated": nt,
            "latched_tokens": latched,
            "latch_rate_pct": round(100.0 * latched / max(1, nt), 4),
        }
    return {
        "base_weights_sha256": base_sha,
        "dual_base_weights_sha256": dual_sha,
        "base_immutable_exact": immutable_exact,
        "n_phase2_v3_compartments": len(full_bank.comps),
        "sealed_test_drift": splits,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sealed-dir", type=str, required=True)
    ap.add_argument("--ckpt-dir", type=str, default="/workspace/ckpts_150m")
    ap.add_argument("--hf-repo", type=str, default="luisagreda-aidev/glypton-dendron-h2-150m-trackh")
    ap.add_argument("--out", type=str, default=str(ROOT / "results" / "resultados_blind_sealed_150m.json"))
    args = ap.parse_args()

    t_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sealed_dir = Path(args.sealed_dir)
    paths = {
        "bpe": sealed_dir / "bpe_2048.json",
        "sealed_mn": sealed_dir / "banco_mara_nilo_v2_sellado.json",
        "wiki_test": sealed_dir / "wiki_test.txt",
        "relatos_test": sealed_dir / "relatos_test.txt",
        "explicaciones_test": sealed_dir / "explicaciones_test.txt",
    }
    for k, p in paths.items():
        assert p.is_file(), f"Missing sealed file {k}: {p}"

    print(f"=== SINGLE OFFICIAL BLIND SEALED EVALUATION (154M) | dev={device} | triton={HAS_TRITON} ===", flush=True)
    ckpts = ensure_checkpoints(Path(args.ckpt_dir), args.hf_repo)

    tok = ByteBpeTokenizer(paths["bpe"])
    sealed_pairs = json.loads(paths["sealed_mn"].read_text(encoding="utf-8"))["pairs"]
    print(f"[SEALED BANK] Loaded {len(sealed_pairs):,} pairs from {paths['sealed_mn'].name}", flush=True)

    test_flat: Dict[str, np.ndarray] = {}
    test_docs: Dict[str, List[List[int]]] = {}
    for sname in ("wiki_test", "relatos_test", "explicaciones_test"):
        docs = split_raw_docs(paths[sname].read_text(encoding="utf-8", errors="ignore"))
        enc_docs = [tok.encode_doc(d, add_bos=True, add_eos=True) for d in docs]
        test_docs[sname] = enc_docs
        flat = [tid for ed in enc_docs for tid in ed]
        test_flat[sname] = np.asarray(flat, dtype=np.uint16)
        print(f"  [SPLIT] {sname:20s}: {len(docs):4d} docs | {len(flat):,} tok", flush=True)

    m_den, _ = load_model_from_ckpt(ckpts["glypton_trackh_dendron_h2_150m.pt"], device, use_triton=True)
    m_trf, _ = load_model_from_ckpt(ckpts["glypton_trackh_transformer_150m.pt"], device, use_triton=False)

    out = {
        "evaluation": "Glypton-Dendron-H2 (Paper II v2.0.0) — Single Official Blind Sealed Evaluation (154M Scale)",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "sealed_inputs_sha256_ledger": {
            k: {"filename": p.name, "size_bytes": p.stat().st_size, "sha256": file_sha256(p)} for k, p in paths.items()
        },
        "checkpoints": {
            "dendron_file": ckpts["glypton_trackh_dendron_h2_150m.pt"].name,
            "dendron_file_sha256": EXPECTED_CKPT_SHAS["glypton_trackh_dendron_h2_150m.pt"],
            "dendron_weights_sha256": m_den.weights_sha256(),
            "dendron_params": m_den.param_count(),
            "dendron_layers": m_den.dendron_layers(),
            "dendron_kv_layers": m_den.kv_cache_layers(),
            "transformer_file": ckpts["glypton_trackh_transformer_150m.pt"].name,
            "transformer_file_sha256": EXPECTED_CKPT_SHAS["glypton_trackh_transformer_150m.pt"],
            "transformer_weights_sha256": m_trf.weights_sha256(),
            "transformer_params": m_trf.param_count(),
            "transformer_kv_layers": m_trf.kv_cache_layers(),
            "dual_v3_file": ckpts["glypton_dendron_h2_150m_trackh_dual_v3.pt"].name,
            "dual_v3_file_sha256": EXPECTED_CKPT_SHAS["glypton_dendron_h2_150m_trackh_dual_v3.pt"],
        },
        "models": {},
    }

    per_pair_store: Dict[str, Dict[str, Dict]] = {}
    eval_specs = [
        ("dendron_h2_150m", m_den, False, False),
        ("transformer_150m", m_trf, False, False),
        ("dendron_150m_ablate_no_dendron", m_den, True, False),
        ("dendron_150m_ablate_no_global_attn", m_den, False, True),
    ]
    for tag, model, abl_mem, abl_glob in eval_specs:
        ts = time.perf_counter()
        bpbs_1024 = {}
        bpbs_2048 = {}
        for sname in ("wiki_test", "relatos_test", "explicaciones_test"):
            bpbs_1024[sname] = eval_bpb_full_bf16(model, test_flat[sname], tok, device, seq_len=1024, batch_size=8, ablate_memory=abl_mem, ablate_global_attn=abl_glob)
            bpbs_2048[sname] = eval_bpb_full_bf16(model, test_flat[sname], tok, device, seq_len=2048, batch_size=4, ablate_memory=abl_mem, ablate_global_attn=abl_glob)
        mn_sum, pp = eval_sealed_mara_nilo(model, sealed_pairs, tok, device, ablate_memory=abl_mem, ablate_global_attn=abl_glob)
        dt = time.perf_counter() - ts
        out["models"][tag] = {
            "sealed_bpb_1024": bpbs_1024,
            "sealed_bpb_2048": bpbs_2048,
            "sealed_mara_nilo": mn_sum,
            "elapsed_sec": round(dt, 1),
        }
        per_pair_store[tag] = pp
        dist = mn_sum["memoria_by_distance_sum"]
        print(
            f"[{tag:35s}] ({dt:.1f}s) "
            f"wiki1k={bpbs_1024['wiki_test']['bpb']:.4f} wiki2k={bpbs_2048['wiki_test']['bpb']:.4f} "
            f"rel2k={bpbs_2048['relatos_test']['bpb']:.4f} exp2k={bpbs_2048['explicaciones_test']['bpb']:.4f} | "
            f"MN_sum={mn_sum['official_sum']['both_ok']*100:.2f}% (arm={mn_sum['official_sum']['arm_mean']*100:.2f}%) "
            f"MN_qa={mn_sum['diag_qa']['both_ok']*100:.2f}% | "
            f"d16={dist['d16']['both_ok']*100:.1f}% d64={dist['d64']['both_ok']*100:.1f}% "
            f"d256={dist['d256']['both_ok']*100:.1f}% d1024={dist['d1024']['both_ok']*100:.1f}%",
            flush=True,
        )

    pp_d = per_pair_store["dendron_h2_150m"]
    pp_t = per_pair_store["transformer_150m"]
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
    print("\n=== PAIRED EXACT McNEMAR (SEALED 3,250 ACTIVE PAIRS) ===", flush=True)
    print(json.dumps(mcnemar, indent=2), flush=True)

    # Free transformer before Phase-2 dual audit
    del m_trf
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    out["phase2_v3_sealed_audit"] = eval_phase2_v3_sealed_drift(
        m_den, ckpts["glypton_dendron_h2_150m_trackh_dual_v3.pt"], test_docs, tok, device
    )
    print(f"\n=== PHASE-2 V3 SEALED AUDIT ===\n{json.dumps(out['phase2_v3_sealed_audit'], indent=2)}", flush=True)

    out["total_elapsed_sec"] = round(time.perf_counter() - t_all, 1)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Blind Sealed 154M Evaluation saved in {out['total_elapsed_sec']}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
