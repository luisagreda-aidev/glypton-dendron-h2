"""
RunPod RTX 4090 (or A40 / A100 / MI300X) One-Command Validation & Scaling Suite
for Glypton-Dendron-H2 (Paper III engineering validations).

Usage:
  1) Fast ~3-5 min Validation ($0.03 on RTX 4090):
       python experiments/runpod_4090_validate.py --mode validate

  2) 150M From-Scratch Scaling with Fused Triton + BF16 (~4-6h on 1x RTX 4090):
       python experiments/runpod_4090_validate.py --mode scale150m --tokens 500000000
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
import unittest
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from glypton_dendron_h2 import (
    HAS_TRITON,
    GlyptonDualBackboneV2,
    ModelCfg,
    MuonHybridOpt,
    Phase2BankV2,
    Phase2BankV3,
    fused_wy_gated_deltanet,
    sequential_gated_deltanet,
)


def _gpu_info() -> Dict:
    if not torch.cuda.is_available():
        return {"cuda": False}
    props = torch.cuda.get_device_properties(0)
    triton_ver = None
    if HAS_TRITON:
        import triton
        triton_ver = getattr(triton, "__version__", "installed")
    return {
        "cuda": True,
        "device_name": props.name,
        "vram_gb": round(props.total_memory / (1024**3), 2),
        "compute_capability": f"{props.major}.{props.minor}",
        "torch_version": torch.__version__,
        "cuda_or_hip": torch.version.cuda or getattr(torch.version, "hip", "unknown"),
        "triton_version": triton_ver,
    }


def run_unit_suites() -> Dict:
    print("\n=== [1/4] Running Full Unit + Triton Forward/Backward Parity Suites ===")
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    suite.addTests(loader.discover(str(ROOT / "tests"), pattern="test_*.py"))
    runner = unittest.TextTestRunner(verbosity=2)
    res = runner.run(suite)
    if not res.wasSuccessful():
        raise RuntimeError(f"Unit tests failed: errors={len(res.errors)}, failures={len(res.failures)}")
    return {"tests_run": res.testsRun, "ok": True}


def bench_kernel_micro(dev: torch.device) -> List[Dict]:
    """Direct head-to-head kernel benchmark: Un-fused PyTorch vs Fused Triton (IEEE & TF32) vs SDPA."""
    print("\n=== [2/4] Micro-Benchmark: Fused Triton WY Gated DeltaNet vs Un-Fused PyTorch vs Flash/SDPA ===")
    from glypton_dendron_h2.model import chunkwise_wy_gated_deltanet

    B, H, dh = 4, 4, 128
    lengths = [512, 1024, 2048, 4096, 8192, 16384]
    out_rows = []
    for L in lengths:
        gc.collect()
        torch.cuda.empty_cache()
        q = torch.randn(B, H, L, dh, device=dev, dtype=torch.bfloat16)
        k = torch.randn(B, H, L, dh, device=dev, dtype=torch.bfloat16)
        k = k / (k.norm(dim=-1, keepdim=True) + 1e-5)
        v = torch.randn(B, H, L, dh, device=dev, dtype=torch.bfloat16)
        ll = -torch.rand(B, H, L, device=dev, dtype=torch.float32) * 0.1 - 1e-3
        beta = 0.2 + 1.6 * torch.rand(B, H, L, device=dev, dtype=torch.float32)

        def _time_fn(fn, iters=12, warmup=4):
            for _ in range(warmup):
                fn()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0 / iters
            vram_mb = torch.cuda.max_memory_allocated() / (1024**2)
            return round(ms, 3), round(vram_mb, 1)

        # Forward benchmarks
        ms_unfused, vram_unfused = _time_fn(lambda: chunkwise_wy_gated_deltanet(q, k, v, ll, beta, chunk_size=64))
        ms_tr_ieee, vram_tr_ieee = _time_fn(
            lambda: fused_wy_gated_deltanet(q, k, v, ll, beta, chunk_size=64, use_triton=True, use_ieee=True)
        )
        ms_tr_tf32, vram_tr_tf32 = _time_fn(
            lambda: fused_wy_gated_deltanet(q, k, v, ll, beta, chunk_size=64, use_triton=True, use_ieee=False)
        )
        # Iso-width SDPA (8 heads x 64) for apples-to-apples comparison
        q_a = q.view(B, L, 512).view(B, L, 8, 64).transpose(1, 2).contiguous()
        k_a = k.view(B, L, 512).view(B, L, 8, 64).transpose(1, 2).contiguous()
        v_a = v.view(B, L, 512).view(B, L, 8, 64).transpose(1, 2).contiguous()
        ms_sdpa, vram_sdpa = _time_fn(lambda: F.scaled_dot_product_attention(q_a, k_a, v_a, is_causal=True))

        # Check numerical parity at this length
        with torch.no_grad():
            o_ref, _ = chunkwise_wy_gated_deltanet(q, k, v, ll, beta, chunk_size=64)
            o_ieee, _ = fused_wy_gated_deltanet(q, k, v, ll, beta, chunk_size=64, use_triton=True, use_ieee=True)
            o_tf32, _ = fused_wy_gated_deltanet(q, k, v, ll, beta, chunk_size=64, use_triton=True, use_ieee=False)
            err_ieee = float((o_ref.float() - o_ieee.float()).abs().max().item())
            err_tf32 = float((o_ref.float() - o_tf32.float()).abs().max().item())

        row = {
            "L": L,
            "B": B,
            "unfused_ms": ms_unfused,
            "triton_ieee_ms": ms_tr_ieee,
            "triton_tf32_ms": ms_tr_tf32,
            "sdpa_ms": ms_sdpa,
            "speedup_ieee_vs_unfused": round(ms_unfused / max(1e-6, ms_tr_ieee), 2),
            "speedup_tf32_vs_unfused": round(ms_unfused / max(1e-6, ms_tr_tf32), 2),
            "ratio_tf32_vs_sdpa": round(ms_tr_tf32 / max(1e-6, ms_sdpa), 2),
            "vram_unfused_mb": vram_unfused,
            "vram_triton_tf32_mb": vram_tr_tf32,
            "vram_sdpa_mb": vram_sdpa,
            "max_err_ieee": round(err_ieee, 6),
            "max_err_tf32": round(err_tf32, 6),
        }
        out_rows.append(row)
        print(
            f"  L={L:5d} | Unfused={ms_unfused:7.2f}ms | Triton-IEEE={ms_tr_ieee:6.2f}ms ({row['speedup_ieee_vs_unfused']:4.1f}x) "
            f"| Triton-TF32={ms_tr_tf32:6.2f}ms ({row['speedup_tf32_vs_unfused']:4.1f}x) | SDPA={ms_sdpa:6.2f}ms "
            f"| TF32/SDPA={row['ratio_tf32_vs_sdpa']:4.2f}x | err_ieee={err_ieee:.1e} err_tf32={err_tf32:.1e}"
        )
    return out_rows


def bench_full_model_25m(dev: torch.device) -> List[Dict]:
    """Full 25.5M model forward + training-step (fwd+bwd) throughput benchmark: Un-fused vs Triton vs Transformer-25M."""
    print("\n=== [3/4] Full 25.5M Backbone Benchmark (Forward + Training Step Fwd+Bwd, BF16) ===")
    configs = [
        ("dendron_unfused", ModelCfg(arch="dendron_h2", use_triton=False, max_seq_len=8192)),
        ("dendron_triton_ieee", ModelCfg(arch="dendron_h2", use_triton=True, triton_ieee=True, max_seq_len=8192)),
        ("dendron_triton_tf32", ModelCfg(arch="dendron_h2", use_triton=True, triton_ieee=False, max_seq_len=8192)),
        ("transformer_25m", ModelCfg(arch="transformer", max_seq_len=8192)),
    ]
    rows = []
    for L, B in [(1024, 8), (2048, 4), (4096, 2), (8192, 1)]:
        entry = {"L": L, "B": B, "models": {}}
        x = torch.randint(0, 2048, (B, L), device=dev)
        y = torch.randint(0, 2048, (B, L), device=dev)
        for name, cfg in configs:
            gc.collect()
            torch.cuda.empty_cache()
            m = GlyptonDualBackboneV2(cfg).to(dev)
            # Forward-only (eval)
            m.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for _ in range(3):
                    _ = m(x)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                for _ in range(8):
                    _ = m(x)
                torch.cuda.synchronize()
                fwd_ms = (time.perf_counter() - t0) * 1000.0 / 8
                fwd_vram = torch.cuda.max_memory_allocated() / (1024**2)

            # Train step (fwd + bwd)
            m.train()
            for _ in range(2):
                m.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = F.cross_entropy(m(x).reshape(-1, cfg.vocab_size), y.reshape(-1))
                loss.backward()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            for _ in range(6):
                m.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = F.cross_entropy(m(x).reshape(-1, cfg.vocab_size), y.reshape(-1))
                loss.backward()
            torch.cuda.synchronize()
            step_ms = (time.perf_counter() - t0) * 1000.0 / 6
            step_vram = torch.cuda.max_memory_allocated() / (1024**2)
            tok_s = (B * L) / (step_ms / 1000.0)

            entry["models"][name] = {
                "fwd_ms": round(fwd_ms, 2),
                "fwd_vram_mb": round(fwd_vram, 1),
                "train_step_ms": round(step_ms, 2),
                "train_tok_s": round(tok_s, 0),
                "train_vram_mb": round(step_vram, 1),
            }
            del m
        u_ms = entry["models"]["dendron_unfused"]["train_step_ms"]
        t_ms = entry["models"]["dendron_triton_tf32"]["train_step_ms"]
        tr_ms = entry["models"]["transformer_25m"]["train_step_ms"]
        print(
            f"  L={L:4d} (B={B}) | Unfused={u_ms:6.1f}ms | Triton-TF32={t_ms:6.1f}ms ({u_ms/t_ms:4.2f}x faster, "
            f"{entry['models']['dendron_triton_tf32']['train_tok_s']:7.0f} tok/s) | Transformer={tr_ms:6.1f}ms "
            f"({entry['models']['transformer_25m']['train_tok_s']:7.0f} tok/s)"
        )
        rows.append(entry)
    return rows


def bench_phase2_v2_vs_v3(dev: torch.device) -> Dict:
    """Compare Phase2BankV2 vs Phase2BankV3 spurious latch rate on background vs learned-domain loss drop."""
    print("\n=== [4/4] Phase-2 Gate Calibration Stress Test: Phase2BankV2 vs Phase2BankV3 ===")
    torch.manual_seed(2026)
    cfg = ModelCfg(arch="dendron_h2", vocab_size=256, width=128, n_layers=4, n_heads=4, dendron_heads=2, global_attn_layers=(1, 3), chunk_size=64, max_seq_len=256)
    base = GlyptonDualBackboneV2(cfg).to(dev).eval()
    rng = np.random.default_rng(101)
    bg_cal = rng.integers(0, 140, size=8192, dtype=np.int64)
    bg_eval = [rng.integers(0, 140, size=64, dtype=np.int64).tolist() for _ in range(40)]
    dom_docs = [rng.integers(180, 255, size=48, dtype=np.int64).tolist() for _ in range(6)]

    report = {}
    for label, cls in [("Phase2BankV2", Phase2BankV2), ("Phase2BankV3", Phase2BankV3)]:
        bank = cls(cfg.width, cfg.vocab_size, dev)
        bank.calibrate(base, bg_cal, max_toks=4096)
        pre_dom = np.mean([
            F.cross_entropy(bank.forward_combined(base, d[:-1]), torch.tensor(d[1:], device=dev)).item()
            for d in dom_docs
        ])
        pre_bg = np.mean([
            F.cross_entropy(bank.forward_combined(base, d[:-1]), torch.tensor(d[1:], device=dev)).item()
            for d in bg_eval
        ])
        rep = bank.learn_docs(base, dom_docs * 3, passes=5, max_tokens=8192)
        post_dom = np.mean([
            F.cross_entropy(bank.forward_combined(base, d[:-1]), torch.tensor(d[1:], device=dev)).item()
            for d in dom_docs
        ])
        bg_drifts = []
        bg_latches = 0
        for d in bg_eval:
            with torch.no_grad():
                bl = base(torch.tensor(d[:-1], dtype=torch.long, device=dev).unsqueeze(0))[0].float()
            cl = bank.forward_combined(base, d[:-1])
            bg_drifts.append(F.cross_entropy(cl, torch.tensor(d[1:], device=dev)).item() - F.cross_entropy(bl, torch.tensor(d[1:], device=dev)).item())
            if hasattr(bank, "last_telemetry"):
                bg_latches += bank.last_telemetry["latched_tokens"]
            elif float((cl - bl).abs().max().item()) > 1e-6:
                bg_latches += int(((cl - bl).abs().max(dim=-1).values > 1e-6).sum().item())
        report[label] = {
            "comps": rep["total_comps"],
            "base_immutable": rep["base_immutable"],
            "dom_loss_pre": round(float(pre_dom), 4),
            "dom_loss_post": round(float(post_dom), 4),
            "bg_mean_loss_drift": round(float(np.mean(bg_drifts)), 6),
            "bg_max_loss_drift": round(float(np.max(np.abs(bg_drifts))), 6),
            "bg_false_latched_tokens": int(bg_latches),
            "bg_total_tokens": int(len(bg_eval) * 63),
        }
        print(
            f"  {label:12s} | dom_loss: {pre_dom:.3f} -> {post_dom:.3f} | "
            f"bg_drift={report[label]['bg_mean_loss_drift']:+.6f} | false_latches={bg_latches}/{len(bg_eval)*63}"
        )
    return report


def run_scale150m_pilot(dev: torch.device, target_tokens: int, arch: str, lr: float, seq_len: int, batch_size: int) -> Dict:
    """From-scratch 150M scaling pilot (12 DendronM2+SwiGLU + 4 Global RoPE, 0.25x KV-cache) on RTX 4090."""
    print(f"\n=== [SCALE-150M] arch={arch} | target_tokens={target_tokens:,d} | L={seq_len} B={batch_size} ===")
    try:
        from datasets import load_dataset
    except ImportError:
        raise RuntimeError("Install `datasets` for scale150m mode: pip install datasets")

    cfg = ModelCfg(
        arch=arch,
        vocab_size=2048,
        width=896,
        n_layers=16,
        n_heads=14,
        dendron_heads=7,
        global_attn_layers=(3, 7, 11, 15),
        chunk_size=64,
        max_seq_len=seq_len,
        use_triton=(arch == "dendron_h2"),
        triton_ieee=False,
    )
    model = GlyptonDualBackboneV2(cfg).to(dev)
    print(f"  Params: {model.param_count():,d} | Dendron layers={model.dendron_layers()} | KV layers={model.kv_cache_layers()}")
    opt = MuonHybridOpt(model, lr=lr, weight_decay=0.05)

    # Stream fresh Spanish Wikipedia for open-ended scaling (byte-level fallback if custom BPE not passed)
    ds = load_dataset("wikimedia/wikipedia", "20231101.es", split="train", streaming=True)
    buf: List[int] = []
    it = iter(ds)
    steps = max(1, target_tokens // (batch_size * seq_len))
    t0 = time.perf_counter()
    losses = []
    for step in range(1, steps + 1):
        while len(buf) < batch_size * (seq_len + 1):
            row = next(it)
            txt = row.get("text", "")
            if len(txt) < 120:
                continue
            buf.extend(list(txt.encode("utf-8")) + [10, 10])
        chunk = torch.tensor(buf[: batch_size * (seq_len + 1)], dtype=torch.long, device=dev).view(batch_size, seq_len + 1)
        buf = buf[batch_size * (seq_len + 1) :]
        x, y = chunk[:, :-1], chunk[:, 1:]

        opt.zero_grad()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        lv = float(loss.item())
        losses.append(lv)
        if step == 1 or step % 50 == 0 or step == steps:
            dt = time.perf_counter() - t0
            toks = step * batch_size * seq_len
            print(f"  step {step:5d}/{steps} | tok={toks/1e6:6.2f}M | {dt:6.1f}s ({toks/max(1e-3,dt):8.0f} tok/s) | loss={lv:.4f}")
    return {"arch": arch, "params": model.param_count(), "steps": steps, "final_loss": round(losses[-1], 4), "wall_s": round(time.perf_counter() - t0, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["validate", "scale150m"], default="validate")
    ap.add_argument("--tokens", type=int, default=50_000_000)
    ap.add_argument("--arch", choices=["dendron_h2", "transformer"], default="dendron_h2")
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--out", type=str, default=str(ROOT / "results" / "resultados_runpod_4090_triton.json"))
    args = ap.parse_args()

    info = _gpu_info()
    print("=== GLYPTON-DENDRON-H2 RUNPOD RTX 4090 VALIDATION SUITE ===")
    print(json.dumps(info, indent=2))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA/ROCm GPU required for RunPod benchmark. Run `python -m unittest discover -s tests` on CPU.")

    dev = torch.device("cuda")
    if args.mode == "validate":
        out = {
            "gpu_info": info,
            "unit_tests": run_unit_suites(),
            "kernel_micro_bench": bench_kernel_micro(dev),
            "full_model_25m_bench": bench_full_model_25m(dev),
            "phase2_v2_vs_v3": bench_phase2_v2_vs_v3(dev),
        }
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"\n[SAVED] Complete RunPod validation ledger -> {out_path}")
    else:
        res = run_scale150m_pilot(dev, args.tokens, args.arch, args.lr, args.seq_len, args.batch_size)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
