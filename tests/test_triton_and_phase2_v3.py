"""Verification suite for Fused 3-Stage Triton WY Gated DeltaNet (Forward+Backward) and Phase2BankV3."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from glypton_dendron_h2 import (
    HAS_TRITON,
    GlyptonDualBackboneV2,
    ModelCfg,
    Phase2BankV3,
    dendron_dcaap,
    fused_wy_gated_deltanet,
    sequential_gated_deltanet,
    triton_dcaap,
)


class TestTritonWYAndPhase2V3(unittest.TestCase):
    def test_01_3stage_forward_matches_sequential_negative_eigenvalues(self):
        """3-stage vectorized WY forward must match sequential recurrence to <1e-4 for beta in (1, 2)."""
        torch.manual_seed(42)
        B, H, T, dh = 2, 4, 150, 32  # non-multiple of chunk_size=64
        q = torch.randn(B, H, T, dh)
        k = torch.randn(B, H, T, dh)
        k = k / (k.norm(dim=-1, keepdim=True) + 1e-6)
        v = torch.randn(B, H, T, dh)
        log_lam = -torch.rand(B, H, T) * 0.18 - 1e-3
        beta = 1.15 + 0.80 * torch.rand(B, H, T)
        s0 = torch.randn(B, H, dh, dh) * 0.1

        o_seq, s_seq = sequential_gated_deltanet(q, k, v, log_lam, beta, init_state=s0)
        o_3s, s_3s = fused_wy_gated_deltanet(q, k, v, log_lam, beta, chunk_size=64, init_state=s0, use_triton=False)

        self.assertLess((o_seq - o_3s).abs().max().item(), 1e-4)
        self.assertLess((s_seq - s_3s).abs().max().item(), 1e-4)

    def test_02_3stage_repeated_key_beta_1999_sign_flip(self):
        """Identical repeated keys with beta=1.999 must preserve exact Householder sign flips with zero cancellation."""
        B, H, T, dh = 1, 2, 128, 32
        k = torch.zeros(B, H, T, dh)
        k[..., 0] = 1.0
        q = k.clone()
        v = torch.zeros(B, H, T, dh)
        v[:, :, 0, 0] = 1.0
        log_lam = torch.full((B, H, T), -1e-6)
        beta = torch.full((B, H, T), 1.999)
        beta[:, :, 0] = 1.0

        o_seq, s_seq = sequential_gated_deltanet(q, k, v, log_lam, beta)
        o_3s, s_3s = fused_wy_gated_deltanet(q, k, v, log_lam, beta, chunk_size=64, use_triton=False)

        self.assertTrue(torch.isfinite(o_3s).all())
        self.assertLess((o_seq - o_3s).abs().max().item(), 1e-4)
        self.assertLess((s_seq - s_3s).abs().max().item(), 1e-4)
        self.assertGreater(o_3s[0, 0, 0, 0].item(), 0.99)
        self.assertLess(o_3s[0, 0, 1, 0].item(), -0.99)
        expected_64 = (0.999 ** 64) * float(torch.exp(torch.tensor(-64e-6)).item())
        self.assertLess(abs(o_3s[0, 0, 64, 0].item() - expected_64), 1e-4)

    def test_03_3stage_analytic_backward_matches_autograd_exact(self):
        """All 6 analytic backward gradients (q, k, v, log_lam, beta, init_state) must match autograd on sequential."""
        torch.manual_seed(123)
        for T in (128, 150):
            B, H, dh = 2, 2, 16
            q0 = torch.randn(B, H, T, dh) * 0.5
            k_raw = torch.randn(B, H, T, dh)
            k0 = (k_raw / (k_raw.norm(dim=-1, keepdim=True) + 1e-6)).detach()
            v0 = torch.randn(B, H, T, dh) * 0.5
            ll0 = (-torch.rand(B, H, T) * 0.2 - 0.01).detach()
            b0 = (1.1 + 0.8 * torch.rand(B, H, T)).detach()  # negative eigenvalues!
            s0 = (torch.randn(B, H, dh, dh) * 0.1).detach()
            w_o = torch.randn(B, H, T, dh)
            w_s = torch.randn(B, H, dh, dh) * 0.2

            # Reference autograd through sequential recurrence
            q1, k1, v1, ll1, b1, s1 = [t.clone().requires_grad_(True) for t in (q0, k0, v0, ll0, b0, s0)]
            o1, sf1 = sequential_gated_deltanet(q1, k1, v1, ll1, b1, init_state=s1)
            ((o1 * w_o).sum() + (sf1 * w_s).sum()).backward()

            # Analytic 3-stage backward
            q2, k2, v2, ll2, b2, s2 = [t.clone().requires_grad_(True) for t in (q0, k0, v0, ll0, b0, s0)]
            o2, sf2 = fused_wy_gated_deltanet(q2, k2, v2, ll2, b2, chunk_size=64, init_state=s2, use_triton=False)
            ((o2 * w_o).sum() + (sf2 * w_s).sum()).backward()

            for name, g_ref, g_new in [
                ("dq", q1.grad, q2.grad),
                ("dk", k1.grad, k2.grad),
                ("dv", v1.grad, v2.grad),
                ("dlog_lam", ll1.grad, ll2.grad),
                ("dbeta", b1.grad, b2.grad),
                ("dS0", s1.grad, s2.grad),
            ]:
                err = (g_ref - g_new).abs().max().item()
                self.assertLess(err, 1e-3, f"T={T} gradient mismatch on {name}: max_err={err}")

    @unittest.skipUnless(torch.cuda.is_available() and HAS_TRITON, "Requires CUDA/ROCm GPU with OpenAI Triton")
    def test_04_triton_gpu_forward_and_backward_parity(self):
        """On GPU (RTX 4090 / A40 / MI300X), Triton SRAM kernels must match sequential exact forward & backward."""
        torch.manual_seed(2027)
        dev = torch.device("cuda")
        B, H, T, dh = 2, 4, 192, 128
        q0 = (torch.randn(B, H, T, dh, device=dev) * 0.4).detach()
        k_raw = torch.randn(B, H, T, dh, device=dev)
        k0 = (k_raw / (k_raw.norm(dim=-1, keepdim=True) + 1e-6)).detach()
        v0 = (torch.randn(B, H, T, dh, device=dev) * 0.4).detach()
        ll0 = (-torch.rand(B, H, T, device=dev) * 0.15 - 0.01).detach()
        b0 = (1.05 + 0.85 * torch.rand(B, H, T, device=dev)).detach()
        w_o = torch.randn(B, H, T, dh, device=dev)

        q1, k1, v1, ll1, b1 = [t.clone().requires_grad_(True) for t in (q0, k0, v0, ll0, b0)]
        o1, s1 = sequential_gated_deltanet(q1, k1, v1, ll1, b1)
        (o1 * w_o).sum().backward()

        q2, k2, v2, ll2, b2 = [t.clone().requires_grad_(True) for t in (q0, k0, v0, ll0, b0)]
        o2, s2 = fused_wy_gated_deltanet(q2, k2, v2, ll2, b2, chunk_size=64, use_triton=True, use_ieee=True)
        (o2 * w_o).sum().backward()

        self.assertLess((o1 - o2).abs().max().item(), 2e-4)
        self.assertLess((s1 - s2).abs().max().item(), 2e-4)
        for name, g_ref, g_tr in [
            ("dq", q1.grad, q2.grad),
            ("dk", k1.grad, k2.grad),
            ("dv", v1.grad, v2.grad),
            ("dlog_lam", ll1.grad, ll2.grad),
            ("dbeta", b1.grad, b2.grad),
        ]:
            err = (g_ref - g_tr).abs().max().item()
            self.assertLess(err, 2e-3, f"Triton GPU grad mismatch on {name}: max_err={err}")

        # Verify fused triton_dcaap forward + backward
        x1 = torch.linspace(-13.0, 13.0, 4096, device=dev, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)
        y1, y2 = dendron_dcaap(x1), triton_dcaap(x2)
        self.assertLess((y1 - y2).abs().max().item(), 1e-5)
        g_w = torch.randn_like(y1)
        (y1 * g_w).sum().backward()
        (y2 * g_w).sum().backward()
        self.assertLess((x1.grad - x2.grad).abs().max().item(), 1e-5)

    def test_05_backbone_triton_flag_parity(self):
        """GlyptonDualBackboneV2 with use_triton=True must match use_triton=False in forward & gradients."""
        torch.manual_seed(99)
        dev = torch.device("cuda" if (torch.cuda.is_available() and HAS_TRITON) else "cpu")
        cfg_ref = ModelCfg(
            arch="dendron_h2", vocab_size=64, width=128, n_layers=4, n_heads=4, dendron_heads=2,
            global_attn_layers=(1, 3), chunk_size=64, max_seq_len=128, use_triton=False,
        )
        cfg_fus = ModelCfg(
            arch="dendron_h2", vocab_size=64, width=128, n_layers=4, n_heads=4, dendron_heads=2,
            global_attn_layers=(1, 3), chunk_size=64, max_seq_len=128, use_triton=True, triton_ieee=True,
        )
        m1 = GlyptonDualBackboneV2(cfg_ref).to(dev)
        m2 = GlyptonDualBackboneV2(cfg_fus).to(dev)
        m2.load_state_dict(m1.state_dict())

        x = torch.randint(0, 64, (2, 96), device=dev)
        y = torch.randint(0, 64, (2, 96), device=dev)

        l1 = m1(x)
        l2 = m2(x)
        self.assertLess((l1 - l2).abs().max().item(), 5e-4)

        torch.nn.functional.cross_entropy(l1.reshape(-1, 64), y.reshape(-1)).backward()
        torch.nn.functional.cross_entropy(l2.reshape(-1, 64), y.reshape(-1)).backward()
        max_gdiff = max((p1.grad - p2.grad).abs().max().item() for p1, p2 in zip(m1.parameters(), m2.parameters()))
        self.assertLess(max_gdiff, 2e-3)

    def test_06_phase2_v3_zero_false_latch_and_domain_recall(self):
        """Phase2BankV3 must suppress background false latches while retaining full 0-BP domain recall."""
        torch.manual_seed(77)
        cfg = ModelCfg(
            arch="dendron_h2", vocab_size=128, width=64, n_layers=4, n_heads=4, dendron_heads=2,
            global_attn_layers=(1, 3), chunk_size=16, max_seq_len=128,
        )
        dev = torch.device("cpu")
        base = GlyptonDualBackboneV2(cfg).to(dev).eval()
        sha0 = base.weights_sha256()

        # Background tokens drawn from lower vocab [0..63]; novel domain drawn strictly from [90..127]
        rng = np.random.default_rng(7)
        bg_cal = rng.integers(0, 64, size=4096, dtype=np.int64)
        bg_test_docs = [rng.integers(0, 64, size=48, dtype=np.int64).tolist() for _ in range(12)]
        novel_doc = [95, 101, 107, 113, 119, 125, 97, 103, 109, 115, 121, 127, 99, 105, 111, 117, 123, 95, 101, 107, 113, 119]

        bank = Phase2BankV3(cfg.width, cfg.vocab_size, dev, bg_quantile=0.995, bg_margin=0.05, confirm_streak=2)
        bank.calibrate(base, bg_cal, max_toks=2048)

        lg_pre = bank.forward_combined(base, novel_doc[:-1])
        loss_pre = torch.nn.functional.cross_entropy(lg_pre, torch.tensor(novel_doc[1:])).item()

        rep = bank.learn_docs(base, [novel_doc] * 6, passes=5, max_tokens=4096)
        self.assertTrue(rep["base_immutable"])
        self.assertEqual(base.weights_sha256(), sha0)
        self.assertGreaterEqual(rep["total_comps"], 1)

        # Verify strong recall on learned novel domain
        lg_post = bank.forward_combined(base, novel_doc[:-1])
        loss_post = torch.nn.functional.cross_entropy(lg_post, torch.tensor(novel_doc[1:])).item()
        self.assertLess(loss_post, loss_pre * 0.65)
        self.assertGreater(bank.last_telemetry["latched_tokens"], 0)

        # Verify zero spurious latches and zero logit drift on unseen background docs
        bg_latches = 0
        max_bg_drift = 0.0
        for doc in bg_test_docs:
            with torch.no_grad():
                base_lg = base(torch.tensor(doc[:-1], dtype=torch.long).unsqueeze(0))[0].float()
            comb_lg = bank.forward_combined(base, doc[:-1])
            bg_latches += bank.last_telemetry["latched_tokens"]
            max_bg_drift = max(max_bg_drift, (comb_lg - base_lg).abs().max().item())
        self.assertEqual(bg_latches, 0, f"Unexpected background latches: {bg_latches}")
        self.assertLess(max_bg_drift, 1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
