"""Comprehensive verification suite for Glypton-Dendron-H2 v3."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from glypton_dendron_h2 import (
    CausalDepthwiseConv4,
    GlyptonDualBackboneV2,
    ModelCfg,
    MuonHybridOpt,
    Phase2BankV2,
    chunkwise_wy_gated_deltanet,
    dendron_dcaap,
    exact_mcnemar,
    polar_express_tensor,
    sequential_gated_deltanet,
    wilson_ci95,
)


class TestGlyptonDendronH2(unittest.TestCase):
    def test_01_wy_chunkwise_matches_sequential_exact_including_negative_eigenvalues(self):
        """Chunkwise WY solve_triangular must match sequential recurrence to <1e-4 for beta in (0, 2)."""
        torch.manual_seed(2026)
        B, H, T, dh = 2, 4, 150, 16
        q = torch.randn(B, H, T, dh)
        k = torch.randn(B, H, T, dh)
        k = k / (k.norm(dim=-1, keepdim=True) + 1e-6)
        v = torch.randn(B, H, T, dh)
        log_lam = -torch.rand(B, H, T) * 0.2 - 1e-3
        # Stress test negative eigenvalues: beta in [1.1, 1.98]
        beta = 1.1 + 0.88 * torch.rand(B, H, T)

        o_seq, s_seq = sequential_gated_deltanet(q, k, v, log_lam, beta)
        o_wy, s_wy = chunkwise_wy_gated_deltanet(q, k, v, log_lam, beta, chunk_size=32)

        self.assertLess((o_seq - o_wy).abs().max().item(), 1e-4)
        self.assertLess((s_seq - s_wy).abs().max().item(), 1e-4)

    def test_02_repeated_key_no_cancellation_and_householder_sign_flip(self):
        """Repeated identical keys with beta -> 2 must flip sign cleanly with zero NaN/cancellation."""
        B, H, T, dh = 1, 1, 64, 8
        k_unit = torch.zeros(B, H, T, dh)
        k_unit[..., 0] = 1.0
        q = k_unit.clone()
        v = torch.zeros(B, H, T, dh)
        v[:, :, 0, 0] = 1.0  # Inject +1 at t=0, then apply repeated sign flips!
        log_lam = torch.full((B, H, T), -1e-6)
        beta = torch.full((B, H, T), 1.999)
        beta[:, :, 0] = 1.0

        o_wy, s_wy = chunkwise_wy_gated_deltanet(q, k_unit, v, log_lam, beta, chunk_size=32)
        self.assertTrue(torch.isfinite(o_wy).all())
        self.assertTrue(torch.isfinite(s_wy).all())
        # Alternating signs: t=0 -> +1, t=1 -> ~ -0.999, t=2 -> ~ +0.998
        self.assertGreater(o_wy[0, 0, 0, 0].item(), 0.99)
        self.assertLess(o_wy[0, 0, 1, 0].item(), -0.99)
        self.assertGreater(o_wy[0, 0, 2, 0].item(), 0.99)

    def test_03_spectral_contraction_for_all_beta_in_0_2(self):
        """Operator M = lam * (I - beta k k^T) has ||M||_2 <= lam < 1 for all ||k||=1, beta in (0,2)."""
        torch.manual_seed(7)
        dh = 16
        I = torch.eye(dh)
        for lam in (0.5, 0.9, 0.999):
            for beta in (0.01, 0.5, 1.0, 1.5, 1.999):
                k = torch.randn(dh)
                k = k / k.norm()
                M = lam * (I - beta * torch.outer(k, k))
                smax = torch.linalg.matrix_norm(M, ord=2).item()
                self.assertLessEqual(smax, lam + 1e-5)

    def test_04_dcaap_non_monotonicity_and_bounds(self):
        """dCaAP(z) = tanh(z) + 0.25 z exp(-z^2/2) is odd, non-monotonic, and bounded."""
        z = torch.linspace(-10.0, 10.0, 2001)
        y = dendron_dcaap(z)
        self.assertTrue(torch.isfinite(y).all())
        self.assertLess((y + y.flip(0)).abs().max().item(), 1e-5)
        # Non-monotonic overshoot above tanh(z) around z ~ 1.15 -> peak > 1.0
        self.assertGreater(y.max().item(), 1.0)
        self.assertLess(y[-1].item(), y.max().item())

    def test_05_causal_depthwise_conv4_identity_init_and_strict_causality(self):
        conv = CausalDepthwiseConv4(16)
        x = torch.randn(2, 10, 16)
        self.assertLess((conv(x) - x).abs().max().item(), 1e-6)
        # Modify weights randomly and verify future tokens never affect earlier positions
        with torch.no_grad():
            conv.weight.normal_(0.0, 0.5)
        x2 = x.clone()
        x2[:, 5:, :] = 999.0
        self.assertLess((conv(x)[:, :5, :] - conv(x2)[:, :5, :]).abs().max().item(), 1e-6)

    def test_06_full_25m_architecture_kv_ratio_and_parameter_parity(self):
        cfg_d = ModelCfg(arch="dendron_h2", width=512, n_layers=8, n_heads=8, dendron_heads=4, global_attn_layers=(2, 6))
        cfg_t = ModelCfg(arch="transformer", width=512, n_layers=8, n_heads=8)
        md = GlyptonDualBackboneV2(cfg_d)
        mt = GlyptonDualBackboneV2(cfg_t)
        self.assertEqual(md.dendron_layers(), 6)
        self.assertEqual(md.kv_cache_layers(), 2)
        self.assertEqual(mt.kv_cache_layers(), 8)
        self.assertAlmostEqual(md.kv_cache_layers() / mt.kv_cache_layers(), 0.25, places=6)
        self.assertEqual(md.param_count(), 25_527_928)
        self.assertEqual(mt.param_count(), 25_438_720)
        self.assertLess(abs(md.param_count() - mt.param_count()) / mt.param_count(), 0.005)

    def test_07_strict_causality_and_right_padding_invariance(self):
        torch.manual_seed(11)
        cfg = ModelCfg(arch="dendron_h2", vocab_size=64, width=64, n_layers=4, n_heads=4, dendron_heads=2, global_attn_layers=(1, 3), chunk_size=16, max_seq_len=64)
        m = GlyptonDualBackboneV2(cfg).eval()
        x_short = torch.randint(0, 64, (1, 18))
        x_padded = torch.cat([x_short, torch.randint(0, 64, (1, 14))], dim=1)
        with torch.no_grad():
            l1 = m(x_short)
            l2 = m(x_padded)[:, :18, :]
        self.assertLess((l1 - l2).abs().max().item(), 1e-5)

    def test_08_dual_causal_ablation_flags_distinct_effects(self):
        torch.manual_seed(12)
        cfg = ModelCfg(arch="dendron_h2", vocab_size=64, width=64, n_layers=4, n_heads=4, dendron_heads=2, global_attn_layers=(1, 3), chunk_size=16, max_seq_len=64)
        m = GlyptonDualBackboneV2(cfg).eval()
        x = torch.randint(0, 64, (2, 20))
        with torch.no_grad():
            l_full = m(x)
            l_no_den = m(x, ablate_memory=True)
            l_no_glob = m(x, ablate_global_attn=True)
        self.assertGreater((l_full - l_no_den).abs().mean().item(), 1e-3)
        self.assertGreater((l_full - l_no_glob).abs().mean().item(), 1e-3)
        self.assertGreater((l_no_den - l_no_glob).abs().mean().item(), 1e-3)

    def test_09_phase2_0bp_base_immutability_and_loss_drop(self):
        torch.manual_seed(13)
        cfg = ModelCfg(arch="dendron_h2", vocab_size=64, width=64, n_layers=4, n_heads=4, dendron_heads=2, global_attn_layers=(1, 3), chunk_size=16, max_seq_len=64)
        dev = torch.device("cpu")
        base = GlyptonDualBackboneV2(cfg).to(dev).eval()
        sha_before = base.weights_sha256()

        bank = Phase2BankV2(cfg.width, cfg.vocab_size, dev)
        bg = np.random.default_rng(1).integers(0, 64, size=1024, dtype=np.int64)
        bank.calibrate(base, bg, max_toks=512)

        novel_doc = [5, 11, 17, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 3, 7, 13, 19, 29, 31, 37]
        lg_pre = bank.forward_combined(base, novel_doc[:-1])
        loss_pre = torch.nn.functional.cross_entropy(lg_pre, torch.tensor(novel_doc[1:])).item()

        rep = bank.learn_docs(base, [novel_doc] * 4, passes=4, max_tokens=2048)
        self.assertTrue(rep["base_immutable"])
        self.assertEqual(base.weights_sha256(), sha_before)
        self.assertGreaterEqual(rep["total_comps"], 1)

        lg_post = bank.forward_combined(base, novel_doc[:-1])
        loss_post = torch.nn.functional.cross_entropy(lg_post, torch.tensor(novel_doc[1:])).item()
        self.assertLess(loss_post, loss_pre * 0.6)

    def test_10_polar_express_and_muon_step_finite(self):
        torch.manual_seed(14)
        M = torch.randn(32, 64)
        Q = polar_express_tensor(M, n_iters=4)
        self.assertEqual(Q.shape, M.shape)
        self.assertTrue(torch.isfinite(Q).all())
        # Near-orthogonal rows: Q Q^T ~ I
        gram = Q @ Q.T
        off_diag = (gram - torch.diag(torch.diag(gram))).abs().max().item()
        self.assertLess(off_diag, 0.35)

        cfg = ModelCfg(arch="dendron_h2", vocab_size=64, width=64, n_layers=2, n_heads=4, dendron_heads=2, global_attn_layers=(1,), chunk_size=16, max_seq_len=32)
        m = GlyptonDualBackboneV2(cfg)
        opt = MuonHybridOpt(m, lr=1e-3)
        x = torch.randint(0, 64, (2, 16))
        y = torch.randint(0, 64, (2, 16))
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(m(x).reshape(-1, 64), y.reshape(-1))
        loss.backward()
        ok = opt.step()
        self.assertTrue(ok)
        self.assertTrue(all(torch.isfinite(p).all() for p in m.parameters()))

    def test_11_exact_wilson_and_mcnemar_statistics(self):
        lo, hi = wilson_ci95(500, 1000)
        self.assertAlmostEqual(lo, 0.4691, places=3)
        self.assertAlmostEqual(hi, 0.5309, places=3)
        res = exact_mcnemar([True] * 20 + [False] * 10, [True] * 10 + [False] * 20)
        self.assertEqual(res["a_only"], 10)
        self.assertEqual(res["b_only"], 0)
        self.assertAlmostEqual(res["mcnemar_exact_p"], 2.0 / 1024.0, places=6)
        self.assertTrue(res["significant_p001"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
