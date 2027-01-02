"""Unit tests verifying Plain Gated DeltaNet-H2 comparator and individual biophysical ablations."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from glypton_dendron_h2.model import GlyptonDualBackboneV2, ModelCfg


class TestBiophysicalAblations(unittest.TestCase):
    def test_01_plain_gdn_h2_iso_kv_and_parameter_parity(self):
        cfg_den = ModelCfg(arch="dendron_h2", width=512, n_layers=8, n_heads=8, dendron_heads=4, global_attn_layers=(2, 6), ff_dim=1216)
        cfg_gdn = ModelCfg.plain_gdn_h2(width=512, n_layers=8, n_heads=8, dendron_heads=4, global_attn_layers=(2, 6), ff_dim=1216)
        cfg_trf = ModelCfg(arch="transformer", width=512, n_layers=8, n_heads=8, ff_dim=1216)

        m_den = GlyptonDualBackboneV2(cfg_den)
        m_gdn = GlyptonDualBackboneV2(cfg_gdn)
        m_trf = GlyptonDualBackboneV2(cfg_trf)

        self.assertEqual(m_den.kv_cache_layers(), 2)
        self.assertEqual(m_gdn.kv_cache_layers(), 2)
        self.assertEqual(m_trf.kv_cache_layers(), 8)
        self.assertEqual(m_den.dendron_layers(), 6)
        self.assertEqual(m_gdn.dendron_layers(), 6)

        # Plain GDN-H2 differs from Dendron-H2 ONLY by 6*(4*512 + 4) = 12,312 params (<0.05%)!
        diff = m_den.param_count() - m_gdn.param_count()
        self.assertEqual(diff, 6 * (4 * 512 + 4))
        self.assertLess(diff / m_den.param_count(), 0.0006)

        # Verify Plain GDN-H2 turned off all 4 biophysical primitives cleanly
        lay0 = m_gdn.layers[0]
        self.assertIsNone(lay0.w_delay)
        self.assertIsNone(lay0.alpha)
        self.assertFalse(lay0.use_dcaap)
        self.assertFalse(lay0.use_ampa_nmda_init)
        self.assertTrue(torch.allclose(lay0.log_A, torch.zeros_like(lay0.log_A)))
        self.assertTrue(torch.allclose(lay0.w_eta.bias, torch.zeros_like(lay0.w_eta.bias)))

    def test_02_single_primitive_leave_one_out_forward_and_backward(self):
        torch.manual_seed(7)
        x = torch.randint(0, 256, (2, 32))
        variants = [
            ("full_dendron", ModelCfg(arch="dendron_h2", vocab_size=256, width=128, n_layers=4, n_heads=4, dendron_heads=2, global_attn_layers=(2,), ff_dim=256, chunk_size=16)),
            ("plain_gdn", ModelCfg.plain_gdn_h2(vocab_size=256, width=128, n_layers=4, n_heads=4, dendron_heads=2, global_attn_layers=(2,), ff_dim=256, chunk_size=16)),
            ("no_delays", ModelCfg(arch="dendron_h2", vocab_size=256, width=128, n_layers=4, n_heads=4, dendron_heads=2, global_attn_layers=(2,), ff_dim=256, chunk_size=16, use_delays=False)),
            ("no_dcaap", ModelCfg(arch="dendron_h2", vocab_size=256, width=128, n_layers=4, n_heads=4, dendron_heads=2, global_attn_layers=(2,), ff_dim=256, chunk_size=16, use_dcaap=False)),
            ("no_coincidence", ModelCfg(arch="dendron_h2", vocab_size=256, width=128, n_layers=4, n_heads=4, dendron_heads=2, global_attn_layers=(2,), ff_dim=256, chunk_size=16, use_coincidence=False)),
            ("no_ampa_nmda", ModelCfg(arch="dendron_h2", vocab_size=256, width=128, n_layers=4, n_heads=4, dendron_heads=2, global_attn_layers=(2,), ff_dim=256, chunk_size=16, use_ampa_nmda_init=False)),
        ]
        for name, cfg in variants:
            m = GlyptonDualBackboneV2(cfg)
            m.train()
            logits = m(x)
            self.assertEqual(logits.shape, (2, 32, 256), msg=name)
            loss = logits.pow(2).mean() + 2e-4 * m.long_write_sparsity_loss()
            loss.backward()
            for pname, p in m.named_parameters():
                self.assertIsNotNone(p.grad, msg=f"{name}.{pname} missing grad")
                self.assertTrue(torch.isfinite(p.grad).all(), msg=f"{name}.{pname} non-finite grad")

    def test_03_tied_embeddings_gpt2_vocab_support(self):
        cfg = ModelCfg(arch="dendron_h2", vocab_size=50257, width=512, n_layers=8, n_heads=8, dendron_heads=4, global_attn_layers=(2, 6), ff_dim=1216, tie_embeddings=True)
        m = GlyptonDualBackboneV2(cfg)
        self.assertIs(m.lm_head.weight, m.embed.weight)
        self.assertIsNone(m.lm_head.bias)
        x = torch.randint(0, 50257, (1, 16))
        y = m(x)
        self.assertEqual(y.shape, (1, 16, 50257))
        # Tied param count should be ~49.1M (not 74.8M untied!)
        self.assertLess(m.param_count(), 52_000_000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
