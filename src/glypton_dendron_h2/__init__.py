"""Glypton-Dendron-H2: Dual-Phase Hybrid Active-Dendrite Language Modeling Framework."""

from .tokenizer import ByteBpeTokenizer, split_raw_docs
from .model import (
    ModelCfg,
    RMSNorm,
    HeadRMSNorm,
    dendron_dcaap,
    build_rope_cache,
    apply_rope,
    chunkwise_wy_gated_deltanet,
    sequential_gated_deltanet,
    CausalDepthwiseConv4,
    DendronM2BlockV2,
    WindowAttnBlock,
    GlyptonDualBackboneV2,
)
from .phase2 import Phase2BankV2, Phase2BankV3
from .triton_wy_deltanet import HAS_TRITON, fused_wy_gated_deltanet, triton_dcaap
from .optim import polar_express_tensor, MuonHybridOpt
from .eval_stats import wilson_ci95, exact_mcnemar, score_candidates_batched, eval_bpb_full

__version__ = "2.0.0"

__all__ = [
    "ByteBpeTokenizer",
    "split_raw_docs",
    "ModelCfg",
    "RMSNorm",
    "HeadRMSNorm",
    "dendron_dcaap",
    "build_rope_cache",
    "apply_rope",
    "chunkwise_wy_gated_deltanet",
    "sequential_gated_deltanet",
    "CausalDepthwiseConv4",
    "DendronM2BlockV2",
    "WindowAttnBlock",
    "GlyptonDualBackboneV2",
    "Phase2BankV2",
    "Phase2BankV3",
    "HAS_TRITON",
    "fused_wy_gated_deltanet",
    "triton_dcaap",
    "polar_express_tensor",
    "MuonHybridOpt",
    "wilson_ci95",
    "exact_mcnemar",
    "score_candidates_batched",
    "eval_bpb_full",
]
