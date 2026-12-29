# Changelog

All notable changes to **Glypton-Dendron-H2** are documented in this file.

## [1.0.0] - 2026-12-29

### Added
- **Modular PyTorch Architecture (`src/glypton_dendron_h2/`):**
  - `GlyptonDualBackboneV2`: 6-layer `DendronM2BlockV2` (`H=4, d_head=128`, non-monotonic `dCaAP`, multi-delay dendritic cables, 4-tap causal phrase convolutions, zero-cancellation chunkwise WY Gated DeltaNet with `solve_triangular` and negative Householder eigenvalues $\beta \in (0, 2)$, AMPA$\to$NMDA log-space decay, apical-basal coincidence modulation, and full SwiGLU FFN) + 2 Global Attention layers (`L2, L6`) with RoPE + SwiGLU FFN (`8/8` FFNs, exact `0.25x` KV-cache vs. iso-parameter `Transformer-25M`).
  - `Phase2BankV2`: Strictly `0-BP`, `0-W^T`, cryptographically base-immutable (`SHA-256`) continual learning bank with apical surprise-triggered sprouting and sustained dendritic plateau latching (`plateau_decay=0.85`).
  - `MuonHybridOpt`: Polar-Express orthogonalized matrix updates paired with AdamW.
  - `chat_cli.py`: Interactive local CPU/CUDA CLI with live `/aprender` `0-BP` domain acquisition.
- **Verification & Formal Proofs:**
  - 11 automated PyTorch numerical/architectural invariance tests (`tests/test_glypton_dendron_h2.py`).
  - 55 standalone Lean 4.36.0 theorems across 3 modules (`DeltaNetHouseholder.lean`, `HybridKVCacheScaling.lean`, `Phase2ZeroForgetting.lean`) with `0` Mathlib, `0 sorryAx`, `0 native_decide`, `0 Classical.choice`, `0` warnings, and `6/6` falsified negative controls rejected.
- **Reproducible Experimental & Blind Sealed Evaluation Suite:**
  - Full progression ledgers (`results/`): Local-credit wall (`C-Val-1..4`), Tracks C/D/E ablations, Track F (`85M` from scratch), Track G (`180M` from scratch), and the single official blind sealed evaluation across 3,500 untouched Mara/Nilo v2 pairs + 3 untouched Spanish test corpora + real Tesla T4 CUDA scaling benchmarks.
- **Bilingual Scientific Monograph (`paper/`):**
  - English (`glypton_dendron_h2_paper_en.pdf`) and Spanish (`glypton_dendron_h2_paper_es.pdf`) monographs with 8 publication-grade vector PDF + 300-DPI PNG figures.
