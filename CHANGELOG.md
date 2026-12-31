# Changelog

All notable changes to **Glypton-Dendron-H2** are documented in this file.

## [2.0.0] - 2026-12-31

### Added
- **Fused 3-Stage OpenAI Triton WY Kernel (`src/glypton_dendron_h2/triton_wy_deltanet.py`):**
  - Custom Triton forward + exact analytical backward recomputation kernel (`allow_tf32` Tensor Core mode + IEEE FP32 mode), passing `17/17` unit & live RTX 4090 GPU parity tests (`tests/test_triton_and_phase2_v3.py`).
  - Delivers `7.83x-24.92x` kernel micro-benchmark speedup (reaching `1.11x` of quadratic Flash/SDPA at `L=16,384`) and `5.51x-30.77x` full `25.5M` BF16 training speedup (`3.7k -> 115.0k tok/s` at `8K`) with `-23.3%` peak VRAM (`results/resultados_runpod_4090_triton.json`), resolving `v1.0.0` Limitation #5.
- **Paired `154M` From-Scratch Scaling (`Track H`, `experiments/glypton65_track_h_150m.py`):**
  - `Dendron-H2-150M` (`154,022,248` params, `9` DendronM2+SwiGLU + `3` Global RoPE = exact `0.25x` KV-cache) vs. `Transformer-150M` (`153,644,032` params, `12` Global RoPE), `250M` tokens each @ `2048-ctx`, `0` rollbacks on 1x RTX 4090 (`results/resultados_track_h_150m.json`).
  - Real `154M` BF16 CUDA scaling: `106,033 tok/s` (`1.26x` Transformer latency) and `3.82x` smaller total state (`100.5` vs. `384.0 MB`) at `L=8,192`.
  - Public SHA-256 verified weights released on Hugging Face Hub (`luisagreda-aidev/glypton-dendron-h2-150m-trackh`).
- **Single Official Blind Sealed Evaluation at `154M` (`experiments/glypton65_blind_sealed_eval_150m.py`, `results/resultados_blind_sealed_150m.json`):**
  - `Dendron-H2-150M` beats `Transformer-150M` on sealed `wiki_test` (`1.1357` vs `1.1501` @1024-ctx; `1.1234` vs `1.1347` @2048-ctx), sealed `actualizacion_estado` (`84.0%` vs `54.4%`, `+29.6 pp`, `p=1.17e-12`), and `2048-ctx` `Heldout d1800` (`86.0%` vs `60.0%`, `+26.0 pp`, `p=2.35e-3`); ties `MN_qa` (`40.43%` vs `40.95%`) and negation (`60.0%` vs `60.4%`).
  - Dual causal ablation discovery: muting all `3/3` Global Attention layers leaves the pure `9`-layer `O(1)` Dendron backbone at `41.85%` sealed `MN_qa` (exceeding full `12`-layer Transformer) and `1.1591 bpb`, diagnosing Chinchilla under-training (`1.62 tok/param`) behind `Transformer-150M`'s sealed OOD copy wins (`MN_sum`, `ICL`, `d1024`).
- **`Phase2BankV3` (`0-BP` Continual Bank):**
  - Dual-margin hysteresis & quantile calibration (`src/glypton_dendron_h2/phase2.py`), audited on frozen `154M` (`base_immutable_exact=True`, sealed `wiki_test` drift `+0.001174 bpb`, `explicaciones_test` `-0.00696 bpb`, zero open-domain physics leak).
- **Updated Bilingual Scientific Monographs (`paper/`, `v2.0.0`):**
  - Expanded EN & ES monographs to 19 pages with 10 vector figures (`fig9_triton_wy_kernel_benchmark`, `fig10_scale_154m_sealed_and_ablation`) and 25 BibTeX references (`tillet2019triton`, `hoffmann2022chinchilla`).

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
