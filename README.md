# Glypton-Dendron-H2

**Dual-Phase Hybrid Active-Dendrite Language Models with 4× Smaller KV-Cache, Negative-Eigenvalue Gated DeltaNet Memory, Zero-Backprop Continual Adaptation, and 55 Lean 4 Proofs**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25738856.svg)](https://doi.org/10.5281/zenodo.25738856)
[![License: MIT](https://img.shields.io/badge/License-MIT-0D5C5C.svg)](LICENSE)
[![Lean 4.36.0](https://img.shields.io/badge/Lean_4.36.0-55_Theorems_%7C_0_sorry-5B2C6F.svg)](lean/)
[![PyTorch Tests](https://img.shields.io/badge/PyTorch_Tests-11%2F11_Passed-196F3D.svg)](tests/test_glypton_dendron_h2.py)

> **Companion Monograph to Paper I:** [Glypton-Dendron (v5.0–v5.2)](https://doi.org/10.5281/zenodo.25709170) (`10.5281/zenodo.25709170`) and [PWTP (v0.8.0)](https://doi.org/10.5281/zenodo.25706322) (`10.5281/zenodo.25706322`).
> **Author:** Luis Eduardo Agreda Gonzalez (Independent Researcher, Caracas, Venezuela · ORCID: [0009-0005-0761-9337](https://orcid.org/0009-0005-0761-9337))

---

## Overview

Can biophysical active-dendrite computations scale beyond structured vectorial benchmarks into **autoregressive natural-language modeling**—and beat an iso-parameter Transformer from scratch while cutting KV-cache memory by **4.0×** and adding **zero-forgetting continual learning without backpropagation**?

In this work, we first establish an empirical negative result (**the Local Temporal-Credit Wall**): on long-gap associative key-value retrieval (`d16`/`d64`), purely local online credit rules (`e-prop` and `UORO`) flatline at **0.0%** exact retrieval across seeds, whereas the identical dendritic architecture trained with BPTT breaks symmetry cleanly (**55.5% / 53.0%**).

Motivated by that boundary, we introduce **Glypton-Dendron-H2 v3**, a **Two-Phase Dual-Dendrite Language Model** (`25.53M` parameters vs. `25.44M` `Transformer-25M`):

1. **Phase 1 (Pre-training & Circuit Acquisition):** Six active-dendrite layers (`DendronM2BlockV2`: multi-delay cables $d \in \{1,2,4,8\}$, 4-tap causal phrase convolutions, non-monotonic $\mathrm{dCaAP}(z) = \tanh(z) + 0.25\,z\,e^{-z^2/2}$ value branches, exact unit-lower-triangular WY `solve_triangular` Gated DeltaNet with negative Householder eigenvalues $\beta_t \in (0, 2)$ and AMPA→NMDA log-space decay, apical-basal coincidence modulation, and full SwiGLU FFN) interleaved with **only 2 Global Attention layers** (`L2, L6`, exact **`0.25×` = `4.0×` smaller KV-cache**, `8/8` SwiGLU FFNs), trained from scratch at `1024`-token context with `MuonHybridOpt`.
2. **Phase 2 (Zero-Backprop Continual Deployment):** Phase-1 weights are cryptographically frozen (`SHA-256` immutable). New real-world domains are learned online with **0 backpropagation and 0 $W^\top$ weight transport** via apical EMA novelty detection, surprise-triggered compartment sprouting, sustained dendritic plateau latching ($\gamma = 0.85$), and local 3-factor outer-product plasticity.

---

## Crown-Jewel Blind Sealed Evaluation (3,500 Untouched Pairs + 3 Untouched Test Corpora)

Evaluated **once and only once** on completely untouched sealed benchmarks (`banco_mara_nilo_v2_sellado.json`, `688` unseen v2 sentence skeletons, **0% entity/pseudoword/place overlap**, plus 100% of `wiki_test.txt`, `relatos_test.txt`, and `explicaciones_test.txt`):

| Metric (100% From Scratch @ `1024`-ctx, Sealed Blind Test) | **Dendron-H2 v3 (`180M`)** | **Transformer-25M (`180M`)** | Delta / Exact McNemar $p$ |
|---|---:|---:|---|
| Parameters / KV-Cache Ratio | `25,527,928` / **`0.25×`** | `25,438,720` / `1.00×` | **4.0× smaller KV-cache** |
| **Sealed `wiki_test.txt` (4.20 MB, 100% blocks, bpb ↓)** | **`1.2209`** | `1.2428` | **`-0.0219 bpb`** |
| **Sealed Overall `MN_sum` (3,250 pairs, both-ok ↑)** | **`42.62%`** `[40.92–44.32]` | `36.65%` `[35.01–38.32]` | **`+5.97 pp`** ($p = 2.39 \times 10^{-11}$) |
| **Sealed Overall `MN_mean` (3,250 pairs)** | **`42.03%`** | `35.38%` | **`+6.65 pp`** ($p = 1.40 \times 10^{-13}$) |
| **Sealed Overall `MN_qa` (`<USER>/<ASST>`, 3,250 pairs)** | **`38.28%`** | `32.40%` | **`+5.88 pp`** ($p = 1.29 \times 10^{-22}$) |
| **Sealed `actualizacion_estado` (250 pairs)** | **`65.60%`** | `35.60%` | **`+30.00 pp`** ($p = 1.20 \times 10^{-12}$) |
| **Sealed `identidad_y_roles` (500 pairs)** | **`66.60%`** | `51.80%` | **`+14.80 pp`** ($p = 3.92 \times 10^{-16}$) |
| **Sealed `aprendizaje_en_contexto` (ICL, 250 pairs)** | **`11.60%`** | `4.40%` | **`+7.20 pp` (`2.64×`)** ($p = 2.94 \times 10^{-3}$) |
| **Sealed `d64` / `d256` (500 pairs each)** | **`49.80%` / `49.20%`** | `44.40%` / `44.00%` | **`+5.40` / `+5.20 pp`** ($p < 3 \times 10^{-6}$) |
| **Sealed `d1024` (1,024 tokens, 500 pairs)** | **`15.20%`** | `3.60%` | **`+11.60 pp` (`4.22×`)** ($p = 4.33 \times 10^{-12}$) |
| **Sealed `informacion_ausente` drop (250 pairs ↑)** | **`4.608`** | `2.700` | **`1.71×` stronger calibration** |
| Sealed `composicion_y_negacion` / `d16` *(honest comparator wins)* | `44.00%` / `35.60%` | **`57.20%` / `45.80%`** | `-13.20` / `-10.20 pp` |
| **Dual Ablation (No 6 Dendrons → 2 Attn only)** | `wiki 2.8095`, `MN 0.34%` | — | **Complete collapse (dendrons essential)** |
| **Dual Ablation (No 2 Global Attn → 0 Attn!)** | **`wiki 1.3281`**, `MN 2.52%` | — | **6 Dendrons carry ~95% of language** |
| **Phase-2 `0-BP` Sealed Drift (`10` comps, SHA-256 immutable)** | **`wiki +0.0019`**, **`exp -0.0079`**, `rel +0.0104` | N/A | **Base 100% immutable, 0-BP** |

### Scaling Crossover (`85M` → `180M` From Scratch)
At `85M` tokens (Track F), `Dendron-H2 v3` already won sealed `wiki_test` (`1.3148 vs 1.3446`) and `d1024` (`15.0% vs 9.6%`, $p = 6.1 \times 10^{-3}$), while `Transformer-25M` edged ahead on overall sealed `MN_sum` (`37.02% vs 33.32%`). Scaling `2.1×` to `180M` tokens (Track G) triggered a decisive **architectural crossover**: `Transformer-25M` flatlined (`37.02% → 36.65%`) while `Dendron-H2 v3` surged by **`+9.30 pp`** (`33.32% → 42.62%`), winning overall, QA, roles, state updates, ICL, `d64`, `d256`, and `d1024` ($p < 10^{-10}$).

---

## Formal Verification Ledger (Standalone Lean 4.36.0)

All **55 theorems** across **3 standalone Lean 4.36.0 modules** compile cleanly under pure `Init` (**0 Mathlib, 0 `sorryAx`, 0 `native_decide`, 0 `Classical.choice`, 0 warnings**) with **6/6 falsified negative controls rejected**:

| Module | Theorems | Negative Controls Rejected | Core Machine-Verified Guarantees |
|---|---:|---:|---|
| [`lean/DeltaNetHouseholder.lean`](lean/DeltaNetHouseholder.lean) | **23** | **2 / 2** | Exact quadratic norm identity; spectral contraction for all $\beta \in [0, 2]$; negative-eigenvalue Householder sign-flip for $\beta \in (1, 2)$; orthogonal preservation; sharp blow-up boundary $\beta > 2$; unit-lower-triangular WY uniqueness & zero residual |
| [`lean/HybridKVCacheScaling.lean`](lean/HybridKVCacheScaling.lean) | **17** | **2 / 2** | Exact `0.25×` KV ratio $\forall L$; $O(1)$ recurrent state (`890,880 B/seq`); tight total-state crossover at $L^* = 73$ (tight at $L = 72$); `>2×` savings for $L \ge 218$; `>3×` for $L \ge 653$; `<27%` at $L \ge 4096$; `8/8` FFN parity; NMDA > AMPA retention ordering |
| [`lean/Phase2ZeroForgetting.lean`](lean/Phase2ZeroForgetting.lean) | **15** | **2 / 2** | Bitwise Phase-1 base & SHA-256 digest immutability across arbitrary streams; exact zero drift outside gate support; plateau latch $g_t \in [0, 1]$ invariant & finite extinction in $\le 12$ un-gated steps; strict local 3-factor target-logit increase & rival suppression (`0-BP, 0-W^T`) |
| **Total** | **55** | **6 / 6** | Verified by `python scripts/verify_lean.py` |

---

## Repository Structure

```text
glypton-dendron-h2/
├── src/glypton_dendron_h2/      # Modular PyTorch library (backbone, Phase-2 0-BP, Muon, BPE, CLI)
├── experiments/                 # Exact Kaggle 2xT4 DDP training & blind sealed eval scripts
├── tests/                       # 11 numerical & architectural invariance unit tests
├── lean/                        # 3 standalone Lean 4.36.0 modules + 6 negative controls + logs
├── results/                     # All audited JSON ledgers (C-Val-1..4, Tracks C..G, Blind Sealed)
├── paper/                       # Bilingual LaTeX monographs (EN/ES), 8 vector PDF+PNG figures, BibTeX
└── scripts/                     # verify_all.py, verify_lean.py, build_release.py
```

---

## Quick Reproduction

```bash
# 1. Run all 11 PyTorch numerical/architectural tests + 55 Lean 4.36.0 proofs + JSON ledger audit
python scripts/verify_all.py

# 2. Regenerate all 8 publication-grade figures directly from results/ & lean/
python paper/generate_figures.py

# 3. Run interactive local CPU/CUDA chat with live Phase-2 0-BP continual learning
python -m glypton_dendron_h2.chat_cli --dual path/to/trackg_dual.pt --bpe path/to/bpe_2048.json
```

---

## Citation

See [`CITATION.cff`](CITATION.cff) or cite:

```bibtex
@misc{agreda2026glyptondendronh2,
  author       = {Agreda Gonzalez, Luis Eduardo},
  title        = {Glypton-Dendron-H2: Dual-Phase Hybrid Active-Dendrite Language Models with 4x Smaller KV-Cache, Negative-Eigenvalue Gated DeltaNet Memory, and Zero-Backprop Continual Adaptation},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25738856},
  url          = {https://doi.org/10.5281/zenodo.25738856}
}
```
