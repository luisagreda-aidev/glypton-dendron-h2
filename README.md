# Glypton-Dendron-H2 (`v2.0.0`)

**Dual-Phase Hybrid Active-Dendrite Language Models with 4× Smaller KV-Cache, Fused OpenAI Triton WY Kernels (`30.8×` Speedup), Paired `25.5M → 154M` Scaling, Zero-Backprop Continual Adaptation, and 55 Lean 4 Proofs**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25846258.svg)](https://doi.org/10.5281/zenodo.25846258)
[![Concept DOI](https://img.shields.io/badge/Zenodo_All_Versions-10.5281%2Fzenodo.25738855-0D5C5C.svg)](https://doi.org/10.5281/zenodo.25738855)
[![HF 154M Weights](https://img.shields.io/badge/HuggingFace-154M_Track_H_Weights-F59E0B.svg)](https://huggingface.co/luisagreda-aidev/glypton-dendron-h2-150m-trackh)
[![License: MIT](https://img.shields.io/badge/License-MIT-0D5C5C.svg)](LICENSE)
[![Lean 4.36.0](https://img.shields.io/badge/Lean_4.36.0-55_Theorems_%7C_0_sorry-5B2C6F.svg)](lean/)
[![PyTorch + Triton Tests](https://img.shields.io/badge/Tests-17%2F17_Passed_RTX_4090-196F3D.svg)](tests/)

> **Companion Monograph to Paper I:** [Glypton-Dendron (v5.0–v5.2)](https://doi.org/10.5281/zenodo.25709170) (`10.5281/zenodo.25709170`) and [PWTP (v0.8.0)](https://doi.org/10.5281/zenodo.25706322) (`10.5281/zenodo.25706322`).
> **Previous Version (`v1.0.0`):** [`10.5281/zenodo.25738856`](https://doi.org/10.5281/zenodo.25738856) · **Public `154M` Weights:** [`luisagreda-aidev/glypton-dendron-h2-150m-trackh`](https://huggingface.co/luisagreda-aidev/glypton-dendron-h2-150m-trackh)
> **Author:** Luis Eduardo Agreda Gonzalez (Independent Researcher, Caracas, Venezuela · ORCID: [0009-0005-0761-9337](https://orcid.org/0009-0005-0761-9337))

---

## What's New in `v2.0.0`

1. **Fused 3-Stage OpenAI Triton WY Kernel (`src/glypton_dendron_h2/triton_wy_deltanet.py`):** Eliminates the `v1.0.0` un-fused PyTorch loop bottleneck (`17/17` live RTX 4090 forward/backward parity tests pass): **`7.83×–24.92×`** micro-benchmark speedup (reaching **`1.11×` of quadratic Flash/SDPA at `L=16,384`**), and **`5.51×–30.77×`** full `25.5M` BF16 training-step speedup (`3.7k → 115.0k tok/s` at `8K`) with **`-23.3%` peak VRAM**.
2. **Paired `154M` From-Scratch Scaling (`Track H`, `250M` tokens @ `2048-ctx`, `1× RTX 4090`, `0` rollbacks):** `Dendron-H2-150M` (`154,022,248` params, `9` DendronM2+SwiGLU + `3` Global RoPE = exact **`0.25×` KV-cache**) vs. `Transformer-150M` (`153,644,032` params, `12` Global). Runs at **`106,033 tok/s`** at `L=8192` (`1.26×` Transformer latency) with **`3.82×` smaller total state** (`100.5` vs. `384.0 MB`).
3. **Single Official Blind Sealed Evaluation at `154M` (`results/resultados_blind_sealed_150m.json`) & `0`-Attention Discovery:** `Dendron-H2-150M` beats `Transformer-150M` on sealed `wiki_test` at both `1024-ctx` (**`1.1357` vs. `1.1501` bpb**) and `2048-ctx` (**`1.1234` vs. `1.1347` bpb**), dominates sealed `actualizacion_estado` (**`84.0%` vs. `54.4%`**, `+29.6 pp`, $p = 1.17 \times 10^{-12}$) and `2048`-ctx `Heldout d1800` (**`86.0%` vs. `60.0%`**, `+26.0 pp`, $p = 2.35 \times 10^{-3}$), ties `MN_qa` (`40.43%` vs. `40.95%`) and negation (`60.0%` vs. `60.4%`), and retains **`41.85%` sealed `MN_qa`** (exceeding the full 12-layer Transformer!) and **`1.1591` bpb** with **all `3/3` Global Attention layers muted (`0` attention)**. Candidly, under the under-trained `1.62` tok/param Chinchilla ratio, `Transformer-150M` leads sealed OOD surface-form copy (`MN_sum` `54.15%` vs. `44.18%`, `ICL` `38.8%` vs. `6.4%`, `d1024` `63.2%` vs. `31.0%`).
4. **`Phase2BankV3` (`0-BP`) Sealed Audit at `154M`:** `base_immutable_exact = True` (`sha256: dff141f8...`), sealed `wiki_test` drift **`+0.001174` bpb**, positive transfer **`-0.00696` bpb** on `explicaciones_test`, zero open-domain physics generation leak (`F1 == F2-V3` verbatim), and candid `+0.01825` bpb `relatos_test` drift (`D0_exp` narrative overlap).
5. **Expanded Bilingual Monographs (`19` pages each, `10` vector figures):** Updated EN/ES PDFs (`paper/glypton_dendron_h2_paper_en.pdf`, `paper/glypton_dendron_h2_paper_es.pdf`) with `fig9` (Triton WY & `154M` CUDA scaling) and `fig10` (`154M` sealed benchmark & `0`-attention dual ablation).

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
# 1. Run all 17 Python/Triton/Phase2V3 tests + 55 Lean 4.36.0 proofs + 12 JSON ledger audits
python scripts/verify_all.py

# 2. Regenerate all 10 publication-grade vector figures directly from results/ & lean/
python paper/generate_figures.py

# 3. Run interactive local CPU/CUDA chat with live Phase-2 0-BP continual learning
python -m glypton_dendron_h2.chat_cli --dual path/to/dual_checkpoint.pt --bpe path/to/bpe_2048.json
```

---

## Citation

See [`CITATION.cff`](CITATION.cff) or cite:

```bibtex
@misc{agreda2026glyptondendronh2,
  author       = {Agreda Gonzalez, Luis Eduardo},
  title        = {Glypton-Dendron-H2: Dual-Phase Hybrid Active-Dendrite Language Models with 4x Smaller KV-Cache, Negative-Eigenvalue Gated DeltaNet Memory, and Zero-Backprop Continual Adaptation (v2.0.0)},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25846258},
  url          = {https://doi.org/10.5281/zenodo.25846258}
}
```
