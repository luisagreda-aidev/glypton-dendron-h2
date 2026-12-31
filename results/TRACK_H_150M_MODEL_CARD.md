---
license: mit
language:
  - es
tags:
  - glypton
  - dendron
  - gated-deltanet
  - hybrid-ssm
  - triton
  - continual-learning
  - zero-backprop
  - pytorch
library_name: pytorch
---

# Glypton-Dendron-H2-150M (Track H — Paired Scaling Release)

Full audited checkpoints, tokenizer, training logs, and evaluation ledgers for **Track H**, the parameter-matched **154M** paired from-scratch scaling study comparing **Glypton-Dendron-H2-150M** (`0.25×` KV-cache, fused 3-stage OpenAI Triton WY Gated DeltaNet with negative Householder eigenvalues $\beta_t \in (0, 2)$) against a parameter-matched **Transformer-150M** (`1.00×` KV-cache) trained on identical Spanish data (`250M` tokens each @ native `2048` context on `1× NVIDIA GeForce RTX 4090`).

- **Preprint (Paper II, 25.5M):** [10.5281/zenodo.25738856](https://zenodo.org/records/25738856)
- **Code & Triton Kernels:** [github.com/luisagreda-aidev/glypton-dendron-h2 (branch `triton-phase2v3-runpod`)](https://github.com/luisagreda-aidev/glypton-dendron-h2/tree/triton-phase2v3-runpod)
- **Author:** Luis Eduardo Agreda Gonzalez

---

## Included Artifacts (100% SHA-256 Verified)

| File | Description | Size |
|---|---|---:|
| `glypton_dendron_h2_150m_trackh_dual_v3.pt` | **Primary Dual Release:** Frozen BF16 `Dendron-H2-150M` (`154,022,248` params) + `Phase2BankV3` 0-BP continual learning compartments (`D0_exp`, `D1_aero`, `D2_clinico`, `D3_corp`) | 470.67 MB |
| `glypton_trackh_dendron_h2_150m.pt` | Base `Dendron-H2-150M` BF16 checkpoint + training curve (`9` DendronM2+SwiGLU Triton-TF32 + `3` Global RoPE layers at L3/L7/L11) | 293.86 MB |
| `glypton_trackh_transformer_150m.pt` | Paired `Transformer-150M` BF16 control checkpoint (`153,644,032` params, `12` Global RoPE+SwiGLU layers) + training curve | 293.10 MB |
| `bpe_2048.json` | Exact lossless byte-level Spanish BPE-2048 tokenizer | 114 KB |
| `resultados_track_h_150m.json` | Complete audited evaluation ledger (BPB, Mara/Nilo, McNemar exact tests, dual causal ablations, gate telemetry, CUDA scaling, Phase-2 V2 vs V3, raw generations) | 164 KB |
| `summary_trackh_dendron_h2_150m.json` / `summary_trackh_transformer_150m.json` | Per-arm detailed summaries | 140 KB |
| `track_h.log` & `REMOTE_SHA256SUMS.txt` | Full unedited RTX 4090 training log + cryptographic SHA-256 manifest | — |

---

## Key Verified Results (RTX 4090, BF16, 250M Tokens Each @ 2048-ctx)

### 1. Paired Head-to-Head (`154.02M` vs `153.64M`, `+0.246%` parity)

| Metric | `Dendron-H2-150M` (`0.25×` KV) | `Transformer-150M` (`1.00×` KV) | Delta / Exact McNemar |
|---|---:|---:|---|
| **`wiki_val` BPB** (held-out Spanish Wikipedia) | **`1.1611`** | `1.1691` | **Dendron wins (`-0.0080 bpb`)** across all 5 eval steps |
| **`relatos_val` BPB** | `1.4743` | **`1.4298`** | Transformer `-0.0445 bpb` |
| **`Heldout d1800`** (1,800-tok Wikipedia distractors, 50 pairs) | **`86.0%`** | `60.0%` | **Dendron `+26.0 pp` (`p = 0.00235`, $p < 0.01$)** |
| **`Heldout d256` / `d1024`** (50 pairs each) | **`98.0%`** / `84.0%` | `96.0%` / `86.0%` | Tie (`p = 1.0`) |
| **`MN_qa`** (800-pair conversational Q&A format) | **`58.4%`** | `53.6%` | **Dendron `+4.8 pp` (`p = 0.0101`, $p < 0.05$)** |
| **`identidad_y_roles`** / **`composicion_y_negacion`** / **`d16`** | **`96%`** / **`64%`** / **`97%`** | `93%` / `58%` / `93%` | Dendron `+3` / `+6` / `+4 pp` |
| **`MN_sum` overall** / **`upd`** / **`ICL`** (800 pairs) | `60.0%` / `50%` / `20%` | **`65.9%`** / **`73%`** / **`40%`** | Transformer `+5.9 pp` (`p = 0.0016`) |

### 2. Dual Causal Ablation on `Dendron-H2-150M`

| Condition | `wiki_val` BPB | `MN_sum` (800 pairs) | `d16` | `d256` | `d1024` | `d1800` |
|---|---:|---:|---:|---:|---:|---:|
| Full `Dendron-H2-150M` (`9` Dendron + `3` Global) | **`1.1611`** | **`60.0%`** | `97%` | `63%` | `36%` | `86%` |
| **Ablation #2: 0 Attention (`3/3` Global muted → pure $O(1)$ Dendron)** | **`1.1989`** | **`57.1%`** (`-2.9 pp`) | **`98%`** | **`96%`** | **`80%`** | **`58%`** |
| **Ablation #1: `9/9` Dendron muted (only `3` Global Attention)** | `2.5859` (`+1.425`) | `1.2%` (`-58.8 pp`) | `2%` | `0%` | `0%` | `0%` |

### 3. Real `154M` BF16 CUDA Inference & State Scaling (`RTX 4090`)

- At **`L = 8,192`**: `Dendron-H2-150M` runs at **`106,033 tok/s`** (`77.3 ms`) with **`100.5 MB`** total state (**3.82× smaller** than `Transformer-150M`'s `384.0 MB` KV-cache at `61.3 ms`, latency gap narrowing from `2.67×` at `1K` down to `1.26×` at `8K`).

### 4. Phase-2 Zero-Backprop Continual Learning (`Base Immutable SHA-256 Verified`)

- Sequential 0-BP learning across `D0_exp`, `D1_aero` (`3.205 → 0.791 bpb`), `D2_clinico` (`2.407 → 0.270 bpb`), `D3_corp` (`1.948 → 0.466 bpb`) with **`wiki_drift = +0.00150 bpb`**, exact base immutability, and zero degradation on open-domain generations.
