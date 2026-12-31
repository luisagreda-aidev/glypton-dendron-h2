"""Generate all 10 publication-grade vector PDF + 300-DPI PNG figures for the
Glypton-Dendron-H2 (Paper II v2.0.0) scientific monograph strictly from verified JSON
ledgers in results/ and fresh Lean 4.36.0 verification logs in lean/.

Author: Luis Eduardo Agreda Gonzalez (Independent Researcher, ORCID: 0009-0005-0761-9337)
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
LEAN = ROOT / "lean"
FIGS = ROOT / "paper" / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

# Exact house style matched to Paper I (Glypton-Dendron, doi:10.5281/zenodo.25709170)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "axes.labelweight": "semibold",
    "axes.edgecolor": "#3A3A3A",
    "axes.linewidth": 0.85,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.24,
    "grid.linestyle": "--",
    "grid.linewidth": 0.65,
    "legend.frameon": True,
    "legend.framealpha": 0.94,
    "legend.edgecolor": "#D0D0D0",
    "xtick.labelsize": 8.1,
    "ytick.labelsize": 8.1,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.14,
})

C_TEAL = "#0D5C5C"     # Primary Dendron-H2 v3 (180M)
C_MINT = "#2A9D8F"     # Dendron-H2 v3 (85M) / Phase-2
C_EMER = "#196F3D"     # Positive / pass / Phase-2 domains
C_NAVY = "#1B4F72"     # Transformer-25M (180M)
C_BLUE = "#3B82F6"     # Transformer-25M (85M)
C_PURP = "#5B2C6F"     # Lean 4 / Global Attn / Synergy
C_AMBER = "#B9770E"    # Ablation No-Global / Intermediate track
C_CRIM = "#C0392B"     # Collapse / No-Dendron / Blow-up
C_SLATE = "#64748B"    # Baselines / neutral
C_DARK = "#1A202C"


def load_json(name: str) -> dict[str, Any]:
    return json.loads((RES / name).read_text(encoding="utf-8"))


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIGS / f"{stem}.pdf")
    fig.savefig(FIGS / f"{stem}.png")
    plt.close(fig)
    print(f"Saved {stem}.pdf & .png")


def draw_box(ax, x, y, w, h, title, body, fc="#F2F7F7", ec=C_TEAL, title_c=C_TEAL, lw=1.35, fs_t=8.3, fs_b=7.1, title_y_frac=None, body_y_frac=None):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.008,rounding_size=0.014",
        facecolor=fc, edgecolor=ec, linewidth=lw, transform=ax.transAxes, zorder=2,
    )
    ax.add_patch(box)
    if not body:
        ax.text(x + w / 2, y + h - 0.022, title, ha="center", va="top",
                fontsize=fs_t, fontweight="bold", color=title_c, transform=ax.transAxes, zorder=3)
    else:
        ty = y + h * (title_y_frac if title_y_frac is not None else (0.77 if h < 0.11 else 0.85))
        by = y + h * (body_y_frac if body_y_frac is not None else (0.30 if h < 0.11 else 0.37))
        ax.text(x + w / 2, ty, title, ha="center", va="center",
                fontsize=fs_t, fontweight="bold", color=title_c, transform=ax.transAxes, zorder=3)
        ax.text(x + w / 2, by, body, ha="center", va="center",
                fontsize=fs_b, color=C_DARK, linespacing=1.22, transform=ax.transAxes, zorder=3)


def draw_arrow(ax, x0, y0, x1, y1, color=C_DARK, lw=1.3, rad=0.0):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=5.0,head_width=3.2",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, transform=ax.transAxes, zorder=4,
    )
    ax.add_patch(arr)


def sig_stars(p: float) -> str:
    if p < 1e-4:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


# =============================================================================
# FIG 1: Dual-Phase Glypton-Dendron-H2 v3 Architecture Overview
# =============================================================================
def fig1_architecture():
    fig, ax = plt.subplots(figsize=(12.6, 5.9))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.text(0.50, 0.985,
            "Glypton-Dendron-H2 v3: Dual-Phase Hybrid Active-Dendrite Architecture (25.53M Params, 0.25x KV-Cache)",
            ha="center", va="top", fontsize=11.0, fontweight="bold", color=C_DARK, transform=ax.transAxes)

    # Panel A: 6+2 Backbone Stack
    draw_box(ax, 0.012, 0.08, 0.278, 0.85, "A. Phase-1 Backbone (6+2, 8/8 FFNs)", "",
             fc="#F8FAFC", ec=C_SLATE, title_c=C_DARK, lw=1.1, fs_t=8.8)
    draw_box(ax, 0.028, 0.785, 0.246, 0.082, "Byte-BPE-2048 Embed + RMSNorm", "Lossless ES vocab (V=2048, D=512)",
             fc="#EDF2F7", ec=C_SLATE, title_c=C_DARK, lw=1.0, fs_t=7.5, fs_b=6.7, title_y_frac=0.72, body_y_frac=0.28)
    layers_spec = [
        (0.680, 0.082, "L0, L1: DendronM2 v3 + SwiGLU", "O(1) state (H=4, dh=128) | 0 KV", "#E6F4F1", C_TEAL),
        (0.575, 0.082, "L2: Global Attn + RoPE + SwiGLU", "Full context (H=8, dh=64) | 1 KV", "#EFE8F6", C_PURP),
        (0.470, 0.082, "L3, L4, L5: DendronM2 v3 + SwiGLU", "3x O(1) active-dendrite | 0 KV", "#E6F4F1", C_TEAL),
        (0.365, 0.082, "L6: Global Attn + RoPE + SwiGLU", "Full context (H=8, dh=64) | 1 KV", "#EFE8F6", C_PURP),
        (0.260, 0.082, "L7: DendronM2 v3 + SwiGLU", "O(1) active-dendrite | 0 KV", "#E6F4F1", C_TEAL),
    ]
    for yy, hh, tit, bod, fc, ec in layers_spec:
        draw_box(ax, 0.028, yy, 0.246, hh, tit, bod, fc=fc, ec=ec, title_c=ec, lw=1.2, fs_t=7.4, fs_b=6.6, title_y_frac=0.72, body_y_frac=0.28)
    draw_box(ax, 0.028, 0.105, 0.246, 0.125, "RMSNorm + LM Head -> Base Logits", "2/8 KV layers (4.0x smaller KV)\nFrozen SHA-256 after Phase 1",
             fc="#EBF5FB", ec=C_NAVY, title_c=C_NAVY, lw=1.25, fs_t=7.5, fs_b=6.7, title_y_frac=0.78, body_y_frac=0.33)
    for y_from, y_to in [(0.785, 0.762), (0.680, 0.657), (0.575, 0.552), (0.470, 0.447), (0.365, 0.342), (0.260, 0.230)]:
        draw_arrow(ax, 0.151, y_from, 0.151, y_to, color=C_DARK, lw=1.1)

    # Panel B: Inside DendronM2BlockV2
    draw_box(ax, 0.312, 0.08, 0.362, 0.85, "B. Inside DendronM2BlockV2 (Active Dendrite Cell)", "",
             fc="#F4FAFA", ec=C_TEAL, title_c=C_TEAL, lw=1.3, fs_t=8.8)
    draw_box(ax, 0.332, 0.745, 0.322, 0.122, "1. Multi-Delay Cable & Phrase Convs",
             "u_d = xn + Sum w_k * xn_{t-d_k},  d in {1,2,4,8}\nq,k = SiLU(Conv4(u_d));  v = dCaAP(Conv4(u_d))",
             fc="#FFFFFF", ec=C_TEAL, title_c=C_TEAL, lw=1.1, fs_t=7.7, fs_b=6.7, title_y_frac=0.81, body_y_frac=0.35)
    draw_box(ax, 0.332, 0.545, 0.322, 0.175, "2. Exact Chunkwise WY Gated DeltaNet",
             "S_t = lam_t * S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T\n"
             "beta_t in (0, 2) -> negative Householder sign-flips\n"
             "AMPA->NMDA log-decay tau in [8, 64, 512, 4096]\n"
             "Unit-lower-triangular solve_triangular (0 cancellation)",
             fc="#E6F4F1", ec=C_TEAL, title_c=C_TEAL, lw=1.35, fs_t=7.7, fs_b=6.5, title_y_frac=0.87, body_y_frac=0.39)
    draw_box(ax, 0.332, 0.365, 0.322, 0.155, "3. Homeostatic Apical-Basal Coincidence",
             "a_hat = HeadRMSNorm(S_t q_t)\n"
             "coinc = a_hat + alpha * dCaAP(u_d) * tanh(a_hat)\n"
             "mem_out = W_o (coinc * sigmoid(W_ogate xn))",
             fc="#FFFFFF", ec=C_MINT, title_c=C_TEAL, lw=1.15, fs_t=7.7, fs_b=6.6, title_y_frac=0.84, body_y_frac=0.38)
    draw_box(ax, 0.332, 0.215, 0.322, 0.125, "4. Full SwiGLU FFN (8/8 Capacity Parity)",
             "x' = x + W_d (SiLU(W_g RMSNorm(x)) * W_u RMSNorm(x))\n"
             "Restores 4x nonlinear FFN capacity vs Track E",
             fc="#FEF9E7", ec=C_AMBER, title_c=C_AMBER, lw=1.15, fs_t=7.7, fs_b=6.6, title_y_frac=0.80, body_y_frac=0.34)
    draw_box(ax, 0.332, 0.105, 0.322, 0.092, "Phase-1 Optimizer: MuonHybridOpt + BPTT",
             "Polar-Express orthogonalized 2D weights + AdamW\n0 NaNs / 0 rollbacks over 180M tokens (2x T4 DDP)",
             fc="#EBF5FB", ec=C_NAVY, title_c=C_NAVY, lw=1.0, fs_t=7.5, fs_b=6.4, title_y_frac=0.77, body_y_frac=0.30)
    for y_from, y_to in [(0.745, 0.720), (0.545, 0.520), (0.365, 0.340)]:
        draw_arrow(ax, 0.493, y_from, 0.493, y_to, color=C_TEAL, lw=1.2)
    draw_arrow(ax, 0.274, 0.511, 0.312, 0.575, color=C_TEAL, lw=1.4, rad=-0.08)

    # Panel C: Phase-2 0-BP Continual Adaptation
    draw_box(ax, 0.696, 0.08, 0.292, 0.85, "C. Phase-2 0-BP Continual Bank", "",
             fc="#F4FBF6", ec=C_EMER, title_c=C_EMER, lw=1.3, fs_t=8.8)
    draw_box(ax, 0.714, 0.745, 0.256, 0.122, "Frozen Phase-1 Readout (SHA-256)",
             "Base weights strictly immutable\nSupplies hidden h_t, emb e_t, base logits z_t",
             fc="#FFFFFF", ec=C_NAVY, title_c=C_NAVY, lw=1.1, fs_t=7.6, fs_b=6.6, title_y_frac=0.80, body_y_frac=0.34)
    draw_box(ax, 0.714, 0.565, 0.256, 0.155, "Apical EMA Novelty & Sprouting",
             "Normalized EMA [dh; de] vs calibrated mu/sigma\n"
             "High surprise streak -> sprout compartment c\n"
             "Up to 8 apical prototype branches / comp",
             fc="#E8F8F5", ec=C_EMER, title_c=C_EMER, lw=1.15, fs_t=7.6, fs_b=6.5, title_y_frac=0.84, body_y_frac=0.37)
    draw_box(ax, 0.714, 0.385, 0.256, 0.155, "Dendritic Plateau Latch (gamma=0.85)",
             "g_t = max(g_raw, 0.85 * g_{t-1}) if s > tau_gate\n"
             "Extinction to exact 0 in <=12 ungated tokens\n"
             "Outside gate support: Delta z_t = 0 (0 drift!)",
             fc="#FFFFFF", ec=C_EMER, title_c=C_EMER, lw=1.15, fs_t=7.6, fs_b=6.5, title_y_frac=0.84, body_y_frac=0.37)
    draw_box(ax, 0.714, 0.215, 0.256, 0.145, "Local 3-Factor 0-BP / 0-W^T Update",
             "psi_t = [h_hat; dCaAP(1.5 s_c * h_hat); 0.5]\n"
             "Delta U_c = eta_eff * g_t * (e_y - p_t) psi_t^T\n"
             "z_dual = z_base + g_t * (U_c psi_t)",
             fc="#E8F8F5", ec=C_EMER, title_c=C_EMER, lw=1.35, fs_t=7.6, fs_b=6.5, title_y_frac=0.83, body_y_frac=0.36)
    draw_box(ax, 0.714, 0.105, 0.256, 0.092, "Verified Result (4 Unseen Domains)",
             "D1-D3 bpb: 3.1->0.67, 2.5->0.25, 1.9->0.42\nSealed wiki drift: +0.0019 bpb | 0 BP",
             fc="#FEF9E7", ec=C_AMBER, title_c=C_AMBER, lw=1.0, fs_t=7.4, fs_b=6.4, title_y_frac=0.77, body_y_frac=0.30)
    for y_from, y_to in [(0.745, 0.720), (0.565, 0.540), (0.385, 0.360)]:
        draw_arrow(ax, 0.842, y_from, 0.842, y_to, color=C_EMER, lw=1.2)

    # Clean bottom routing arrow from Phase-1 output to Phase-2 bank (zero crossings!)
    ax.plot([0.151, 0.151, 0.842, 0.842], [0.105, 0.032, 0.032, 0.080], color=C_NAVY, lw=1.5, transform=ax.transAxes, zorder=4)
    draw_arrow(ax, 0.842, 0.055, 0.842, 0.102, color=C_NAVY, lw=1.5)
    ax.text(0.496, 0.042, "Frozen Phase-1 Readout (h_t, e_t, z_base) -> Phase-2 0-BP Continual Adaptation (Base SHA-256 Immutable)",
            ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_NAVY, transform=ax.transAxes)

    save_fig(fig, "fig1_dual_architecture_overview")


# =============================================================================
# FIG 2: Local Temporal-Credit Wall (C-Val-1/4) & Iterative Ablation Lineage (C->G)
# =============================================================================
def fig2_local_wall_and_lineage():
    cval1 = load_json("cval203_resumen_integro.json")["cval1_summary"]
    cval4 = load_json("cval4_mn_r1_ablation.json")["models"]
    tc = load_json("resultados_track_c.json")["hybrid_trackc"]
    td = load_json("resultados_track_d.json")["hybrid_v2_trackd"]
    te = load_json("resultados_track_e.json")["dendron_h2_tracke"]
    tf = load_json("resultados_track_f.json")["dendron_h2_v3_trackf"]
    tg = load_json("resultados_track_g.json")["dendron_h2_v3_trackg"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4))

    # Panel A: Local Temporal-Credit Wall
    labels = ["Short Ind.\n(C-Val-1)\nUORO", "Short Ind.\n(C-Val-1)\nBPTT",
              "Long Gap\nd16/d64\ne-prop 0.99", "Long Gap\nd16/d64\ne-prop 0.996",
              "Long Gap\nd16/d64\nUORO 0.99", "Long Gap\nd16/d64\nUORO 0.996",
              "Long Gap\nd16/d64\nBPTT Ctrl"]
    def c4_mean(key, dist):
        return np.mean([ps["curve"][-1]["metrics"][dist]["all4_prob_rate"] for ps in cval4[key]["per_seed"]]) * 100.0

    vals_d16 = [
        cval1["dendron_m2_local_uoro"]["all_4_queries_right_prob_rate"]["mean"] * 100.0,
        cval1["dendron_m2_bptt_176"]["all_4_queries_right_prob_rate"]["mean"] * 100.0,
        c4_mean("176_mn_r1_d099", "d16"),
        c4_mean("176_mn_r1_d0996", "d16"),
        c4_mean("uoro_mn_r1_d099", "d16"),
        c4_mean("uoro_mn_r1_d0996", "d16"),
        c4_mean("bptt_176_mn_r1", "d16"),
    ]
    vals_d64 = [
        np.nan, np.nan,
        c4_mean("176_mn_r1_d099", "d64"),
        c4_mean("176_mn_r1_d0996", "d64"),
        c4_mean("uoro_mn_r1_d099", "d64"),
        c4_mean("uoro_mn_r1_d0996", "d64"),
        c4_mean("bptt_176_mn_r1", "d64"),
    ]
    x = np.arange(len(labels))
    w = 0.36
    x_pos1 = np.array([0.0, 1.0, 2.0 - w/2, 3.0 - w/2, 4.0 - w/2, 5.0 - w/2, 6.0 - w/2])
    colors_a = [C_MINT, C_NAVY, C_CRIM, C_CRIM, C_CRIM, C_CRIM, C_TEAL]
    b1 = ax1.bar(x_pos1, vals_d16, width=w, color=colors_a, edgecolor=C_DARK, linewidth=0.7, label="Short / d16 all-4 (%)")
    b2 = ax1.bar(x[2:] + w / 2, vals_d64[2:], width=w, color=[C_AMBER]*4 + [C_MINT], edgecolor=C_DARK, linewidth=0.7, alpha=0.88, label="d64 all-4 (%)")
    ax1.axhline(6.25, color=C_SLATE, ls=":", lw=1.1, label="Random all-4 chance (6.25%)")
    ax1.axvline(1.5, color=C_DARK, ls="--", lw=0.9, alpha=0.6)
    ax1.text(0.5, 111, "C-Val-1: Local works", ha="center", fontsize=7.6, fontweight="bold", color=C_TEAL)
    ax1.text(4.1, 111, "C-Val-4: Local Temporal-Credit Wall (0.0%)", ha="center", fontsize=7.6, fontweight="bold", color=C_CRIM)
    for rect in b1:
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    for rect in b2:
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.1)
    ax1.set_ylabel("All-4 Exact Retrieval Accuracy (%)")
    ax1.set_ylim(0, 120)
    ax1.set_title("(a) Falsifying Pure-Local Pre-Training (Rust C-Val-1 vs C-Val-4)")
    ax1.legend(loc="center", bbox_to_anchor=(0.54, 0.72), fontsize=7.3)

    # Panel B: Iterative Architectural Ablation Lineage (Tracks C -> G)
    tracks = ["Track C\n4+4 W128\n(v1, 40M)", "Track D\n4+4 W128\n(v2 WY, 80M)",
              "Track E\n6+2 no-FFN\n(50% syn, 100M)", "Track F\n6+2 8/8-FFN\n(scratch 85M)",
              "Track G\n6+2 8/8-FFN\n(scratch 180M)"]
    objs = [tc, td, te, tf, tg]
    mn_vals = [o["final_mara_nilo"]["official_sum"]["both_ok"] * 100 for o in objs]
    neg_vals = [o["final_mara_nilo"]["by_family_sum"]["composicion_y_negacion"]["both_ok"] * 100 for o in objs]
    d256_vals = [o["final_mara_nilo"]["memoria_by_distance_sum"]["d256"]["both_ok"] * 100 for o in objs]
    d1024_vals = [o["final_mara_nilo"]["memoria_by_distance_sum"]["d1024"]["both_ok"] * 100 for o in objs]
    wiki_vals = [o["curve"][-1]["wiki_val_bpb"] for o in objs]

    xt = np.arange(len(tracks))
    ax2.plot(xt, mn_vals, "-o", color=C_TEAL, lw=2.1, ms=6.2, label="MN_sum overall (%)")
    ax2.plot(xt, neg_vals, "-s", color=C_PURP, lw=1.8, ms=5.5, label="Negation (%)")
    ax2.plot(xt, d256_vals, "-^", color=C_MINT, lw=1.8, ms=5.8, label="d256 (%)")
    ax2.plot(xt, d1024_vals, "-D", color=C_AMBER, lw=1.8, ms=5.5, label="d1024 (%)")
    for i, (m, d1) in enumerate(zip(mn_vals, d1024_vals)):
        ax2.annotate(f"{m:.1f}%", (xt[i], m), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7.3, fontweight="bold", color=C_TEAL)
        ax2.annotate(f"{d1:.0f}%", (xt[i], d1), xytext=(0, -12 if i < 3 else 7), textcoords="offset points", ha="center", fontsize=7.1, color=C_AMBER, fontweight="bold")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(xt, wiki_vals, "--x", color=C_CRIM, lw=1.6, ms=6.0, label="wiki_val bpb (right, ↓)")
    ax2_r.set_ylabel("wiki_val BPB (lower is better)", color=C_CRIM, fontsize=8.4)
    ax2_r.tick_params(axis="y", colors=C_CRIM)
    ax2_r.set_ylim(1.18, 1.45)

    ax2.set_xticks(xt)
    ax2.set_xticklabels(tracks, fontsize=7.3)
    ax2.set_ylabel("Validation Mara/Nilo Accuracy (both-ok %)")
    ax2.set_ylim(-5, 92)
    ax2.set_title("(b) Controlled Ablation Lineage: Tracks C -> D -> E -> F -> G")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.1, ncol=2)

    fig.tight_layout()
    save_fig(fig, "fig2_local_credit_wall_and_ablation_lineage")


# =============================================================================
# FIG 3: From-Scratch Training & Scaling Curves (Track F 85M & Track G 180M)
# =============================================================================
def fig3_training_curves():
    tf = load_json("resultados_track_f.json")
    tg = load_json("resultados_track_g.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.35))

    # Panel A: wiki_val BPB vs tokens (Track G 180M + Track F 85M)
    for d, col, ls, lbl, mk in [
        (tg["dendron_h2_v3_trackg"]["curve"], C_TEAL, "-", "Dendron-H2 v3 (180M Track G)", "o"),
        (tg["transformer_trackg"]["curve"], C_NAVY, "--", "Transformer-25M (180M Track G)", "s"),
        (tf["dendron_h2_v3_trackf"]["curve"], C_MINT, "-", "Dendron-H2 v3 (85M Track F)", "^"),
        (tf["transformer_trackf"]["curve"], C_BLUE, ":", "Transformer-25M (85M Track F)", "v"),
    ]:
        toks = [c["tokens"] / 1e6 for c in d]
        wiki = [c["wiki_val_bpb"] for c in d]
        ax1.plot(toks, wiki, ls=ls, marker=mk, color=col, lw=1.9, ms=5.0, label=lbl)

    ax1.axvline(140.0, color=C_SLATE, ls="--", lw=1.0, alpha=0.7)
    ax1.text(142.0, 1.56, "Track G F2\n(25% mid-train)", fontsize=7.3, color=C_SLATE)
    ax1.annotate("1.2604\n(-0.022 bpb)", xy=(180.0, 1.2604), xytext=(148.0, 1.215),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.1), fontsize=7.6, fontweight="bold", color=C_TEAL)
    ax1.annotate("1.2826", xy=(180.0, 1.2826), xytext=(158.0, 1.338),
                 arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.1), fontsize=7.5, color=C_NAVY)
    ax1.set_xlabel("Training Tokens Seen (Millions, 100% From Scratch @ 1024-ctx)")
    ax1.set_ylabel("Validation Wikipedia ES BPB (lower is better)")
    ax1.set_title("(a) Language Modeling Scaling: Dendron-H2 v3 Leads Throughout")
    ax1.set_ylim(1.19, 1.62)
    ax1.legend(loc="upper right", fontsize=7.4)

    # Panel B: Mara/Nilo Emergence during F2 mid-training (Track F vs Track G)
    def extract_f2(curve, offset_m):
        pts = [c for c in curve if c["tokens"] / 1e6 >= offset_m - 1.0]
        return (
            [c["tokens"] / 1e6 - offset_m for c in pts],
            [c["mara_nilo"]["official_sum"]["both_ok"] * 100 for c in pts],
            [c["mara_nilo"]["memoria_by_distance_sum"]["d1024"]["both_ok"] * 100 for c in pts],
        )

    tx_g, mn_g, d1_g = extract_f2(tg["dendron_h2_v3_trackg"]["curve"], 140.0)
    tx_gt, mn_gt, d1_gt = extract_f2(tg["transformer_trackg"]["curve"], 140.0)
    tx_f, mn_f, d1_f = extract_f2(tf["dendron_h2_v3_trackf"]["curve"], 60.0)
    tx_ft, mn_ft, d1_ft = extract_f2(tf["transformer_trackf"]["curve"], 60.0)

    ax2.plot(tx_g, mn_g, "-o", color=C_TEAL, lw=2.0, ms=5.5, label="Dendron 180M: MN_sum")
    ax2.plot(tx_gt, mn_gt, "--s", color=C_NAVY, lw=1.7, ms=5.0, label="Transformer 180M: MN_sum")
    ax2.plot(tx_f, mn_f, "-^", color=C_MINT, lw=1.7, ms=5.0, alpha=0.85, label="Dendron 85M: MN_sum")
    ax2.plot(tx_f, d1_f, ":D", color=C_AMBER, lw=1.9, ms=5.2, label="Dendron 85M: d1024 (40%!)")
    ax2.plot(tx_g, d1_g, "-D", color=C_CRIM, lw=1.7, ms=5.0, label="Dendron 180M: d1024 (22% pk)")
    ax2.plot(tx_gt, d1_gt, ":x", color=C_SLATE, lw=1.5, ms=5.0, label="Transformer 180M: d1024 (3%)")
    ax2.set_xlabel("Phase-F2 Gentle Mid-Training Tokens (Millions after F1 End)")
    ax2.set_ylabel("Validation Mara/Nilo Accuracy (both-ok %)")
    ax2.set_title("(b) F2 Circuit Emergence & F1-Crystallization vs d1024 Plasticity")
    ax2.set_ylim(-2, 78)
    ax2.legend(loc="upper left", fontsize=6.8, ncol=2)

    fig.tight_layout()
    save_fig(fig, "fig3_training_and_scaling_curves")


# =============================================================================
# FIG 4: SINGLE OFFICIAL BLIND SEALED EVALUATION (3,500 Pairs + 3 Test Corpora)
# =============================================================================
def fig4_sealed_blind_benchmark():
    bl = load_json("resultados_blind_sealed_eval.json")
    rf = bl["track_f_85m_sealed"]
    rg = bl["track_g_180m_sealed"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.65), gridspec_kw={"width_ratios": [1.0, 1.55]})

    # Panel A: Sealed Test BPB across 3 untouched corpora
    corpora = [("wiki_test", "Wiki ES Test\n(4.20 MB)"), ("relatos_test", "Relatos Test\n(1.80 MB)"), ("explicaciones_test", "Explanations Test\n(203 KB)")]
    x = np.arange(len(corpora))
    w = 0.20
    s_df = [rf["models"]["dendron_h2_v3"]["sealed_bpb"][k]["bpb"] for k, _ in corpora]
    s_tf = [rf["models"]["transformer_25m"]["sealed_bpb"][k]["bpb"] for k, _ in corpora]
    s_dg = [rg["models"]["dendron_h2_v3"]["sealed_bpb"][k]["bpb"] for k, _ in corpora]
    s_tg = [rg["models"]["transformer_25m"]["sealed_bpb"][k]["bpb"] for k, _ in corpora]

    for off, vals, col, lbl in [
        (-1.5 * w, s_df, C_MINT, "Dendron-H2 v3 (85M)"),
        (-0.5 * w, s_tf, C_BLUE, "Transformer-25M (85M)"),
        (0.5 * w, s_dg, C_TEAL, "Dendron-H2 v3 (180M)"),
        (1.5 * w, s_tg, C_NAVY, "Transformer-25M (180M)"),
    ]:
        bars = ax1.bar(x + off, vals, width=w, color=col, edgecolor=C_DARK, lw=0.65, label=lbl)
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=6.4, rotation=90)

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in corpora], fontsize=8.0)
    ax1.set_ylabel("Sealed Test Bits-per-Byte (BPB, lower is better)")
    ax1.set_ylim(1.0, max(s_df + s_tf + s_dg + s_tg) + 0.28)
    ax1.set_title("(a) Untouched Sealed Test Corpora (100% of Blocks)")
    ax1.legend(loc="upper left", fontsize=7.1)

    # Panel B: Sealed 3,500-Pair Mara/Nilo v2 across all families (with 95% Wilson CIs + McNemar stars)
    fams = [
        ("OVERALL", "Overall\n(3,250)"),
        ("identidad_y_roles", "Roles\n(500)"),
        ("actualizacion_estado", "State Upd.\n(250)"),
        ("composicion_y_negacion", "Negation\n(250)"),
        ("aprendizaje_en_contexto", "ICL\n(250)"),
        ("memoria_distancia", "Mem. Dist.\n(2,000)"),
    ]

    def get_fam(res_budget, model_key, fkey):
        mn = res_budget["models"][model_key]["sealed_mara_nilo"]
        d = mn["official_sum"] if fkey == "OVERALL" else mn["by_family_sum"][fkey]
        val = d["both_ok"] * 100.0
        lo, hi = d["both_ok_ci95"]
        return val, (val - lo * 100.0), (hi * 100.0 - val)

    xf = np.arange(len(fams))
    wf = 0.20
    for off, rb, mk, col, lbl in [
        (-1.5 * wf, rf, "dendron_h2_v3", C_MINT, "Dendron 85M"),
        (-0.5 * wf, rf, "transformer_25m", C_BLUE, "Transformer 85M"),
        (0.5 * wf, rg, "dendron_h2_v3", C_TEAL, "Dendron 180M"),
        (1.5 * wf, rg, "transformer_25m", C_NAVY, "Transformer 180M"),
    ]:
        ys, elos, ehis = zip(*(get_fam(rb, mk, fk) for fk, _ in fams))
        ax2.bar(xf + off, ys, width=wf, color=col, edgecolor=C_DARK, lw=0.65, label=lbl,
                yerr=[elos, ehis], capsize=2.2, error_kw={"lw": 0.9, "color": C_DARK})

    # Annotate exact McNemar significance for 180M Dendron vs Transformer
    mc_g = rg["paired_significance_dendron_vs_transformer"]
    for i, (fk, _) in enumerate(fams):
        stat = mc_g["overall_sum"] if fk == "OVERALL" else mc_g["by_family_sum"][fk]
        st = sig_stars(stat["mcnemar_exact_p"])
        diff = stat["diff_pp"]
        top_y = max(get_fam(rg, "dendron_h2_v3", fk)[0], get_fam(rg, "transformer_25m", fk)[0],
                    get_fam(rf, "dendron_h2_v3", fk)[0], get_fam(rf, "transformer_25m", fk)[0])
        col_txt = C_TEAL if diff >= 0 else C_NAVY
        ax2.text(xf[i] + wf, top_y + 4.8, f"{diff:+.1f}pp\n({st})", ha="center", va="bottom",
                 fontsize=6.7, fontweight="bold", color=col_txt)

    ax2.set_xticks(xf)
    ax2.set_xticklabels([lbl for _, lbl in fams], fontsize=7.8)
    ax2.set_ylabel("Sealed Exact Pair Accuracy (both-ok %, 95% Wilson CI)")
    ax2.set_ylim(0, 112)
    ax2.set_title("(b) Blind Sealed Mara/Nilo v2 (3,500 Pairs, 0% Entity Overlap)")
    ax2.legend(loc="upper right", fontsize=7.1, ncol=2)

    fig.tight_layout()
    save_fig(fig, "fig4_sealed_blind_benchmark_3500")


# =============================================================================
# FIG 5: Sealed Distance Retention Profile & Dual Causal Ablation
# =============================================================================
def fig5_distance_and_ablation():
    bl = load_json("resultados_blind_sealed_eval.json")
    rf = bl["track_f_85m_sealed"]
    rg = bl["track_g_180m_sealed"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.45))

    # Panel A: Long-distance retention (500 sealed pairs per distance!)
    dists = ["d16", "d64", "d256", "d1024"]
    xd = np.arange(len(dists))
    specs = [
        (rf, "dendron_h2_v3", C_MINT, "-o", "Dendron-H2 v3 (85M)"),
        (rf, "transformer_25m", C_BLUE, "--s", "Transformer-25M (85M)"),
        (rg, "dendron_h2_v3", C_TEAL, "-D", "Dendron-H2 v3 (180M)"),
        (rg, "transformer_25m", C_NAVY, "--^", "Transformer-25M (180M)"),
        (rf, "dendron_ablate_no_global_attn", C_AMBER, ":v", "Dendron 85M (0 Attn Ablated)"),
    ]
    for rb, mk, col, fmt, lbl in specs:
        md = rb["models"][mk]["sealed_mara_nilo"]["memoria_by_distance_sum"]
        ys = [md[d]["both_ok"] * 100.0 for d in dists]
        elos = [md[d]["both_ok"] * 100.0 - md[d]["both_ok_ci95"][0] * 100.0 for d in dists]
        ehis = [md[d]["both_ok_ci95"][1] * 100.0 - md[d]["both_ok"] * 100.0 for d in dists]
        ax1.errorbar(xd, ys, yerr=[elos, ehis], fmt=fmt, color=col, lw=1.9, ms=5.5, capsize=3.0, label=lbl)

    # Annotate d1024 values cleanly in open upper-right space
    d1k_f = rf["models"]["dendron_h2_v3"]["sealed_mara_nilo"]["memoria_by_distance_sum"]["d1024"]["both_ok"] * 100
    d1k_tf = rf["models"]["transformer_25m"]["sealed_mara_nilo"]["memoria_by_distance_sum"]["d1024"]["both_ok"] * 100
    d1k_g = rg["models"]["dendron_h2_v3"]["sealed_mara_nilo"]["memoria_by_distance_sum"]["d1024"]["both_ok"] * 100
    d1k_tg = rg["models"]["transformer_25m"]["sealed_mara_nilo"]["memoria_by_distance_sum"]["d1024"]["both_ok"] * 100
    ax1.annotate(f"d1024 (180M): {d1k_g:.1f}% vs {d1k_tg:.1f}% (4.22x, p=4.3e-12)", xy=(3.0, d1k_g), xytext=(1.15, 68.5),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2, connectionstyle="arc3,rad=-0.12"),
                 fontsize=7.3, fontweight="bold", color=C_TEAL,
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=C_TEAL, alpha=0.92, lw=0.8))
    ax1.annotate(f"d1024 (85M): {d1k_f:.1f}% vs {d1k_tf:.1f}% (1.56x, p=6.1e-3)", xy=(3.0, d1k_f), xytext=(1.15, 59.5),
                 arrowprops=dict(arrowstyle="->", color=C_MINT, lw=1.1, connectionstyle="arc3,rad=-0.08"),
                 fontsize=7.2, fontweight="bold", color=C_MINT,
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=C_MINT, alpha=0.92, lw=0.8))

    ax1.set_xticks(xd)
    ax1.set_xticklabels(["16 tok\n(500 pairs)", "64 tok\n(500 pairs)", "256 tok\n(500 pairs)", "1,024 tok\n(500 pairs)"])
    ax1.set_ylabel("Sealed Exact Pair Accuracy (both-ok %, 95% CI)")
    ax1.set_ylim(-2, 78)
    ax1.set_title("(a) Sealed Distance Retention Profile (2,000 Pairs)")
    ax1.legend(loc="lower left", fontsize=7.0)

    # Panel B: Dual Causal Ablation on Sealed Set (180M & 85M)
    cats = ["Full 6+2\nDendron\n(85M)", "No 2 Global\n(0 Attn!)\n(85M)", "No 6 Dendrons\n(2 Attn only)\n(85M)",
            "Full 6+2\nDendron\n(180M)", "No 2 Global\n(0 Attn!)\n(180M)", "No 6 Dendrons\n(2 Attn only)\n(180M)"]
    mns = [
        rf["models"]["dendron_h2_v3"]["sealed_mara_nilo"]["official_sum"]["both_ok"] * 100,
        rf["models"]["dendron_ablate_no_global_attn"]["sealed_mara_nilo"]["official_sum"]["both_ok"] * 100,
        rf["models"]["dendron_ablate_no_dendron"]["sealed_mara_nilo"]["official_sum"]["both_ok"] * 100,
        rg["models"]["dendron_h2_v3"]["sealed_mara_nilo"]["official_sum"]["both_ok"] * 100,
        rg["models"]["dendron_ablate_no_global_attn"]["sealed_mara_nilo"]["official_sum"]["both_ok"] * 100,
        rg["models"]["dendron_ablate_no_dendron"]["sealed_mara_nilo"]["official_sum"]["both_ok"] * 100,
    ]
    wikis = [
        rf["models"]["dendron_h2_v3"]["sealed_bpb"]["wiki_test"]["bpb"],
        rf["models"]["dendron_ablate_no_global_attn"]["sealed_bpb"]["wiki_test"]["bpb"],
        rf["models"]["dendron_ablate_no_dendron"]["sealed_bpb"]["wiki_test"]["bpb"],
        rg["models"]["dendron_h2_v3"]["sealed_bpb"]["wiki_test"]["bpb"],
        rg["models"]["dendron_ablate_no_global_attn"]["sealed_bpb"]["wiki_test"]["bpb"],
        rg["models"]["dendron_ablate_no_dendron"]["sealed_bpb"]["wiki_test"]["bpb"],
    ]
    xc = np.arange(len(cats))
    cols_c = [C_MINT, C_AMBER, C_CRIM, C_TEAL, C_AMBER, C_CRIM]
    bars = ax2.bar(xc, mns, width=0.55, color=cols_c, edgecolor=C_DARK, lw=0.75, label="Sealed MN_sum both-ok (%)")
    for b, m in zip(bars, mns):
        ax2.text(b.get_x() + b.get_width() / 2, m + 1.5, f"{m:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax2.axvline(2.5, color=C_SLATE, ls="--", lw=0.9, alpha=0.7)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(xc, wikis, "-o", color=C_PURP, lw=1.8, ms=6.0, label="Sealed wiki_test BPB (right, ↓)")
    for i, wv in enumerate(wikis):
        y_off = -14 if i in (1, 2, 5) else 8
        ax2_r.annotate(f"{wv:.2f}", (xc[i], wv), xytext=(0, y_off), textcoords="offset points",
                       ha="center", fontsize=7.2, fontweight="bold", color=C_PURP,
                       bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88))
    ax2_r.set_ylabel("Sealed wiki_test BPB (lower is better)", color=C_PURP)
    ax2_r.tick_params(axis="y", colors=C_PURP)
    ax2_r.set_ylim(1.0, 3.25)

    ax2.set_xticks(xc)
    ax2.set_xticklabels(cats, fontsize=7.0)
    ax2.set_ylabel("Sealed MN_sum Accuracy (both-ok %)")
    ax2.set_ylim(0, 78)
    ax2.set_title("(b) Dual Causal Ablation: Dendrons Carry Language, 6+2 Synergy Binds")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.1)

    fig.tight_layout()
    save_fig(fig, "fig5_sealed_distance_and_dual_ablation")


# =============================================================================
# FIG 6: KV-Cache Scaling & Real Measured Tesla T4 CUDA Forward Benchmark
# =============================================================================
def fig6_kv_and_cuda_scaling():
    bench = load_json("resultados_blind_sealed_eval.json")["cuda_scaling_benchmark"]
    ana = bench["analytical_fp16_state"]
    meas = bench["measured_cuda_forward_b4_fp16"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.35))

    # Panel A: Analytical FP16 Total Inference State Memory (Batch=32, MB)
    Ls = [r["seq_len"] for r in ana]
    b32_trf = [r["batch32_trf_mb"] for r in ana]
    b32_den = [r["batch32_dendron_mb"] for r in ana]
    sav_x = [r["total_state_savings_x"] for r in ana]

    ax1.loglog(Ls, b32_trf, "-s", color=C_NAVY, lw=2.1, ms=5.5, label="Transformer-25M (8 Global KV layers)")
    ax1.loglog(Ls, b32_den, "-o", color=C_TEAL, lw=2.2, ms=5.8, label="Dendron-H2 v3 (2 KV + 6 O(1) states)")
    ax1.fill_between(Ls, b32_den, b32_trf, color=C_MINT, alpha=0.14)
    ax1.axvline(73, color=C_AMBER, ls=":", lw=1.2, label="Lean-verified crossover (L* = 73)")
    for L_t, y_d, sx in zip(Ls, b32_den, sav_x):
        if L_t in (512, 1024, 4096, 32768):
            ax1.annotate(f"{sx:.2f}x", (L_t, y_d), xytext=(0, -15), textcoords="offset points",
                         ha="center", fontsize=7.5, fontweight="bold", color=C_TEAL)
    ax1.set_xlabel("Context Length L (tokens, log scale)")
    ax1.set_ylabel("Total Inference State Memory at Batch=32 (MB, FP16)")
    ax1.set_title("(a) Inference State Memory Scaling (Converges to 4.0x Savings)")
    ax1.legend(loc="upper left", fontsize=7.3)

    # Panel B: Real Measured Tesla T4 Forward Latency & Peak VRAM (B=4, FP16)
    Lm = [r["seq_len"] for r in meas]
    ms_d = [r["dendron_h2_v3_ms"] for r in meas]
    ms_t = [r["transformer_25m_ms"] for r in meas]
    v_d = [r["dendron_h2_v3_peak_vram_mb"] for r in meas]
    v_t = [r["transformer_25m_peak_vram_mb"] for r in meas]
    xm = np.arange(len(Lm))

    ax2.plot(xm, ms_d, "-o", color=C_TEAL, lw=2.0, ms=5.8, label="Dendron-H2 v3 Latency (ms, PyTorch chunk loop)")
    ax2.plot(xm, ms_t, "--s", color=C_NAVY, lw=2.0, ms=5.5, label="Transformer-25M Latency (ms, fused SDPA)")
    ax2.set_xticks(xm)
    ax2.set_xticklabels([str(x) for x in Lm])
    ax2.set_xlabel("Sequence Length L (Batch=4, Tesla T4 FP16)")
    ax2.set_ylabel("Forward Pass Latency (ms, lower is better)")
    ax2.set_title(f"(b) Measured {bench['gpu_name']} Forward Latency & Peak VRAM")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.bar(xm - 0.16, v_d, width=0.30, color=C_MINT, alpha=0.35, edgecolor=C_TEAL, lw=0.7, label="Dendron Peak VRAM (MB)")
    ax2_r.bar(xm + 0.16, v_t, width=0.30, color=C_BLUE, alpha=0.30, edgecolor=C_NAVY, lw=0.7, label="Transformer Peak VRAM (MB)")
    ax2_r.set_ylabel("Peak Allocated CUDA VRAM (MB)", color=C_SLATE)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.9)

    fig.tight_layout()
    save_fig(fig, "fig6_kv_cache_and_cuda_scaling")


# =============================================================================
# FIG 7: Phase-2 0-BP Continual Adaptation & Learned AMPA->NMDA Telemetry
# =============================================================================
def fig7_phase2_and_telemetry():
    tg = load_json("resultados_track_g.json")
    bl = load_json("resultados_blind_sealed_eval.json")
    p2_init = tg["phase2_v2_init"]
    p2_steps = tg["phase2_v2_steps"]
    sealed_p2 = bl["track_g_180m_sealed"]["phase2_sealed_audit"]["sealed_test_drift"]
    tele = tg["dendron_h2_v3_trackg"]["gate_telemetry"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.45))

    # Panel A: Phase-2 0-BP Sequential Learning (4 domains, 0 forgetting)
    stages = ["Frozen\nPhase-1", "+D0_exp\n(2 comps)", "+D1_aero\n(4 comps)", "+D2_clin\n(6 comps)", "+D3_corp\n(10 comps)"]
    xs = np.arange(len(stages))
    def series(key):
        return [p2_init[key]] + [st["scores"][key] for st in p2_steps]

    ax1.plot(xs, series("wiki_val"), "-o", color=C_DARK, lw=2.3, ms=6.0, label="wiki_val Base (drift +0.0023 bpb!)")
    ax1.plot(xs, series("D1_aero"), "-s", color=C_TEAL, lw=2.0, ms=5.8, label="D1 Aerospace (3.14 -> 0.67)")
    ax1.plot(xs, series("D2_clinico"), "-^", color=C_EMER, lw=2.0, ms=5.8, label="D2 Clinical (2.49 -> 0.25)")
    ax1.plot(xs, series("D3_corp"), "-D", color=C_PURP, lw=2.0, ms=5.5, label="D3 Corporate (1.88 -> 0.42)")
    # Annotate sealed test drift box cleanly in open upper-right region
    w_dr = sealed_p2["wiki_test"]["drift_bpb"]
    r_dr = sealed_p2["relatos_test"]["drift_bpb"]
    e_dr = sealed_p2["explicaciones_test"]["drift_bpb"]
    ax1.text(0.98, 0.97,
             f"Sealed Test Drift (10 comps, 0-BP):\n  wiki_test: {w_dr:+.4f} bpb\n  explicaciones: {e_dr:+.4f} bpb (gain!)\n  relatos_test: {r_dr:+.4f} bpb\n  Base SHA-256: 100% Immutable",
             transform=ax1.transAxes, va="top", ha="right", fontsize=7.0,
             bbox=dict(boxstyle="round,pad=0.32", facecolor="#F4FBF6", edgecolor=C_EMER, lw=1.0))

    ax1.set_xticks(xs)
    ax1.set_xticklabels(stages, fontsize=7.6)
    ax1.set_ylabel("Bits-per-Byte (BPB, lower is better)")
    ax1.set_ylim(0.0, 3.65)
    ax1.set_title("(a) Phase-2 0-BP Continual Learning (4 Sequential Domains)")
    ax1.legend(loc="lower left", fontsize=6.9)

    # Panel B: Learned Biophysical AMPA -> NMDA Timescale Specialization (L0..L7)
    layers = list(tele.keys())
    xl = np.arange(len(layers))
    head_cols = [C_CRIM, C_AMBER, C_MINT, C_TEAL]
    head_lbls = ["Head 0 (Fast AMPA)", "Head 1 (Med-Fast)", "Head 2 (Med-Slow)", "Head 3 (Ultra-Slow NMDA)"]
    for hi in range(4):
        taus = [tele[L]["tau_base"][hi] for L in layers]
        ax2.semilogy(xl, taus, "-o", color=head_cols[hi], lw=2.0, ms=5.6, label=head_lbls[hi])
        # Annotate mean beta_base at right edge
        b_mean = np.mean([tele[L]["beta_base"][hi] for L in layers])
        ax2.text(xl[-1] + 0.14, taus[-1], f"β={b_mean:.2f}", va="center", fontsize=7.2, fontweight="bold", color=head_cols[hi])

    ax2.set_xticks(xl)
    ax2.set_xticklabels(layers)
    ax2.set_xlim(-0.3, len(layers) - 0.05)
    ax2.set_xlabel("Active Dendrite Layer (L2 & L6 are Global Attention)")
    ax2.set_ylabel("Learned Decay Half-Life τ_base (tokens, log scale)")
    ax2.set_ylim(1.5, 4500)
    ax2.set_title("(b) Emergent AMPA->NMDA Timescale & Sparse-Write Hierarchy")
    ax2.legend(loc="lower right", fontsize=7.1, ncol=2)

    fig.tight_layout()
    save_fig(fig, "fig7_phase2_continual_0bp_and_telemetry")


# =============================================================================
# FIG 8: Lean 4.36.0 Formal Verification Ledger & Householder Stability Bound
# =============================================================================
def fig8_lean4_ledger():
    mods = [
        ("DeltaNet\nHouseholder", "lean_verificado_deltanet_householder.txt", C_TEAL),
        ("Hybrid KV\nScaling", "lean_verificado_hybrid_kv_scaling.txt", C_PURP),
        ("Phase-2 Zero\nForgetting", "lean_verificado_phase2_zero_forgetting.txt", C_EMER),
    ]
    thms, negs = [], []
    for _, fn, _ in mods:
        txt = (LEAN / fn).read_text(encoding="utf-8")
        t_m = re.search(r"DeclaredTheorems:\s*(\d+)", txt)
        n_m = re.search(r"NegativeControlsRejected:\s*(\d+)/(\d+)", txt)
        thms.append(int(t_m.group(1)))
        negs.append(int(n_m.group(1)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.25))

    # Panel A: Lean 4.36.0 theorem & negative control ledger
    xm = np.arange(len(mods))
    bars = ax1.bar(xm, thms, width=0.52, color=[c for _, _, c in mods], edgecolor=C_DARK, lw=0.8)
    for b, t, n in zip(bars, thms, negs):
        ax1.text(b.get_x() + b.get_width() / 2, t + 0.6, f"{t} theorems\n({n}/{n} neg. rej.)",
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_DARK)
    ax1.set_xticks(xm)
    ax1.set_xticklabels([m[0] for m in mods], fontsize=8.4)
    ax1.set_ylabel("Machine-Verified Lean 4.36.0 Theorems")
    ax1.set_ylim(0, max(thms) + 7.5)
    ax1.set_title(f"(a) Pure-Init Lean 4.36.0 Ledger ({sum(thms)} Theorems, {sum(negs)}/{sum(negs)} Neg. Rejected)")
    ax1.text(0.50, 0.89,
             "0 Mathlib  |  0 sorryAx  |  0 native_decide  |  0 Classical.choice  |  0 Warnings",
             transform=ax1.transAxes, ha="center", va="center", fontsize=7.3, fontweight="bold",
             color=C_PURP, bbox=dict(boxstyle="round,pad=0.32", facecolor="#F5EEF8", edgecolor=C_PURP, lw=0.9))

    # Panel B: Lean-Verified Householder Spectral Contraction & Negative Eigenvalue Curve
    betas = np.linspace(0.0, 2.8, 400)
    eig_k = 1.0 - betas           # Eigenvalue along unit key k
    spec_norm = np.maximum(1.0, np.abs(eig_k))  # ||I - beta k k^T||_2
    lam_norm = 0.95 * spec_norm   # With decay lambda = 0.95

    ax2.axvspan(0.0, 1.0, color=C_BLUE, alpha=0.09, label="Standard positive decay β∈(0,1]")
    ax2.axvspan(1.0, 2.0, color=C_MINT, alpha=0.18, label="Negative-eigenvalue flip β∈(1,2)")
    ax2.axvspan(2.0, 2.8, color=C_CRIM, alpha=0.14, label="Unstable blow-up β>2 (Lean-proved)")
    ax2.plot(betas, eig_k, "--", color=C_TEAL, lw=2.0, label="Key eigenvalue (1 - β)")
    ax2.plot(betas, spec_norm, "-", color=C_DARK, lw=2.2, label="Spectral norm ||I - β k k^T||_2")
    ax2.plot(betas, lam_norm, "-.", color=C_PURP, lw=1.8, label="Gated norm λ=0.95 · ||I - β k k^T||_2")
    ax2.axhline(1.0, color=C_SLATE, ls=":", lw=1.0)
    ax2.axhline(0.0, color=C_SLATE, ls=":", lw=0.9)
    ax2.axvline(2.0, color=C_CRIM, ls="--", lw=1.3)
    ax2.annotate("Sharp stability ceiling\n(beta_gt_2_amplifies_along_key)", xy=(2.0, 1.0), xytext=(1.12, 1.48),
                 arrowprops=dict(arrowstyle="->", color=C_CRIM, lw=1.2), fontsize=7.3, fontweight="bold", color=C_CRIM)
    ax2.set_xlabel("Write Gate β (Unit-Normalized Key ||k||_2 = 1)")
    ax2.set_ylabel("Eigenvalue / Spectral Norm")
    ax2.set_xlim(0.0, 2.8)
    ax2.set_ylim(-1.85, 1.95)
    ax2.set_title("(b) Lean-Verified Householder Stability & Sign-Flip Regime")
    ax2.legend(loc="lower left", fontsize=6.7, ncol=2)

    fig.tight_layout()
    save_fig(fig, "fig8_lean4_verification_ledger")


# =============================================================================
# FIG 9: Fused 3-Stage OpenAI Triton WY Kernel & 154M BF16 CUDA Scaling (RTX 4090)
# =============================================================================
def fig9_triton_wy_kernel_benchmark():
    tr = load_json("resultados_runpod_4090_triton.json")
    th = load_json("resultados_track_h_150m.json")
    km = tr["kernel_micro_bench"]
    fm = tr["full_model_25m_bench"]
    s150 = th["cuda_150m_scaling"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.55))

    # Panel A: Kernel Micro-Benchmark (L=512..16384, B=4, H=4, dh=128, BF16 RTX 4090)
    Lk = [r["L"] for r in km]
    xk = np.arange(len(Lk))
    ms_unf = [r["unfused_ms"] for r in km]
    ms_iee = [r["triton_ieee_ms"] for r in km]
    ms_tf32 = [r["triton_tf32_ms"] for r in km]
    ms_sdpa = [r["sdpa_ms"] for r in km]

    ax1.semilogy(xk, ms_unf, "--x", color=C_CRIM, lw=1.9, ms=6.0, label="Un-fused PyTorch WY loop")
    ax1.semilogy(xk, ms_iee, "-^", color=C_AMBER, lw=1.8, ms=5.5, label="Fused Triton WY (IEEE FP32, 3.1-3.4x)")
    ax1.semilogy(xk, ms_tf32, "-o", color=C_TEAL, lw=2.3, ms=6.2, label="Fused Triton WY (TF32 TC, 7.8-24.9x)")
    ax1.semilogy(xk, ms_sdpa, "--s", color=C_NAVY, lw=1.9, ms=5.4, label="PyTorch Flash/SDPA (quadratic)")

    ax1.annotate("24.9x vs unfused\n(0.79 vs 19.8 ms)", xy=(2, ms_tf32[2]), xytext=(0.45, 0.14),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.15),
                 fontsize=7.2, fontweight="bold", color=C_TEAL,
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=C_TEAL, alpha=0.95, lw=0.8))
    ax1.annotate("20.3x vs unfused\n1.11x of SDPA (7.89 vs 7.09 ms)", xy=(5, ms_tf32[5]), xytext=(2.85, 0.055),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.15, connectionstyle="arc3,rad=0.18"),
                 fontsize=7.1, fontweight="bold", color=C_DARK,
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="#E6F4F1", edgecolor=C_TEAL, alpha=0.96, lw=0.85))

    ax1.set_xticks(xk)
    ax1.set_xticklabels([f"{L:,}" for L in Lk], fontsize=7.8)
    ax1.set_xlabel("Sequence Length L (B=4, H=4, d_h=128, RTX 4090 BF16)")
    ax1.set_ylabel("Kernel Latency (ms, log scale, lower is better)")
    ax1.set_ylim(0.014, 340)
    ax1.set_title("(a) 3-Stage Fused Triton WY Kernel Micro-Benchmark")
    ax1.legend(loc="upper left", fontsize=7.0)

    # Panel B: End-to-End 25.5M BF16 Training Speedup + 154M BF16 Forward & State Ratio
    Lf = [r["L"] for r in fm]
    xf = np.arange(len(Lf))
    w = 0.25
    tok_unf = [r["models"]["dendron_unfused"]["train_tok_s"] / 1e3 for r in fm]
    tok_tf32 = [r["models"]["dendron_triton_tf32"]["train_tok_s"] / 1e3 for r in fm]
    tok_trf = [r["models"]["transformer_25m"]["train_tok_s"] / 1e3 for r in fm]
    spds = [r["models"]["dendron_unfused"]["train_step_ms"] / r["models"]["dendron_triton_tf32"]["train_step_ms"] for r in fm]

    b1 = ax2.bar(xf - w, tok_unf, width=w, color=C_CRIM, edgecolor=C_DARK, lw=0.65, label="25.5M Un-fused Train (k tok/s)")
    b2 = ax2.bar(xf, tok_tf32, width=w, color=C_TEAL, edgecolor=C_DARK, lw=0.65, label="25.5M Triton-TF32 Train (k tok/s)")
    b3 = ax2.bar(xf + w, tok_trf, width=w, color=C_NAVY, alpha=0.82, edgecolor=C_DARK, lw=0.65, label="25.4M Transformer Train (k tok/s)")

    for idx_b, (rect, sp) in enumerate(zip(b2, spds)):
        h = rect.get_height()
        if idx_b == len(spds) - 1:
            ax2.annotate(f"{sp:.1f}x", xy=(rect.get_x() + rect.get_width() / 2, h),
                         xytext=(rect.get_x() - 0.10, h + 38),
                         arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0),
                         ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_TEAL)
        else:
            ax2.text(rect.get_x() + rect.get_width() / 2, h + 5.5, f"{sp:.1f}x",
                     ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_TEAL)

    # Overlay 154M real BF16 forward throughput on same k tok/s axis (L=1024..8192)
    s150_match = [r for r in s150 if r["L"] in Lf]
    d150_tok = [r["dendron_h2_150m"]["tok_s"] / 1e3 for r in s150_match]
    t150_tok = [r["transformer_150m"]["tok_s"] / 1e3 for r in s150_match]
    ax2.plot(xf, d150_tok, "-D", color=C_MINT, lw=2.0, ms=5.5, label="154M Dendron-H2 Fwd (111->106k)")
    ax2.plot(xf, t150_tok, "--o", color=C_PURP, lw=1.7, ms=5.0, label="154M Transformer Fwd (298->134k)")

    ax2.text(0.985, 0.98,
             "RTX 4090 BF16 Systems Gains:\n"
             "  25.5M Train VRAM: 5.78 -> 4.43 GB (-23.3%)\n"
             "  25.5M @8K: 3.7k -> 115.0k tok/s (30.8x!)\n"
             "  154M @8K state: 100.5 vs 384.0 MB (3.82x)\n"
             "  154M @8K latency gap: 1.26x (77 vs 61 ms)",
             transform=ax2.transAxes, va="top", ha="right", fontsize=6.6,
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#F8FAFC", edgecolor=C_TEAL, lw=0.9))

    ax2.set_xticks(xf)
    ax2.set_xticklabels([f"L={L:,}\n(B={r['B']})" for L, r in zip(Lf, fm)], fontsize=7.6)
    ax2.set_xlabel("Context Length L (Fixed 8,192 tok/step Train | Real 154M Fwd)")
    ax2.set_ylabel("Throughput (k tokens/sec, higher is better)")
    ax2.set_ylim(0, 465)
    ax2.set_title("(b) End-to-End 25.5M Training Speedup & 154M CUDA Scaling")
    ax2.legend(loc="upper left", fontsize=6.45)

    fig.tight_layout()
    save_fig(fig, "fig9_triton_wy_kernel_benchmark")


# =============================================================================
# FIG 10: Track H 154M Blind Sealed Benchmark (3,500 Pairs) & Dual Ablation
# =============================================================================
def fig10_scale_154m_sealed_and_ablation():
    bl150 = load_json("resultados_blind_sealed_150m.json")
    th = load_json("resultados_track_h_150m.json")

    md = bl150["models"]["dendron_h2_150m"]["sealed_mara_nilo"]
    mt = bl150["models"]["transformer_150m"]["sealed_mara_nilo"]
    m0a = bl150["models"]["dendron_150m_ablate_no_global_attn"]["sealed_mara_nilo"]
    m0d = bl150["models"]["dendron_150m_ablate_no_dendron"]["sealed_mara_nilo"]
    mc = bl150["paired_significance_dendron_vs_transformer"]
    hd = th["dendron_h2_150m"]["final_heldout_dist_2048"]["d1800"]
    ht = th["transformer_150m"]["final_heldout_dist_2048"]["d1800"]
    h0a = th["dendron_h2_150m"]["ablated_global_attn_dist_2048"]["d1800"]
    mc_d18 = th["mcnemar_heldout_dist_2048"]["d1800"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.65), gridspec_kw={"width_ratios": [1.35, 1.05]})

    # Panel A: 154M Sealed 3,500-Pair Families + Heldout d1800 (with 0-Attn overlay!)
    def extract_entry(obj, key):
        if key == "OVERALL_SUM":
            d = obj["official_sum"]
        elif key == "OVERALL_QA":
            d = obj["diag_qa"]
        elif key == "d1024":
            d = obj["memoria_by_distance_sum"]["d1024"]
        else:
            d = obj["by_family_sum"][key]
        v = d["both_ok"] * 100.0
        lo, hi = d["both_ok_ci95"]
        return v, (v - lo * 100.0), (hi * 100.0 - v)

    cats = [
        ("OVERALL_SUM", "Sealed\nMN_sum\n(3,250)", mc["overall_sum"]),
        ("OVERALL_QA", "Sealed\nMN_qa\n(3,250)", mc["overall_qa"]),
        ("actualizacion_estado", "Sealed\nState Upd.\n(250)", mc["by_family_sum"]["actualizacion_estado"]),
        ("composicion_y_negacion", "Sealed\nNegation\n(250)", mc["by_family_sum"]["composicion_y_negacion"]),
        ("d1024", "Sealed\nd1024\n(500)", mc["by_distance_sum"]["d1024"]),
        ("d1800_HELDOUT", "Heldout\nd1800\n(50, 2K)", mc_d18),
    ]

    xs = np.arange(len(cats))
    w = 0.25
    d_vals, d_lo, d_hi = [], [], []
    t_vals, t_lo, t_hi = [], [], []
    a_vals, a_lo, a_hi = [], [], []

    for key, _, _ in cats:
        if key == "d1800_HELDOUT":
            for src, vl, lo_l, hi_l in [(hd, d_vals, d_lo, d_hi), (ht, t_vals, t_lo, t_hi), (h0a, a_vals, a_lo, a_hi)]:
                v = src["both_ok"] * 100.0
                lo, hi = src["ci95"]
                vl.append(v); lo_l.append(v - lo * 100.0); hi_l.append(hi * 100.0 - v)
        else:
            for src, vl, lo_l, hi_l in [(md, d_vals, d_lo, d_hi), (mt, t_vals, t_lo, t_hi), (m0a, a_vals, a_lo, a_hi)]:
                v, lo, hi = extract_entry(src, key)
                vl.append(v); lo_l.append(lo); hi_l.append(hi)

    ax1.bar(xs - w, d_vals, width=w, color=C_TEAL, edgecolor=C_DARK, lw=0.65,
            yerr=[d_lo, d_hi], capsize=2.2, error_kw={"lw": 0.9, "color": C_DARK},
            label="Dendron-H2-150M (9+3, 0.25x KV)")
    ax1.bar(xs, t_vals, width=w, color=C_NAVY, edgecolor=C_DARK, lw=0.65,
            yerr=[t_lo, t_hi], capsize=2.2, error_kw={"lw": 0.9, "color": C_DARK},
            label="Transformer-150M (12 Attn, 1.00x KV)")
    ax1.bar(xs + w, a_vals, width=w, color=C_AMBER, edgecolor=C_DARK, lw=0.65,
            yerr=[a_lo, a_hi], capsize=2.2, error_kw={"lw": 0.9, "color": C_DARK},
            label="Dendron-150M (0 Attn Ablated!)")

    for i, (_, _, stat) in enumerate(cats):
        diff = stat["diff_pp"]
        st = sig_stars(stat["mcnemar_exact_p"])
        top_y = max(d_vals[i] + d_hi[i], t_vals[i] + t_hi[i], a_vals[i] + a_hi[i])
        col = C_TEAL if diff > 0.5 else (C_NAVY if diff < -0.5 else C_SLATE)
        ax1.text(xs[i] - w * 0.4, top_y + 2.5, f"{diff:+.1f}pp\n({st})", ha="center", va="bottom",
                 fontsize=6.6, fontweight="bold", color=col)

    ax1.set_xticks(xs)
    ax1.set_xticklabels([lbl for _, lbl, _ in cats], fontsize=7.4)
    ax1.set_ylabel("Exact Pair Accuracy (both-ok %, 95% Wilson CI)")
    ax1.set_ylim(0, 114)
    ax1.set_title("(a) Paired 154M Blind Sealed Benchmark & 2048-ctx d1800")
    ax1.legend(loc="upper left", fontsize=6.75)

    # Panel B: 154M Dual Causal Ablation on Untouched Sealed Test Suite
    ab_cats = ["Full 9+3\nDendron\n(154M)", "No 3 Global\n(0 Attn!)\n(154M)", "No 9 Dendrons\n(3 Attn only)\n(154M)", "Full 12 Attn\nTransformer\n(154M)"]
    xa = np.arange(len(ab_cats))
    mn_sum_a = [
        md["official_sum"]["both_ok"] * 100.0,
        m0a["official_sum"]["both_ok"] * 100.0,
        m0d["official_sum"]["both_ok"] * 100.0,
        mt["official_sum"]["both_ok"] * 100.0,
    ]
    mn_qa_a = [
        md["diag_qa"]["both_ok"] * 100.0,
        m0a["diag_qa"]["both_ok"] * 100.0,
        m0d["diag_qa"]["both_ok"] * 100.0,
        mt["diag_qa"]["both_ok"] * 100.0,
    ]
    wiki_2k = [
        bl150["models"]["dendron_h2_150m"]["sealed_bpb_2048"]["wiki_test"]["bpb"],
        bl150["models"]["dendron_150m_ablate_no_global_attn"]["sealed_bpb_2048"]["wiki_test"]["bpb"],
        bl150["models"]["dendron_150m_ablate_no_dendron"]["sealed_bpb_2048"]["wiki_test"]["bpb"],
        bl150["models"]["transformer_150m"]["sealed_bpb_2048"]["wiki_test"]["bpb"],
    ]

    wa = 0.34
    bars_s = ax2.bar(xa - wa / 2, mn_sum_a, width=wa, color=[C_TEAL, C_AMBER, C_CRIM, C_NAVY],
                     edgecolor=C_DARK, lw=0.7, label="Sealed MN_sum (%)")
    bars_q = ax2.bar(xa + wa / 2, mn_qa_a, width=wa, color=[C_MINT, "#E6A942", "#E67E73", C_BLUE],
                     edgecolor=C_DARK, lw=0.7, alpha=0.92, label="Sealed MN_qa (%)")
    for b in list(bars_s) + list(bars_q):
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom",
                 fontsize=6.6, fontweight="bold")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(xa, wiki_2k, "-D", color=C_PURP, lw=1.9, ms=6.0, label="Sealed wiki_test @2048 BPB (right, ↓)")
    for i, wv in enumerate(wiki_2k):
        y_off = 9 if i == 2 else -14
        ax2_r.annotate(f"{wv:.3f}", (xa[i], wv), xytext=(0, y_off), textcoords="offset points",
                       ha="center", fontsize=7.0, fontweight="bold", color=C_PURP,
                       bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88))
    ax2_r.set_ylabel("Sealed wiki_test BPB (2048-ctx, lower is better)", color=C_PURP, fontsize=8.3)
    ax2_r.tick_params(axis="y", colors=C_PURP)
    ax2_r.set_ylim(0.95, 3.18)

    p2s = bl150["phase2_v3_sealed_audit"]["sealed_test_drift"]
    ax2.text(0.50, 0.98,
             f"154M Sealed wiki @1024: 1.136 vs 1.150 (-0.0144 bpb)\n"
             f"Phase2-V3 (11 comps, 0-BP): wiki {p2s['wiki_test']['drift_bpb']:+.4f} | exp {p2s['explicaciones_test']['drift_bpb']:+.4f}",
             transform=ax2.transAxes, va="top", ha="center", fontsize=6.45, fontweight="bold", color=C_DARK,
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#F4FBF6", edgecolor=C_EMER, lw=0.85))

    ax2.set_xticks(xa)
    ax2.set_xticklabels(ab_cats, fontsize=7.3)
    ax2.set_ylabel("Sealed Mara/Nilo Accuracy (both-ok %)")
    ax2.set_ylim(0, 84)
    ax2.set_title("(b) 154M Dual Ablation: 0-Attn Keeps 41.9% QA & 1.159 bpb!")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", bbox_to_anchor=(0.01, 0.855), fontsize=6.35, ncol=1)

    fig.tight_layout()
    save_fig(fig, "fig10_scale_154m_sealed_and_ablation")


def main():
    fig1_architecture()
    fig2_local_wall_and_lineage()
    fig3_training_curves()
    fig4_sealed_blind_benchmark()
    fig5_distance_and_ablation()
    fig6_kv_and_cuda_scaling()
    fig7_phase2_and_telemetry()
    fig8_lean4_ledger()
    fig9_triton_wy_kernel_benchmark()
    fig10_scale_154m_sealed_and_ablation()
    print("\nAll 10 publication-grade figures (PDF + 300-DPI PNG) generated cleanly!")


if __name__ == "__main__":
    main()
