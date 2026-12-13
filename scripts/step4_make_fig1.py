#!/usr/bin/env python3
"""Generate publication-grade vector Figure 1 (ActiveBatt-Agent Closed-Loop Architecture).

Outputs:
  - figures/fig1_framework.svg/.pdf/.png (350 DPI)
"""
from __future__ import annotations

import pathlib

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "mathtext.fontset": "dejavusans",
})


def box(ax, x, y, w, h, fc, ec, lw=1.4, rad=0.014, ls="-", zorder=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.004,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(p)
    return p


def arrow(ax, x1, y1, x2, y2, color="#334155", lw=1.55, rad=0.0, ls="-", zorder=6):
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=6.0,head_width=3.5",
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=zorder,
    )
    ax.add_patch(a)
    return a


def elbow_arrow(ax, pts, color="#334155", lw=1.55, ls="-", zorder=6):
    """Draw a clean orthogonal polyline ending in a crisp arrowhead (never crosses boxes)."""
    xs = [p[0] for p in pts[:-1]]
    ys = [p[1] for p in pts[:-1]]
    if len(pts) >= 2:
        # Draw all segments up to the start of the final segment
        ax.plot([p[0] for p in pts[:-1]], [p[1] for p in pts[:-1]], color=color, lw=lw, ls=ls, solid_capstyle="round", solid_joinstyle="round", zorder=zorder)
        x1, y1 = pts[-2]
        x2, y2 = pts[-1]
        arrow(ax, x1, y1, x2, y2, color=color, lw=lw, ls=ls, zorder=zorder)


def main() -> None:
    fig = plt.figure(figsize=(14.4, 6.8), dpi=350, facecolor="white")
    ax = fig.add_axes([0.008, 0.010, 0.984, 0.980])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    C_NAVY = "#1E3A5F"
    C_TEAL = "#0F766E"
    C_BLUE = "#1D4ED8"
    C_AMBER = "#B45309"
    C_CRIM = "#B91C1C"
    C_PURP = "#6D28D9"

    # Main top title
    ax.text(
        0.50, 0.972,
        "ActiveBatt-Agent: Strictly Causal Adaptive Sequential Stopping with Simultaneous Grid Conformal Calibration",
        ha="center", va="center", fontsize=12.0, fontweight="bold", color="#0F172A",
    )

    # Top Stage Containers: y in [0.285, 0.935] -> leaves clean feedback corridor [0.215, 0.278]!
    Y_BOT = 0.285
    H_TOP = 0.648

    # =========================================================================
    # STAGE 1: CAUSAL PREFIX ENCODER (Proposition 1)
    # =========================================================================
    box(ax, 0.012, Y_BOT, 0.208, H_TOP, fc="#F8FAFC", ec=C_NAVY, lw=1.6, rad=0.015)
    box(ax, 0.012, 0.880, 0.208, 0.053, fc=C_NAVY, ec=C_NAVY, lw=1.0, rad=0.011, zorder=3)
    ax.text(0.116, 0.9065, "1. Causal Prefix Encoder", ha="center", va="center", fontsize=9.6, fontweight="bold", color="white", zorder=4)

    box(ax, 0.024, 0.742, 0.184, 0.116, fc="#EFF6FF", ec="#93C5FD", lw=1.1, rad=0.011, zorder=3)
    ax.text(0.116, 0.833, "Multi-Chemistry Telemetry", ha="center", va="center", fontsize=8.6, fontweight="bold", color=C_NAVY, zorder=4)
    ax.text(0.116, 0.784, "13 datasets (961 cells)\nLi-ion, Zn-ion, Na-ion\n0.21 mAh – 58 Ah (~2.79×10$^5$×)", ha="center", va="center", fontsize=7.5, color="#1E293B", linespacing=1.28, zorder=4)

    arrow(ax, 0.116, 0.738, 0.116, 0.698, color=C_NAVY, lw=1.4)

    box(ax, 0.024, 0.470, 0.184, 0.222, fc="white", ec="#64748B", lw=1.1, rad=0.011, zorder=3)
    ax.text(0.116, 0.670, "Scale / Affine Invariance (Prop. 1)", ha="center", va="center", fontsize=8.1, fontweight="bold", color=C_NAVY, zorder=4)
    ax.text(
        0.032, 0.566,
        "• Primary discharge epoch & HWM\n"
        "• Affine voltage $V_{\\mathrm{aff},k}(u)$, $P=32$\n"
        "• Anchored capacity $q_{\\mathrm{rel},k}=Q_k/Q_{k_0}$\n"
        "• Scale-free $\\mathrm{CE}_k$ & C-rate $C_{\\mathrm{rate},k}$\n"
        "• Per-cycle temp mask $M_{T,k}\\in\\{0,1\\}$\n"
        "  (strictly per-cycle, zero lookahead)",
        ha="left", va="center", fontsize=7.2, color="#1E293B", linespacing=1.34, zorder=4,
    )

    arrow(ax, 0.116, 0.466, 0.116, 0.426, color=C_NAVY, lw=1.4)

    box(ax, 0.024, 0.304, 0.184, 0.118, fc="#E0F2FE", ec="#0284C7", lw=1.2, rad=0.011, zorder=3)
    ax.text(0.116, 0.398, "Prefix Tensors at $t_m \\in \\mathcal{T}$", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#0369A1", zorder=4)
    ax.text(
        0.116, 0.346,
        "$X_{\\mathrm{seq},1:t_m}\\in\\mathbb{R}^{t_m\\times 15}$ (causal seq)\n"
        "$X_{\\mathrm{tab},m}\\in\\mathbb{R}^{51}$ (5 feature groups)\n"
        "$\\mathcal{T}=\\{10,20,30,40,50,60,80,100\\}$",
        ha="center", va="center", fontsize=7.2, color="#0F172A", linespacing=1.30, zorder=4,
    )

    # =========================================================================
    # STAGE 2: DUAL-ENGINE FORECASTER & DETACHED 3-FOLD OOF SCALE HEAD
    # =========================================================================
    box(ax, 0.252, Y_BOT, 0.236, H_TOP, fc="#F0FDFA", ec=C_TEAL, lw=1.6, rad=0.015)
    box(ax, 0.252, 0.880, 0.236, 0.053, fc=C_TEAL, ec=C_TEAL, lw=1.0, rad=0.011, zorder=3)
    ax.text(0.370, 0.9065, "2. Dual-Engine & Detached Scale", ha="center", va="center", fontsize=9.5, fontweight="bold", color="white", zorder=4)

    # Two parallel engines (shifted slightly down to leave clean top bus at y=0.862!)
    box(ax, 0.264, 0.720, 0.102, 0.122, fc="white", ec=C_TEAL, lw=1.2, rad=0.011, zorder=3)
    ax.text(0.315, 0.818, "Causal-TCN", ha="center", va="center", fontsize=8.4, fontweight="bold", color=C_TEAL, zorder=4)
    ax.text(0.315, 0.764, "Left-padded\ndepthwise conv\n154,371 parameters\nreads $X_{\\mathrm{seq},1:t_m}$", ha="center", va="center", fontsize=6.9, color="#1E293B", linespacing=1.25, zorder=4)

    box(ax, 0.374, 0.720, 0.102, 0.122, fc="white", ec="#0369A1", lw=1.2, rad=0.011, zorder=3)
    ax.text(0.425, 0.818, "LightGBM", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#0369A1", zorder=4)
    ax.text(0.425, 0.764, "Per-checkpoint\nHuber GBDTs\n(8 checkpoints)\nreads $X_{\\mathrm{tab},m}$", ha="center", va="center", fontsize=7.0, color="#1E293B", linespacing=1.25, zorder=4)

    # Orthogonal non-crossing bus from Stage 1 Prefix Tensors -> gutter x=0.236 -> top bus y=0.861 -> TCN & LightGBM!
    elbow_arrow(ax, [(0.212, 0.372), (0.236, 0.372), (0.236, 0.785), (0.260, 0.785)], color=C_TEAL, lw=1.45)
    elbow_arrow(ax, [(0.212, 0.348), (0.230, 0.348), (0.230, 0.861), (0.425, 0.861), (0.425, 0.846)], color="#0369A1", lw=1.45)

    # Down arrows into Asymmetric Point Fusion
    arrow(ax, 0.315, 0.716, 0.315, 0.674, color=C_TEAL, lw=1.35)
    arrow(ax, 0.425, 0.716, 0.425, 0.674, color="#0369A1", lw=1.35)

    box(ax, 0.264, 0.525, 0.212, 0.144, fc="#CCFBF1", ec=C_TEAL, lw=1.2, rad=0.011, zorder=3)
    ax.text(0.370, 0.646, "Asymmetric Point Fusion & Disagreement", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#115E59", zorder=4)
    ax.text(
        0.370, 0.579,
        "$\\hat{\\mu}_L = 0.65\\,\\hat{\\mu}_{L,\\mathrm{LGB}} + 0.35\\,\\hat{\\mu}_{L,\\mathrm{TCN}}$  ($\\ln(1+L)$)\n"
        "$\\hat{\\mu}_S = 0.35\\,\\hat{\\mu}_{S,\\mathrm{LGB}} + 0.65\\,\\hat{\\mu}_{S,\\mathrm{TCN}}$  ($\\mathrm{SOH}(t_m+50)$)\n"
        "$\\Delta\\mu_{\\mathrm{epist}} = |\\hat{\\mu}_{L,\\mathrm{TCN}} - \\hat{\\mu}_{L,\\mathrm{LGB}}|$",
        ha="center", va="center", fontsize=7.15, color="#0F172A", linespacing=1.35, zorder=4,
    )

    arrow(ax, 0.370, 0.521, 0.370, 0.484, color=C_TEAL, lw=1.4)

    box(ax, 0.264, 0.304, 0.212, 0.176, fc="white", ec=C_PURP, lw=1.3, rad=0.011, zorder=3)
    ax.text(0.370, 0.458, "Detached Scale Head (3,626 parameters)", ha="center", va="center", fontsize=7.9, fontweight="bold", color=C_PURP, zorder=4)
    ax.text(
        0.370, 0.376,
        "Fitted strictly on 3-fold inner OOF\n"
        "residuals inside $\\mathcal{I}_{\\mathrm{dev}} = \\mathcal{I}_{\\mathrm{tr}} \\cup \\mathcal{I}_{\\mathrm{val}}$\n"
        "Input: $[X_{\\mathrm{tab},m},\\, \\Delta\\mu_{\\mathrm{epist}}/\\sigma_L] \\in \\mathbb{R}^{52}$\n"
        "Gaussian NLL $\\rightarrow (\\hat{\\sigma}_{L,m},\\,\\hat{\\sigma}_{S,m})$\n"
        "(Point forecasts strictly invariant)",
        ha="center", va="center", fontsize=7.1, color="#1E293B", linespacing=1.28, zorder=4,
    )

    # =========================================================================
    # STAGE 3: ACTIVE SEQUENTIAL STOPPING CONTROLLER (FittedQ / SimplexVoI)
    # =========================================================================
    box(ax, 0.518, Y_BOT, 0.216, H_TOP, fc="#FFFBEB", ec=C_AMBER, lw=1.6, rad=0.015)
    box(ax, 0.518, 0.880, 0.216, 0.053, fc=C_AMBER, ec=C_AMBER, lw=1.0, rad=0.011, zorder=3)
    ax.text(0.626, 0.9065, "3. Active Stopping Controller", ha="center", va="center", fontsize=9.5, fontweight="bold", color="white", zorder=4)

    box(ax, 0.530, 0.742, 0.192, 0.116, fc="white", ec="#D97706", lw=1.1, rad=0.011, zorder=3)
    ax.text(0.626, 0.835, "Causal 7-D State $s_{i,m}$", ha="center", va="center", fontsize=8.3, fontweight="bold", color=C_AMBER, zorder=4)
    ax.text(
        0.626, 0.783,
        "$[w_L,\\, w_S,\\, e_{\\mathrm{dis}},\\, \\delta\\mu_m,$\n"
        "$\\Delta w_m^+,\\, r_{\\max,m},\\, \\ln(1+d_{\\mathrm{OOD}})]^\\top$\n"
        "All strictly $\\mathcal{F}_{t_m}$-measurable",
        ha="center", va="center", fontsize=7.15, color="#1E293B", linespacing=1.28, zorder=4,
    )

    # Clean orthogonal connectors from Stage 2 -> Stage 3 gutter (x=0.500 & 0.506) -> Causal 7-D State!
    elbow_arrow(ax, [(0.480, 0.597), (0.500, 0.597), (0.500, 0.812), (0.526, 0.812)], color=C_TEAL, lw=1.45)
    elbow_arrow(ax, [(0.480, 0.392), (0.506, 0.392), (0.506, 0.782), (0.526, 0.782)], color=C_PURP, lw=1.45)

    arrow(ax, 0.626, 0.738, 0.626, 0.700, color=C_AMBER, lw=1.4)

    box(ax, 0.530, 0.520, 0.192, 0.175, fc="#FEF3C7", ec=C_AMBER, lw=1.3, rad=0.011, zorder=3)
    ax.text(0.626, 0.672, "Primary: FittedQ (Bellman DP)", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#92400E", zorder=4)
    ax.text(
        0.626, 0.614,
        "Backward induction on $\\mathcal{I}_{\\mathrm{dev}}$ OOF:\n"
        "$\\hat{A}_m^{\\mathrm{cont}}(\\tilde{s}_{i,m})=\\beta_m^\\top\\tilde{s}_{i,m}+b_m,\\;\\beta_m\\geq 0$\n"
        "Frozen $\\lambda_{\\mathrm{cost}}$ selected on $\\mathcal{I}_{\\mathrm{dev}}$",
        ha="center", va="center", fontsize=7.05, color="#1E293B", linespacing=1.30, zorder=4,
    )
    ax.plot([0.540, 0.712], [0.562, 0.562], color="#D97706", lw=0.8, ls="--", zorder=4)
    ax.text(
        0.626, 0.540,
        "Comparator: SimplexVoI ($w\\in\\Delta^4$, $R_{\\mathrm{VoI}}\\leq\\theta$)",
        ha="center", va="center", fontsize=6.9, style="italic", color="#78350F", zorder=4,
    )

    arrow(ax, 0.626, 0.516, 0.626, 0.470, color=C_AMBER, lw=1.4)

    # Decision Diamond
    cx, cy, dx, dy = 0.626, 0.388, 0.080, 0.076
    diam = Polygon(
        [(cx, cy + dy), (cx + dx, cy), (cx, cy - dy), (cx - dx, cy)],
        closed=True, facecolor="#FFF7ED", edgecolor="#EA580C", linewidth=1.6, zorder=4,
    )
    ax.add_patch(diam)
    ax.text(cx, cy + 0.013, "Stop now?", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#9A3412", zorder=5)
    ax.text(cx, cy - 0.020, "$\\hat{A}_m^{\\mathrm{cont}}\\leq 0$ or $m{=}7$", ha="center", va="center", fontsize=7.0, color="#7C2D12", zorder=5)

    # Clean dedicated CONTINUE feedback corridor at y = 0.242 (zero overlap with Stage boxes!)
    elbow_arrow(ax, [(cx, cy - dy), (cx, 0.242), (0.116, 0.242), (0.116, 0.298)], color="#EA580C", lw=1.55)
    ax.text(
        0.370, 0.242,
        "No (CONTINUE): cycle cell to next checkpoint $t_{m+1}$ (or natural EOL $\\tau_i = L_i$ if $t_{m+1} \\geq L_i$)",
        ha="center", va="center", fontsize=7.3, fontweight="bold", color="#C2410C",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFF7ED", ec="#F97316", lw=0.9), zorder=7,
    )

    # =========================================================================
    # STAGE 4: SIMULTANEOUS CONFORMAL GUARDRAIL (Theorem 2)
    # =========================================================================
    box(ax, 0.774, Y_BOT, 0.214, H_TOP, fc="#EFF6FF", ec=C_BLUE, lw=1.6, rad=0.015)
    box(ax, 0.774, 0.880, 0.214, 0.053, fc=C_BLUE, ec=C_BLUE, lw=1.0, rad=0.011, zorder=3)
    ax.text(0.881, 0.9065, "4. Conformal Calibration", ha="center", va="center", fontsize=9.5, fontweight="bold", color="white", zorder=4)

    box(ax, 0.786, 0.686, 0.190, 0.172, fc="white", ec=C_BLUE, lw=1.2, rad=0.011, zorder=3)
    ax.text(0.881, 0.834, "Trajectory-Supremum (Thm. 2)", ha="center", va="center", fontsize=8.1, fontweight="bold", color=C_BLUE, zorder=4)
    ax.text(
        0.881, 0.754,
        "Untouched $\\mathcal{I}_{\\mathrm{cal}}$ ($n_{\\mathrm{cal}}\\geq 10$/dataset):\n"
        "$S_j^{\\sup}=\\max_{m\\in\\mathcal{T}_j} s_{\\mathrm{joint}}(j,m)$\n"
        "$\\hat{q}_{1-\\alpha}^{\\mathrm{any}}=S_{(\\lceil(n_{\\mathrm{cal}}+1)(1-\\alpha)\\rceil)}^{\\sup}$\n"
        "Simultaneous over $\\mathcal{T}$ (exch.)",
        ha="center", va="center", fontsize=7.05, color="#1E293B", linespacing=1.30, zorder=4,
    )

    arrow(ax, 0.881, 0.682, 0.881, 0.646, color=C_BLUE, lw=1.4)

    box(ax, 0.786, 0.480, 0.190, 0.162, fc="#DBEAFE", ec="#1E40AF", lw=1.3, rad=0.011, zorder=3)
    ax.text(0.881, 0.619, "Output Prediction Intervals", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#1E3A8A", zorder=4)
    ax.text(
        0.881, 0.544,
        "Joint region $\\mathcal{C}_{\\mathrm{joint}}(x,\\tau_i)$:\n"
        "$[\\hat{\\mu}_{L,\\tau_i}\\pm\\hat{q}_{\\mathrm{joint}}^{\\mathrm{any}}\\hat{\\sigma}_{L,\\tau_i}]$\n"
        "$\\times\\,[\\hat{\\mu}_{S,\\tau_i}\\pm\\hat{q}_{\\mathrm{joint}}^{\\mathrm{any}}\\hat{\\sigma}_{S,\\tau_i}]$\n"
        "Life-only $\\mathcal{C}_L$: uses $\\hat{q}_{\\mathrm{life}}^{\\mathrm{any}}$",
        ha="center", va="center", fontsize=7.05, color="#0F172A", linespacing=1.28, zorder=4,
    )

    # Clean orthogonal YES arrow from Decision Diamond -> Output Prediction Intervals!
    elbow_arrow(ax, [(cx + dx, cy), (0.754, cy), (0.754, 0.561), (0.782, 0.561)], color=C_BLUE, lw=1.65)
    ax.text(
        0.754, 0.468, "Yes\nSTOP $\\tau_i$",
        ha="center", va="center", fontsize=7.1, fontweight="bold", color=C_BLUE,
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#93C5FD", lw=0.8), zorder=7,
    )

    box(ax, 0.786, 0.304, 0.190, 0.148, fc="#FEF2F2", ec=C_CRIM, lw=1.1, ls="--", rad=0.011, zorder=3)
    ax.text(0.881, 0.429, "Shift & Single-Policy Baselines", ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_CRIM, zorder=4)
    ax.text(
        0.794, 0.362,
        "• Policy-Specific Stopped-Score CP\n"
        "• Mondrian-Grid CP (per dataset)\n"
        "• Empirical RBF-WCP (external):\n"
        "  mass gate $\\sum w_j < 9 \\Rightarrow$ abstain",
        ha="left", va="center", fontsize=6.95, color="#1E293B", linespacing=1.28, zorder=4,
    )

    # =========================================================================
    # BOTTOM DATA-ISOLATION RAIL (4-WAY CELL-DISJOINT EVALUATION PROTOCOL)
    # =========================================================================
    box(ax, 0.012, 0.018, 0.976, 0.178, fc="#F8FAFC", ec="#475569", lw=1.3, ls="--", rad=0.013)
    ax.text(
        0.024, 0.174,
        "Four-Way Cell- & Protocol-Disjoint Evaluation Architecture (Zero Cross-Partition Overlap across All 5 Folds × 5 Seeds)",
        ha="left", va="center", fontsize=8.6, fontweight="bold", color="#0F172A",
    )

    box(ax, 0.024, 0.034, 0.365, 0.114, fc="#ECFDF5", ec="#059669", lw=1.2, rad=0.010, zorder=3)
    ax.text(0.2065, 0.126, "Development Pool $\\mathcal{I}_{\\mathrm{dev}} = \\mathcal{I}_{\\mathrm{tr}}\\,(48\\%) \\cup \\mathcal{I}_{\\mathrm{val}}\\,(12\\%)$",
            ha="center", va="center", fontsize=8.1, fontweight="bold", color="#065F46", zorder=4)
    ax.text(0.2065, 0.072, "Fits SafeStandardizer ($\\mathcal{I}_{\\mathrm{tr}}$), 6 base forecasters + Dual-Engine (early-stopped on $\\mathcal{I}_{\\mathrm{val}}$),\n3-fold inner OOF Detached Scale Head, FittedQ / SimplexVoI & frozen dev budget thresholds",
            ha="center", va="center", fontsize=7.1, color="#1E293B", linespacing=1.28, zorder=4)

    box(ax, 0.405, 0.034, 0.215, 0.114, fc="#DBEAFE", ec=C_BLUE, lw=1.2, rad=0.010, zorder=3)
    ax.text(0.5125, 0.126, "Calibration Holdout $\\mathcal{I}_{\\mathrm{cal}}$ (20%)",
            ha="center", va="center", fontsize=8.1, fontweight="bold", color="#1E3A8A", zorder=4)
    ax.text(0.5125, 0.072, "Strictly untouched by model/policy fit;\ncalibrates $\\hat{q}_{\\mathrm{joint}}^{\\mathrm{any}},\\hat{q}_{\\mathrm{life}}^{\\mathrm{any}}$, Policy-CP,\nand $\\min\\,n_{\\mathrm{cal}} \\geq 10$ per dataset",
            ha="center", va="center", fontsize=7.1, color="#1E293B", linespacing=1.28, zorder=4)

    box(ax, 0.636, 0.034, 0.165, 0.114, fc="#FEF3C7", ec=C_AMBER, lw=1.2, rad=0.010, zorder=3)
    ax.text(0.7185, 0.126, "Outer Test $\\mathcal{I}_{\\mathrm{te}}$ (20%)",
            ha="center", va="center", fontsize=8.1, fontweight="bold", color="#92400E", zorder=4)
    ax.text(0.7185, 0.072, "7-dataset CV ($n=778$)\n5-dataset Protocol-Group\n($n=527$, 234 groups)",
            ha="center", va="center", fontsize=7.1, color="#1E293B", linespacing=1.26, zorder=4)

    box(ax, 0.817, 0.034, 0.159, 0.114, fc="#FEE2E2", ec=C_CRIM, lw=1.2, rad=0.010, zorder=3)
    ax.text(0.8965, 0.126, "6 External Datasets",
            ha="center", va="center", fontsize=8.1, fontweight="bold", color="#991B1B", zorder=4)
    ax.text(0.8965, 0.072, "$n=183$ held-out cells\n(Na-ion, CALB, XJTU,\nMICH, CALCE, HNEI)",
            ha="center", va="center", fontsize=7.1, color="#1E293B", linespacing=1.26, zorder=4)

    for bx in (0.397, 0.628, 0.809):
        ax.text(bx, 0.091, "||", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#94A3B8", zorder=4)

    code_dir = pathlib.Path(__file__).resolve().parents[1]
    ws_fig = code_dir / "figures"
    ws_fig.mkdir(parents=True, exist_ok=True)

    fig.savefig(ws_fig / "fig1_framework.svg", facecolor="white", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(ws_fig / "fig1_framework.pdf", facecolor="white", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(ws_fig / "fig1_framework.png", dpi=350, facecolor="white", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("SUCCESS: Re-rendered polished vector Fig 1!")


if __name__ == "__main__":
    main()
