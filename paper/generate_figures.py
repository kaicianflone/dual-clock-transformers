"""Generate 6 sequential, publication-grade vector PDF (and preview PNG) figures directly from `paper/master_data.json`.
Zero hand-entered metrics where locked JSON arrays exist; clean academic typography & Okabe-Ito colorblind-safe palette.
v3 revision updates:
  - Fig 1a: Explicit `no SSMax` disclosure on matched Full-RoPE + LSD; explicit `3s*` cohort tags.
  - Fig 1b: Accurate `Same-Carry Ctrl (Total Corruption)` label + exact `0/3,850 D4H; 0/1,326 Full-RoPE` annotation.
  - Fig 2b: Measured terminology (`Low-Rank Carry Subspace`, empirical margin boundary `a+b-d ≈ 4.5`, Full-RoPE parity note).
  - Fig 3a: Exact `48.2%` literal trailing-digit fraction (`311/645`) vs `48.4%` total `TF-Dig - AR` gap.
  - Fig 4a: Do NOT plot undefined `n_valid = 0` points as `0.0%` for Full-RoPE `j >= 6`; add zero-shot propagated-carry markers (`a_{j-1}+b_{j-1}=9`).
  - Fig 5b: Disclose bimodal `[0%, 0%, 64%]` Full-Residual cascade split directly in legend.
  - Fig 6a-e: Staged vs. fused readout titles; calibrated 262k-token out-of-sample-mu English PPL ablation (vs 10 random draws + Top/Bottom-8 PCA).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

PAPER_DIR = Path(__file__).resolve().parent
FIG_DIR = PAPER_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Computer Modern Roman"],
    "mathtext.fontset": "cm",
    "font.size": 9.2,
    "axes.titlesize": 10.2,
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE = "#0072B2"
C_DARKBLUE = "#004B7A"
C_ORANGE = "#E69F00"
C_VERM = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GRAY = "#6C757D"
C_DARK = "#222222"


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_fig1(m: dict) -> None:
    """Figure 1: (a) Mixed-LM Language-Extrapolation Frontier, (b) 3-Way Causal Carry Dissociation."""
    fig, (axA, axB) = plt.subplots(
        1, 2, figsize=(11.6, 4.45), gridspec_kw={"width_ratios": [1.02, 1.24], "wspace": 0.24}
    )

    refs = m["option_1_to_1i_refs"]
    d10 = m["option_1j_10seed_ci"]
    f22 = m["ssmax_2x2_factorial"]["arms"]

    pr8_ppl = refs["pr8_full_rope_msd"]["fw_ppl"]
    fr_no_x, fr_no_y = f22["full_rope_no_ssmax"]["fw_ppl"]["mean"], f22["full_rope_no_ssmax"]["ood_9d"]["mean"]
    fr_ss_x, fr_ss_y = f22["full_rope_ssmax"]["fw_ppl"]["mean"], f22["full_rope_ssmax"]["ood_9d"]["mean"]
    dh_no_x, dh_no_y = f22["d4h_no_ssmax"]["fw_ppl"]["mean"], f22["d4h_no_ssmax"]["ood_9d"]["mean"]
    dh_ss_x, dh_ss_y = f22["d4h_ssmax"]["fw_ppl"]["mean"], f22["d4h_ssmax"]["ood_9d"]["mean"]

    pts = [
        ("Full-RoPE + MSD\n(orig, 2s)", pr8_ppl, refs["pr8_full_rope_msd"]["9d"],
         C_GRAY, "s", 54, (22, 11), "left"),
        ("Full-RoPE + LSD\n(3s*, −SSMax)", fr_no_x, fr_no_y,
         C_VERM, "D", 66, (20, -2), "left"),
        ("Full-RoPE + LSD\n(3s*, +SSMax)", fr_ss_x, fr_ss_y,
         "#A63603", "D", 74, (-4, 22), "right"),
        ("Pure NoPE + SSMax\n+ Abacus16 (orig, 2s)", refs["option_1c_nope_ssmax_30m"]["fw_ppl"],
         refs["option_1c_nope_ssmax_30m"]["ood2"], C_ORANGE, "^", 76, (-2, -26), "right"),
        ("1L w=2 SW-RoPE\n+ Abacus16 (2s)", refs["option_1d_sw1_w2_30m"]["fw_ppl"],
         refs["option_1d_sw1_w2_30m"]["ood2"], C_SKY, "v", 62, (16, 40), "left"),
        ("Digit-Mask +\nAbacus16 (orig, 2s)", refs["option_1e_digit_masked_30m"]["fw_ppl"],
         refs["option_1e_digit_masked_30m"]["ood2"], C_GREEN, "P", 74, (-6, -28), "center"),
        (r"Fourier $\mathbb{Z}_{24}$" + "\nOnly (orig, 3s)",
         refs["option_1g_arm_stats"]["fourier_ring_abacus24"]["fineweb_edu_val_ppl"]["mean"],
         refs["option_1g_arm_stats"]["fourier_ring_abacus24"]["ood_plus2_9d_acc"]["mean"],
         C_PURPLE, "p", 70, (-12, 24), "right"),
        ("Pure IsoRoPE\n(MFFC-6, 3s)",
         refs["option_1h_arm_stats"]["E_pure_isorope_mffc"]["fineweb_edu_val_ppl"]["mean"],
         refs["option_1h_arm_stats"]["E_pure_isorope_mffc"]["ood_plus2_9d_acc"]["mean"],
         "#7F58AF", "h", 66, (16, 4), "left"),
        ("Dual-Clock D4H\n(3s*, −SSMax)", dh_no_x, dh_no_y,
         C_SKY, "o", 80, (22, -4), "left"),
        ("Dual-Clock D4H\n(10-seed, +SSMax)", d10["fineweb_edu_val_ppl"]["mean"],
         d10["ood_9d_ar"]["mean"], C_BLUE, "o", 86, (26, -3), "left"),
        ("Dual-Clock D4H\n(3s*, +SSMax)", dh_ss_x, dh_ss_y,
         C_DARKBLUE, "*", 180, (24, 15), "left"),
    ]

    axA.axvspan(22.05, fr_ss_x, color="#EAF4FB", alpha=0.35, zorder=0)
    axA.axvline(pr8_ppl, color=C_GRAY, linestyle="--", lw=0.95, alpha=0.75, zorder=1)
    axA.text(pr8_ppl + 0.04, 100, f"Full-RoPE MSD\n({pr8_ppl:.2f} PPL)", fontsize=6.8,
             color="#555555", va="top", ha="left")
    # 2x2 factorial vector arrows showing Log-SSMax effect on Full-RoPE vs Dual-Clock
    axA.annotate("", xy=(fr_ss_x + 0.03, fr_ss_y + 0.2), xytext=(fr_no_x - 0.03, fr_no_y + 0.2),
                 arrowprops=dict(arrowstyle="->", color="#A63603", lw=1.2, ls="--"), zorder=3)
    axA.annotate("", xy=(dh_ss_x + 0.02, dh_ss_y - 1.8), xytext=(dh_no_x - 0.02, dh_no_y + 1.8),
                 arrowprops=dict(arrowstyle="->", color=C_DARKBLUE, lw=1.2, ls="--"), zorder=3)

    for lbl, x, y, col, mk, sz, off, ha in pts:
        axA.scatter([x], [y], c=col, marker=mk, s=sz, edgecolors="white", linewidths=0.7, zorder=4)
        axA.annotate(
            lbl, (x, y), xytext=off, textcoords="offset points", fontsize=6.4,
            color=C_DARK, ha=ha, va="center",
            fontweight=("bold" if ("Dual-Clock" in lbl or "+SSMax" in lbl) else "normal"),
            arrowprops=dict(arrowstyle="-", color="#888888", lw=0.6, shrinkA=1, shrinkB=3),
        )

    axA.errorbar(
        [d10["fineweb_edu_val_ppl"]["mean"]], [d10["ood_9d_ar"]["mean"]],
        yerr=[d10["ood_9d_ar"]["ci95_half"]], fmt="none", ecolor=C_BLUE,
        elinewidth=1.4, capsize=3, zorder=3,
    )
    axA.set_xlim(22.05, 25.38)
    axA.set_ylim(-8, 106)
    axA.set_xlabel("Held-Out English FineWeb-Edu Val PPL  (lower is better)")
    axA.set_ylabel("Unseen 9-Digit (+2) OOD Exact Match (%)")
    axA.set_title("(a) Mixed-LM Frontier & 2×2 Log-SSMax Separation (30M)", fontweight="bold", pad=8)
    axA.grid(alpha=0.22)

    casc9 = m["option_1k_cascade"]["d4h"]["9d"]
    ms = [1, 2, 3, 4]
    xb = np.arange(len(ms))
    w = 0.165

    das_v = [casc9[f"m{k}"]["das_ar"]["mean"] for k in ms]
    frc_v = [casc9[f"m{k}"]["forced_digit"]["mean"] for k in ms]
    cln_v = [casc9[f"m{k}"]["das_clean_kv_down"]["mean"] for k in ms]
    sam_v = [100.0 - casc9[f"m{k}"]["same_carry_unch"]["mean"] for k in ms]
    rnd_v = [casc9[f"m{k}"]["rand_ctrl"]["mean"] for k in ms]

    axB.bar(xb - 2 * w, das_v, w, label="Frozen-6d DAS Patch (Free AR)", color=C_BLUE)
    axB.bar(xb - 1 * w, frc_v, w, label="Forced Flipped Digit (No Patch)", color=C_ORANGE)
    axB.bar(xb + 0 * w, cln_v, w, label="DAS Patch (L5–L8 KV Intact) + Forced Clean Digit", color=C_GREEN)
    axB.bar(xb + 1 * w, sam_v, w, label="Same-Carry Ctrl (Total Corruption; Spurious Flip ≤1.5%)", color=C_PURPLE)
    axB.bar(xb + 2 * w, rnd_v, w, label="Random Orthogonal Subspace Ctrl", color=C_GRAY)

    for xi, v in zip(xb - 2 * w, das_v):
        axB.text(xi, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.3, color=C_DARKBLUE, fontweight="bold")
    for xi, v in zip(xb - 1 * w, frc_v):
        axB.text(xi, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.3, color="#8C510A")
    for xi in xb:
        axB.text(xi, 1.5, "0%", ha="center", va="bottom", fontsize=7.2, color=C_GREEN, fontweight="bold")

    axB.annotate(
        "0.0% across all m (0/6,922 D4H ±SSMax;\n0/2,622 Full-RoPE ±SSMax 6d–9d):\nPatched L5–L8 KV alone\ncannot cascade without\nthe flipped output digit",
        xy=(2.0, 6.5), xytext=(2.48, 38.5), ha="center", va="center",
        fontsize=6.7, color=C_GREEN, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor=C_GREEN, alpha=0.95, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.1, connectionstyle="arc3,rad=-0.12"),
    )

    axB.set_xticks(xb)
    axB.set_xticklabels([f"m={k}\n({k+1} cols)" for k in ms])
    axB.set_ylim(0, 113)
    axB.set_ylabel("Exact Multi-Column Cascade / Corruption (%)")
    axB.set_title("(b) 3-Way Carry Propagation Dissociation (9d OOD, D4H 3s*)", fontweight="bold", pad=8)
    axB.grid(axis="y", alpha=0.22)
    axB.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=True, fontsize=7.0)

    save_fig(fig, "fig1_hero_dissociation_and_pareto")


def make_fig2() -> None:
    """Figure 2: Dual-Clock Coordinate Systems + Candidate Working-Memory Loop (Preview of Sec. 5.3)."""
    fig, (axL, axR) = plt.subplots(
        1, 2, figsize=(11.8, 4.15), gridspec_kw={"width_ratios": [1.06, 1.04], "wspace": 0.08}
    )
    axL.set_xlim(0, 10.4)
    axL.set_ylim(0, 6.4)
    axL.axis("off")

    axR.set_xlim(0, 11.2)
    axR.set_ylim(0, 6.4)
    axR.axis("off")

    def box(ax, x, y, w, h, text, fc, ec="#222222", fw="normal", fs=7.1, tc="#111111"):
        r = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.10,rounding_size=0.16",
            facecolor=fc, edgecolor=ec, linewidth=1.1,
        )
        ax.add_patch(r)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, fontweight=fw, color=tc, linespacing=1.28)

    axL.set_title("(a) Dual-Clock Positional Architecture (D4H)", fontweight="bold", pad=6)
    box(
        axL, 0.3, 0.30, 9.8, 0.92,
        r"Input Token Embedding  $+$  Fourier Ring $\mathbb{Z}_{24}$ (hybrid D4H; omitted in Pure-IsoRoPE)" + "\n"
        r"Digit indicator $m_t \in \{0,1\}$; text clock $p_{\mathrm{text}}$ freezes on digits; $p_d$ resets per number",
        "#F4F6F8", ec="#555555", fs=6.9,
    )
    box(
        axL, 0.3, 1.72, 9.8, 1.18,
        r"Layers 1–2: Digit-Masked Text RoPE ($\theta = 10{,}000$) + Log-SSMax" + "\n"
        r"Non-digits rotated by $p_{\mathrm{text}}$  |  Digits receive identity $I$ (NoPE)" + "\n"
        r"$\rightarrow$ Preserves English syntax; operator '+' / '=' offsets invariant to operand length",
        "#E6F2FA", ec=C_BLUE, fs=6.9,
    )
    box(
        axL, 0.3, 3.42, 4.7, 1.56,
        "Layers 3–8 (Heads 1–4):\n"
        "Modality-Isolated Digit-RoPE\n"
        r"($\theta = 250$; digits $\rightarrow$ digits only;" + "\n"
        r"per-doc shift $s_d \in \mathbb{Z}$ cancels)",
        "#E8F7F0", ec=C_GREEN, fs=6.9,
    )
    box(
        axL, 5.4, 3.42, 4.7, 1.56,
        "Layers 3–8 (Heads 5–8):\n"
        "Global NoPE + Log-SSMax\n"
        r"($q$ scaled by $1 + s_h\log n_i$;" + "\n"
        "cross-modal attention bridge)",
        "#FFF4E0", ec=C_ORANGE, fs=6.9,
    )
    box(
        axL, 0.7, 5.42, 9.0, 0.68,
        r"RMSNorm  $\rightarrow$  Tied LM Head ($V = 8{,}192$ forced single-digit BPE)",
        "#F4F6F8", ec="#555555", fw="bold", fs=7.0,
    )

    arr = dict(arrowstyle="->", color="#333333", lw=1.15)
    axL.annotate("", xy=(5.2, 1.66), xytext=(5.2, 1.28), arrowprops=arr)
    axL.annotate("", xy=(2.65, 3.36), xytext=(4.0, 2.96), arrowprops=arr)
    axL.annotate("", xy=(7.75, 3.36), xytext=(6.4, 2.96), arrowprops=arr)
    axL.annotate("", xy=(4.2, 5.36), xytext=(2.65, 5.04), arrowprops=arr)
    axL.annotate("", xy=(6.2, 5.36), xytext=(7.75, 5.04), arrowprops=arr)

    axR.set_title("(b) Candidate Hybrid Working-Memory Loop (Sec. 5.3)", fontweight="bold", pad=6)
    box(
        axR, 0.3, 4.78, 9.2, 1.22,
        r"Discrete Context (Symbolic Memory):  $a_j, b_j$, and emitted digit $d_{j-1}$" + "\n"
        r"Consistent with linear margin:  $a_{j-1} + b_{j-1} - d_{j-1} \approx 4.5$  (Eq. 2)",
        "#FFF4E0", ec=C_ORANGE, fs=6.9,
    )
    box(
        axR, 0.3, 2.74, 9.2, 1.44,
        r"Layer 4 Residual Stream ($d = 512$):  Low-Rank Carry Subspace" + "\n"
        r"8D DAS Subspace $Q$ (1.56% dims; 1D in staged s4209*; $\cos(Q, \Delta\mu_c)=0.84$)" + "\n"
        r"Interchange flips $c_j \rightarrow c_j'$ (81.6% 10-seed 9d; 79.1% propagated carries)",
        "#E6F2FA", ec=C_BLUE, fw="bold", fs=6.6,
    )
    box(
        axR, 0.3, 0.68, 4.35, 1.38,
        "Layers 5–8 Readout:\n"
        r"Emit LSD digit" + "\n"
        r"$d_j = (a_j + b_j + c_j) \;\mathrm{mod}\; 10$",
        "#E8F7F0", ec=C_GREEN, fs=7.0,
    )
    box(
        axR, 5.15, 0.68, 4.35, 1.38,
        r"Next Step ($j + 1$):" + "\n"
        r"Appends $d_j$ to context;" + "\n"
        "Patched L5–L8 KV alone:\n"
        "0.0% cascade (also Full-RoPE)",
        "#FCEAE6", ec=C_VERM, fs=6.7,
    )

    axR.annotate("", xy=(4.9, 4.24), xytext=(4.9, 4.72), arrowprops=arr)
    axR.annotate("", xy=(2.48, 2.12), xytext=(3.6, 2.68), arrowprops=arr)
    axR.annotate("", xy=(5.08, 1.37), xytext=(4.72, 1.37), arrowprops=arr)
    axR.annotate(
        "", xy=(9.62, 5.38), xytext=(9.62, 1.37),
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=1.4, connectionstyle="arc3,rad=0.22"),
    )
    axR.text(10.52, 3.38, "Discrete token\nfeedback loop", fontsize=7.0, color=C_VERM,
             fontweight="bold", ha="center", va="center", rotation=90)

    save_fig(fig, "fig2_dual_clock_architecture")


def make_fig3_stopping(m: dict) -> None:
    """Figure 3 (Sec 4.3): (a) 10-Seed Extrapolation & Stopping Gap, (b) Per-Seed 12d Digit-Correct vs AR."""
    fig, (axA, axB) = plt.subplots(
        1, 2, figsize=(11.6, 4.05), gridspec_kw={"width_ratios": [1.05, 1.05], "wspace": 0.24}
    )

    per = m["option_1j_10seed_per_seed"]
    lens_a = ["8d", "9d", "10d", "11d", "12d", "16d"]
    xa = np.arange(len(lens_a))
    ar_mat = np.array([
        [r["8d"], r["9d"], r["10d"], r["11d"], r["12d_ar"], r["16d_ar"]]
        for r in per
    ])
    ar_med = np.median(ar_mat, axis=0)
    ar_mean = np.mean(ar_mat, axis=0)

    rng = np.random.default_rng(7)
    for j in range(len(lens_a)):
        jit = rng.uniform(-0.13, 0.13, size=len(per))
        axA.scatter(
            np.full(len(per), j) + jit, ar_mat[:, j], s=22,
            color=C_SKY, alpha=0.75, edgecolors=C_BLUE, linewidths=0.5, zorder=3,
        )

    axA.plot(xa, ar_med, "o-", lw=2.2, color=C_DARKBLUE, label="10-Seed Median (AR = TF-Stop)", zorder=5)
    axA.plot(xa, ar_mean, "s--", lw=1.6, color=C_BLUE, label="10-Seed Mean (AR = TF-Stop)", zorder=4)

    tf_12 = float(np.mean([r["12d_tf_dig"] for r in per]))
    tf_16 = float(np.mean([r["16d_tf_dig"] for r in per]))
    axA.plot([4, 5], [tf_12, tf_16], "^:", lw=2.1, markersize=7.5, color=C_VERM,
             label="10-Seed Mean TF-Digits-Only (All Digits Right)", zorder=6)

    axA.annotate(
        f"+{tf_12 - ar_mean[4]:.1f} pp stopping gap\n(48.2% literal trailing digits)",
        xy=(4.0, tf_12 + 1.5), xytext=(2.82, 86.0), ha="center",
        fontsize=7.1, color=C_VERM, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=C_VERM, alpha=0.92, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=1.0),
    )
    axA.annotate(
        f"+{tf_16 - ar_mean[5]:.1f} pp\n(74.5% lost)",
        xy=(5.0, tf_16 + 1.5), xytext=(4.52, 50.0), ha="center",
        fontsize=7.1, color=C_VERM, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=C_VERM, alpha=0.92, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=1.0),
    )

    axA.set_xticks(xa)
    axA.set_xticklabels(lens_a)
    axA.set_ylim(-5, 108)
    axA.set_ylabel("Unconditional Exact Match Accuracy (%)")
    axA.set_xlabel("Operand Digit Length (10 Independent 30M D4H Seeds)")
    axA.set_title("(a) 10-Seed Reliability & Stopping Gap (8d–16d)", fontweight="bold", pad=8)
    axA.grid(alpha=0.22)
    axA.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1, fontsize=7.3, frameon=True)

    seeds_lbl = [f"s{r['seed']}" for r in per]
    ar12 = np.array([r["12d_ar"] for r in per])
    tfd12 = np.array([r["12d_tf_dig"] for r in per])
    lost12 = np.maximum(0.0, tfd12 - ar12)
    xb = np.arange(len(per))

    axB.bar(xb, ar12, 0.62, color=C_BLUE, label="AR Exact Match (= TF-Stop)")
    axB.bar(xb, lost12, 0.62, bottom=ar12, color=C_VERM, alpha=0.82,
            label="Lost to Extra Trailing Digits (TF-Dig − AR)")
    axB.annotate("s4207: 61.5% digits right,\n41.5 pp lost to trailing digits",
                 xy=(6, 61.5), xytext=(2.4, 69.0), ha="center", fontsize=7.1, color=C_VERM, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=C_VERM, alpha=0.94, lw=0.8),
                 arrowprops=dict(arrowstyle="->", color=C_VERM, lw=1.0))
    axB.annotate("s4208: 54.5% AR\n(only 3/200 trailing errors)",
                 xy=(7, 56.5), xytext=(7.2, 76.0), ha="center", fontsize=7.1, color=C_DARKBLUE, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=C_DARKBLUE, alpha=0.94, lw=0.8),
                 arrowprops=dict(arrowstyle="->", color=C_DARKBLUE, lw=1.0))

    axB.set_xticks(xb)
    axB.set_xticklabels(seeds_lbl, rotation=30, ha="right", fontsize=7.8)
    axB.set_ylim(0, 86)
    axB.set_ylabel("12-Digit Exact Match (%)")
    axB.set_xlabel("Independent 30M D4H Training Seed")
    axB.set_title("(b) Per-Seed 12d Digit-Correct vs. Termination Loss", fontweight="bold", pad=8)
    axB.grid(axis="y", alpha=0.22)
    axB.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, fontsize=7.3, frameon=True)

    save_fig(fig, "fig3_10seed_stopping")


def make_fig4_contrast(m: dict) -> None:
    """Figure 4 (Sec 5.2): Complete 2x2 Architecture x Log-SSMax Mechanistic Contrast (3 paired seeds)."""
    fig, (axA, axB) = plt.subplots(
        1, 2, figsize=(11.8, 4.65), gridspec_kw={"width_ratios": [1.08, 1.14], "wspace": 0.21}
    )

    f22 = m["ssmax_2x2_factorial"]["arms"]
    tr_d_ss = f22["d4h_ssmax"]["transfer"]
    tr_d_no = f22["d4h_no_ssmax"]["transfer"]
    tr_f_ss = f22["full_rope_ssmax"]["transfer"]
    tr_f_no = f22["full_rope_no_ssmax"]["transfer"]
    loc = m["option_1k_local_controls"]
    ext = m["v3_extended_controls"]["per_seed"]

    lens = ["6d", "8d", "9d", "10d", "12d", "16d"]
    xl = np.arange(len(lens))

    d_ss_all = [tr_d_ss[k]["das_r8_valid_all"]["mean"] for k in lens]
    d_ss_ge6 = [tr_d_ss[k]["das_r8_valid_j_ge_6"]["mean"] for k in lens[1:]]
    d_no_ge6 = [tr_d_no[k]["das_r8_valid_j_ge_6"]["mean"] for k in lens[1:]]
    d_no_6d = tr_d_no["6d"]["das_r8_valid_all"]["mean"]
    f_ss_all = [tr_f_ss[k]["das_r8_valid_all_available"]["mean"] for k in lens]
    f_no_all = [tr_f_no[k]["das_r8_valid_all_available"]["mean"] for k in lens]

    prop_9d = float(np.mean([ext[f"30m_D4H_s{s}"]["propagated_carry_transfer"]["9d_prop1"]["frozen_r8_opp"]["flip_pct"] for s in (4201, 4208, 4209)]))
    prop_12d = float(np.mean([ext[f"30m_D4H_s{s}"]["propagated_carry_transfer"]["12d_prop1"]["frozen_r8_opp"]["flip_pct"] for s in (4201, 4208, 4209)]))

    axA.plot(xl, d_ss_all, "o-", lw=2.1, color=C_DARKBLUE, label="D4H +SSMax (All j)")
    axA.plot(xl[1:], d_ss_ge6, "s--", lw=1.7, color=C_BLUE, label=r"D4H +SSMax ($j \geq 6$)")
    axA.plot(xl, [d_no_6d] + d_no_ge6, "^-", lw=1.8, color=C_SKY, label=r"D4H −SSMax (6d / $j \geq 6$)")
    axA.scatter(
        [2, 4, 5],
        [
            loc["strict_9d_j_ge_7_r8"]["mean"],
            loc["strict_12d_j_ge_8_r8"]["mean"],
            loc["strict_16d_j_ge_8_r8"]["mean"],
        ],
        marker="*", s=135, color=C_GREEN, edgecolors="white", linewidths=0.6, zorder=6,
        label=r"D4H +SSMax ($j \geq 7/8$)",
    )
    axA.scatter(
        [2.08, 4.08],
        [prop_9d, prop_12d],
        marker="D", s=52, color=C_PURPLE, edgecolors="white", linewidths=0.6, zorder=7,
        label=r"D4H Propagated ($a+b=9$)",
    )

    axA.plot(xl, f_ss_all, "o-", lw=2.0, color="#A63603", label=r"Full-RoPE +SSMax (All $j$)")
    axA.plot(xl, f_no_all, "x--", lw=1.8, color=C_VERM, label=r"Full-RoPE −SSMax (All $j$)")
    # Honest N/A annotation for both Full-RoPE arms at j >= 6
    axA.annotate(
        r"Full-RoPE $\pm$SSMax $j \geq 6$: N/A" + "\n" + r"($n_{\mathrm{val}} = 2/900$ each; OOD collapse)",
        xy=(2.3, 6.0), xytext=(2.55, 6.0), ha="center", va="center",
        fontsize=6.5, color="#8C2D04", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.23", facecolor="#FFF5F0", edgecolor=C_VERM, alpha=0.94, lw=0.8),
    )
    axA.annotate(
        r"noisy $j\leq 5$" + "\n" + r"$n=[4,32,3]$",
        xy=(5.0, f_no_all[-1]), xytext=(4.55, 51.0), ha="center", va="center",
        fontsize=6.2, color="#8C2D04",
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.85),
    )
    axA.axvline(0.5, color=C_GRAY, linestyle=":", lw=1.1)
    axA.text(0.58, 102, r"Train $\leq 7$d | OOD $\geq 8$d $\rightarrow$", fontsize=7.1, color="#555555", va="top")

    axA.set_xticks(xl)
    axA.set_xticklabels(lens)
    axA.set_ylim(-5, 108)
    axA.set_ylabel("Conditional Zero-Shot Carry Flip (%)")
    axA.set_xlabel("Evaluation Problem Length (Trained Strictly on 4–7 Digits)")
    axA.set_title("(a) Frozen 6d-Trained DAS Transfer (L4, r=8, 2×2 3s*)", fontweight="bold", pad=8)
    axA.grid(alpha=0.22)
    axA.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2, fontsize=6.5, frameon=True)

    cats = [
        "6d ID\nExact Acc",
        "6d Best-L\nDAS Flip",
        "6d ID\nm=2 Casc.",
        "9d OOD\nm=2 Casc.",
        "9d Same-Carry\nUnchanged",
    ]
    arm_keys = ["full_rope_no_ssmax", "full_rope_ssmax", "d4h_no_ssmax", "d4h_ssmax"]
    arm_labels = [
        "Full-RoPE −SSMax",
        "Full-RoPE +SSMax",
        "Dual-Clock D4H −SSMax",
        "Dual-Clock D4H +SSMax",
    ]
    arm_cols = [C_VERM, "#A63603", C_SKY, C_DARKBLUE]
    vals_2x2 = []
    for ak in arm_keys:
        a = f22[ak]
        vals_2x2.append([
            a["id_acc"]["mean"],
            a["best_layer_6d_das"]["mean"],
            a["casc_6d_m2_das"]["mean"],
            a["casc_9d_m2_das"]["mean"],
            a["casc_9d_m2_same"]["mean"],
        ])

    xb = np.arange(len(cats))
    w = 0.195
    offs = [-1.5 * w, -0.5 * w, +0.5 * w, +1.5 * w]
    for off, col, lbl, vec in zip(offs, arm_cols, arm_labels, vals_2x2):
        axB.bar(xb + off, vec, w, color=col, label=lbl, edgecolor="white", linewidth=0.5)
        for xi, v in enumerate(vec):
            if xi == 0:
                continue
            axB.text(xi + off, v + 1.4, f"{v:.0f}", ha="center", va="bottom",
                     fontsize=5.9, color=col if col != C_SKY else C_BLUE,
                     fontweight=("bold" if col == C_DARKBLUE else "normal"))
    axB.text(0.0, 102.0, "99.9–100.0%\n(all 4 tied)", ha="center", va="bottom",
             fontsize=6.2, color=C_DARK, fontweight="bold")

    axB.set_xticks(xb)
    axB.set_xticklabels(cats, fontsize=7.4)
    axB.set_ylim(0, 114)
    axB.set_ylabel("Percentage (%)")
    axB.set_title("(b) 2×2 Factorial: Dual-Clock Architecture Drives Controllability", fontweight="bold", pad=8)
    axB.grid(axis="y", alpha=0.22)
    axB.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2, fontsize=6.7, frameon=True)

    save_fig(fig, "fig4_arch_contrast_transfer")


def make_fig5_cascade(m: dict) -> None:
    """Figure 5 (Sec 5.3): (a) Cross-Length 3-Col Cascade (6d-16d), (b) Bidirectional 0->1 vs 1->0 Control (9d)."""
    fig, (axA, axB) = plt.subplots(
        1, 2, figsize=(11.6, 4.10), gridspec_kw={"width_ratios": [1.08, 1.0], "wspace": 0.24}
    )

    nds = ["6d", "9d", "12d", "16d"]
    xa = np.arange(len(nds))
    casc_d = m["option_1k_cascade"]["d4h"]

    seed_specs = [
        (2, 4209, C_DARKBLUE, "o-", "s4209* (r=1 L4 axis)", [+2.6, +2.6, +2.8, +2.8]),
        (0, 4201, C_BLUE, "s-", "s4201* (r=4 L4)", [+2.6, +3.0, +2.8, +2.8]),
        (1, 4208, C_GREEN, "^-", "s4208* (r=8 L4)", [-6.8, -6.8, -6.8, -6.8]),
    ]
    for idx_s, s, col, mk, short_lbl, y_offs in seed_specs:
        ys = [casc_d[nd]["m2"]["das_ar_per_seed"][idx_s] for nd in nds]
        nvals = [casc_d[nd]["m2"]["n_valid"][idx_s] for nd in nds]
        lbl = f"{short_lbl}; n={min(nvals)}–{max(nvals)}/100"
        axA.plot(xa, ys, mk, lw=2.2, color=col, label=lbl)
        for xi, v, dy in zip(xa, ys, y_offs):
            axA.text(xi, v + dy, f"{v:.0f}%", ha="center", va="bottom" if dy > 0 else "top",
                     fontsize=7.5, color=col, fontweight="bold")

    fro_6 = m["option_1k_cascade"]["full_rope"]["6d"]["m2"]["das_ar"]["mean"]
    fro_9 = m["option_1k_cascade"]["full_rope"]["9d"]["m2"]["das_ar"]["mean"]
    axA.plot([0, 1], [fro_6, fro_9], "x--", lw=1.9, color=C_VERM,
             label=r"Full-RoPE + LSD 3s* mean (12d/16d $n_{\mathrm{val}}\approx 0$, N/A)")
    axA.text(0.0, fro_6 + 3.2, f"{fro_6:.0f}%", ha="center", fontsize=7.5, color=C_VERM, fontweight="bold")
    axA.text(1.0, fro_9 + 3.2, f"{fro_9:.0f}%", ha="center", fontsize=7.5, color=C_VERM, fontweight="bold")

    axA.set_xticks(xa)
    axA.set_xticklabels(nds)
    axA.set_ylim(-5, 112)
    axA.set_ylabel("Conditional Exact 3-Column (m=2) Cascade (%)")
    axA.set_xlabel("Evaluation Problem Length (Frozen 6d DAS Subspace)")
    axA.set_title("(a) Cross-Length 3-Column Cascade Transfer (6d–16d)", fontweight="bold", pad=8)
    axA.grid(alpha=0.22)
    axA.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1, fontsize=7.2, frameon=True)

    casc9 = casc_d["9d"]
    ms = [0, 1, 2, 3, 4]
    xb = np.arange(len(ms))
    w = 0.28
    v01 = [casc9[f"m{k}"]["das_ar_0to1"]["mean"] for k in ms]
    v10 = [casc9[f"m{k}"]["das_ar_1to0"]["mean"] for k in ms]
    v_full = [casc9[f"m{k}"]["full_res_ar"]["mean"] for k in ms]

    axB.bar(xb - w, v01, w, color=C_BLUE, label=r"DAS Inject Carry ($0 \rightarrow 1$)")
    axB.bar(xb, v10, w, color=C_SKY, label=r"DAS Extinguish Carry ($1 \rightarrow 0$)")
    axB.bar(xb + w, v_full, w, color=C_GRAY, label="Full-Residual Patch (bimodal mean: [0%, 0%, 56–68%])")
    for xi, (a, b, c) in enumerate(zip(v01, v10, v_full)):
        axB.text(xi - w, a + 1.5, f"{a:.0f}%", ha="center", va="bottom", fontsize=6.9, color=C_DARKBLUE, fontweight="bold")
        axB.text(xi, b + 1.5, f"{b:.0f}%", ha="center", va="bottom", fontsize=6.9, color=C_BLUE)
        axB.text(xi + w, c + 1.5, f"{c:.0f}%", ha="center", va="bottom", fontsize=6.8, color="#444444")

    axB.set_xticks(xb)
    axB.set_xticklabels(["m=0\n(no-prop)", "m=1\n(2 cols)", "m=2\n(3 cols)", "m=3\n(4 cols)", "m=4\n(5 cols)"])
    axB.set_ylim(0, 112)
    axB.set_ylabel("Conditional Exact Cascade (%)")
    axB.set_xlabel("Cascade Chain Length m (9-Digit OOD, D4H 3s* Mean)")
    axB.set_title("(b) Bidirectional Control vs. Full-Residual Patching", fontweight="bold", pad=8)
    axB.grid(axis="y", alpha=0.22)
    axB.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1, fontsize=7.2, frameon=True)

    save_fig(fig, "fig5_cascade_cross_length")


def make_fig6_geometry(m: dict) -> None:
    """Figure 6 (Sec 5.4-5.5): (a-c) L1-L8 Layer Geometry & Readout Depth; (d-e) Partial Necessity Ablation & Calibrated English PPL."""
    fig = plt.figure(figsize=(11.8, 6.35))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.08, 1.04], hspace=0.46, wspace=0.28, top=0.89)

    layers = [f"L{i}" for i in range(1, 9)]
    xl = np.arange(8)
    seeds = (4201, 4208, 4209)
    titles = [
        "(a) s4201*: Fused L4 Readout",
        "(b) s4208*: Early L3 Readout",
        "(c) s4209*: Staged L5 Readout (1D at L4)",
    ]
    handles_top, labels_top = None, None
    for col_i, (s, ttl) in enumerate(zip(seeds, titles)):
        ax = fig.add_subplot(gs[0, col_i])
        ls = m["option_1k_layers"][f"30m_D4H_s{s}"]
        ll = m["v3_forensic_controls"]["per_seed"][f"30m_D4H_s{s}"]["logit_lens_9d"]["by_layer"]
        r1 = [ls[l]["r1_9d"] for l in layers]
        r4 = [ls[l]["r4_9d"] for l in layers]
        r8 = [ls[l]["r8_9d"] for l in layers]
        fc = [ls[l]["full_copy_9d"] for l in layers]
        lld = [ll[l]["logit_lens_top1_digit_pct"] for l in layers]
        ax.plot(xl, r1, "o-", lw=2.0, color=C_BLUE, label="DAS r=1 (9d)")
        ax.plot(xl, r4, "s-", lw=1.7, color=C_GREEN, label="DAS r=4 (9d)")
        ax.plot(xl, r8, "^-", lw=1.7, color=C_PURPLE, label="DAS r=8 (9d)")
        ax.plot(xl, fc, "x--", lw=1.6, color=C_VERM, label="Full Residual Copy")
        ax.plot(xl, lld, "d:", lw=1.5, color=C_ORANGE, label="Logit-Lens Digit Top-1")
        ax.set_xticks(xl)
        ax.set_xticklabels(layers, fontsize=8)
        ax.set_ylim(-4, 109)
        ax.set_title(ttl, fontsize=9.1, fontweight="bold", pad=6)
        if col_i == 0:
            ax.set_ylabel("9d OOD Flip / Copy / Lens (%)")
            handles_top, labels_top = ax.get_legend_handles_labels()
        ax.grid(alpha=0.22)
    fig.legend(handles_top, labels_top, loc="upper center", bbox_to_anchor=(0.5, 0.995),
               ncol=5, fontsize=7.6, frameon=True)

    axD = fig.add_subplot(gs[1, 0:2])
    loc = m["option_1k_local_controls"]["per_seed"]
    groups = ["6d ID\n(s4201* / s4208* / s4209*)", "9d OOD\n(s4201* / s4208* / s4209*)", "12d OOD\n(s4201* / s4208* / s4209*)"]
    keys_nec = ["necessity_ablation_r8_6d", "necessity_ablation_r8_9d", "necessity_ablation_r8_12d"]
    xg = np.arange(len(groups))
    w = 0.20

    s4201_err = [loc["30m_D4H_s4201"][k]["ablate_das_subspace"]["overall_error_pct"] for k in keys_nec]
    s4208_err = [loc["30m_D4H_s4208"][k]["ablate_das_subspace"]["overall_error_pct"] for k in keys_nec]
    s4209_err = [loc["30m_D4H_s4209"][k]["ablate_das_subspace"]["overall_error_pct"] for k in keys_nec]
    rnd_err = [float(np.mean([loc[f"30m_D4H_s{s}"][k]["ablate_rand_subspace"]["overall_error_pct"] for s in seeds])) for k in keys_nec]

    axD.bar(xg - 1.5 * w, s4201_err, w, color=C_SKY, label="Ablate DAS 8D (s4201*)")
    axD.bar(xg - 0.5 * w, s4208_err, w, color=C_BLUE, label="Ablate DAS 8D (s4208*)")
    axD.bar(xg + 0.5 * w, s4209_err, w, color=C_DARKBLUE, label="Ablate DAS 8D (s4209*, staged L5 readout)")
    axD.bar(xg + 1.5 * w, rnd_err, w, color=C_GRAY, label="Ablate Random 8D Ctrl (3-seed mean)")

    for off, vals in zip((-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w), (s4201_err, s4208_err, s4209_err, rnd_err)):
        for xi, v in zip(xg + off, vals):
            axD.text(xi, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.2)

    axD.set_xticks(xg)
    axD.set_xticklabels(groups)
    axD.set_ylim(0, 44)
    axD.set_ylabel(r"Induced Error Rate (%)")
    axD.set_title(r"(d) L4 8D Partial-Necessity Ablation (255/256 Exact $\pm 1$ Flips; 147/147 on 6d/9d)",
                  fontsize=8.9, fontweight="bold", pad=6)
    axD.grid(axis="y", alpha=0.22)
    axD.legend(loc="upper left", ncol=2, fontsize=7.0, frameon=True)

    # Panel E: Calibrated 262k-token Out-of-Sample-mu English PPL Ablation (vs 10 Random 8D Draws + PCA Anchors)
    axE = fig.add_subplot(gs[1, 2])
    ext = m["v3_extended_controls"]["per_seed"]
    xe = np.arange(3)
    w2 = 0.27
    das_ppl = [ext[f"30m_D4H_s{s}"]["calibrated_english_ppl_ablation"]["das_r8_delta_pct"] for s in seeds]
    rnd_mean = [ext[f"30m_D4H_s{s}"]["calibrated_english_ppl_ablation"]["rand_r8_delta_mean_pct"] for s in seeds]
    rnd_sd = [ext[f"30m_D4H_s{s}"]["calibrated_english_ppl_ablation"]["rand_r8_delta_sd_pct"] for s in seeds]
    bot_ppl = [ext[f"30m_D4H_s{s}"]["calibrated_english_ppl_ablation"]["bot8_pca_delta_pct"] for s in seeds]
    top_mean = float(np.mean([ext[f"30m_D4H_s{s}"]["calibrated_english_ppl_ablation"]["top8_pca_delta_pct"] for s in seeds]))

    axE.bar(xe - w2, das_ppl, w2, color=C_BLUE, label="DAS 8D")
    axE.bar(xe, rnd_mean, w2, yerr=rnd_sd, capsize=2.5, color=C_GRAY, label=r"10 Rand 8D ($\pm$SD)")
    axE.bar(xe + w2, bot_ppl, w2, color=C_GREEN, label="Bot-8 Eng. PCA")
    for xi, (dv, rv) in enumerate(zip(das_ppl, rnd_mean)):
        axE.text(xi - w2 - 0.04, dv + 0.06, f"+{dv:.2f}", ha="center", va="bottom", fontsize=5.8, color=C_DARKBLUE, fontweight="bold")
        axE.text(xi + 0.05, rv + 0.14, f"+{rv:.2f}", ha="center", va="bottom", fontsize=5.8, color="#444444")
    axE.text(0.5, 0.94, f"Top-8 Eng. PCA anchor:\n+{top_mean:.1f}% PPL (off-scale)",
             transform=axE.transAxes, ha="center", va="top", fontsize=6.3, color=C_VERM, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF5F0", edgecolor=C_VERM, alpha=0.92, lw=0.7))
    axE.set_xticks(xe)
    axE.set_xticklabels(["s4201*", "s4208*", "s4209*"])
    axE.set_ylim(0, 2.95)
    axE.set_ylabel("FW Val PPL Increase (%, 262k tok)")
    axE.set_title("(e) Calibrated English Overlap", fontsize=9.0, fontweight="bold", pad=6)
    axE.grid(axis="y", alpha=0.22)
    axE.legend(loc="upper right", bbox_to_anchor=(1.0, 0.76), fontsize=6.2, frameon=True)

    save_fig(fig, "fig6_layer_geometry_and_necessity")


def make_fig7_comparator(m: dict) -> None:
    """Figure 7 (Sec 5.3): Off-manifold forced-digit comparator heatmaps across all 3 synced D4H checkpoints."""
    ext = m["v3_extended_controls"]["per_seed"]
    seeds = (4201, 4208, 4209)
    s_vals = [5, 8, 9, 10, 14]
    d_vals = list(range(10))

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.55), sharey=True, gridspec_kw={"wspace": 0.11})
    im = None
    for idx, (ax, s) in enumerate(zip(axes, seeds)):
        grid = ext[f"30m_D4H_s{s}"]["eq2_comparator_grid"]
        mat = np.zeros((len(s_vals), len(d_vals)), dtype=float)
        for ri, sv in enumerate(s_vals):
            by_d = grid[f"s_{sv}"]["by_forced_dj"]
            for ci, dv in enumerate(d_vals):
                mat[ri, ci] = float(by_d[str(dv)]["pred_c1_pct"])

        im = ax.imshow(mat, cmap="Blues", vmin=0.0, vmax=100.0, aspect="auto")

        # Annotate exact percentage in every cell
        for ri, sv in enumerate(s_vals):
            for ci, dv in enumerate(d_vals):
                val = mat[ri, ci]
                tc = "white" if val >= 55.0 else "#1B1B1B"
                txt = "100" if val >= 99.5 else f"{val:.0f}"
                ax.text(ci, ri, txt, ha="center", va="center", fontsize=6.4, color=tc,
                        fontweight=("bold" if (sv - dv in (-1, 0, 9, 10)) else "normal"))
                # Outline valid arithmetic pairs (c=1 vs c=0) cleanly
                if sv - dv in (9, 10):
                    rect = patches.Rectangle((ci - 0.47, ri - 0.47), 0.94, 0.94,
                                             fill=False, edgecolor=C_GREEN, linewidth=1.6, zorder=4)
                    ax.add_patch(rect)
                elif sv - dv in (-1, 0):
                    rect = patches.Rectangle((ci - 0.47, ri - 0.47), 0.94, 0.94,
                                             fill=False, edgecolor=C_ORANGE, linewidth=1.6, zorder=4)
                    ax.add_patch(rect)

        # Overlay exact linear midpoint boundary d_j = s_j - 4.5 (clamped neatly to plot extent)
        bx = [sv - 4.5 for sv in s_vals]
        by = list(range(len(s_vals)))
        ax.plot(bx, by, "--", color=C_VERM, lw=1.9, marker="o", markersize=3.2, zorder=5)

        ax.set_xticks(d_vals)
        ax.set_xticklabels([str(d) for d in d_vals], fontsize=7.8)
        ax.set_xlabel(r"Forced Emitted Digit $d_j$", fontsize=8.5)
        ax.set_title(f"({chr(97 + idx)}) D4H s{s}* (n=30/row)", fontweight="bold", fontsize=9.2, pad=6)
        ax.set_xlim(-0.5, 9.5)
        ax.set_ylim(len(s_vals) - 0.5, -0.5)
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)

    axes[0].set_yticks(range(len(s_vals)))
    axes[0].set_yticklabels([f"$s_j = {sv}$" for sv in s_vals], fontsize=8.3)
    axes[0].set_ylabel(r"Column-$j$ Operand Sum $s_j = a_j + b_j$", fontsize=8.6)

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.022, pad=0.02)
    cbar.set_label(r"Predicted Outgoing Carry $c_{j+1} = 1$ (%)", fontsize=8.2)
    cbar.ax.tick_params(labelsize=7.6)

    # Bottom shared legend explaining valid boxes, off-manifold cells, and linear margin
    leg_handles = [
        patches.Patch(facecolor="none", edgecolor=C_GREEN, linewidth=1.6,
                      label=r"Valid Carry Pair ($s_j - d_j \in \{9,10\}$)"),
        patches.Patch(facecolor="none", edgecolor=C_ORANGE, linewidth=1.6,
                      label=r"Valid Non-Carry Pair ($s_j - d_j \in \{-1,0\}$)"),
        plt.Line2D([0], [0], color=C_VERM, lw=1.9, ls="--", marker="o", markersize=3.2,
                   label=r"Linear Midpoint Boundary ($a_j + b_j - d_j = 4.5$)"),
        patches.Patch(facecolor="#D6E6F4", edgecolor="#BBBBBB", linewidth=0.7,
                      label="Unboxed Cells: Off-Manifold (Impossible $d_j$)"),
    ]
    fig.legend(handles=leg_handles, loc="lower center", bbox_to_anchor=(0.48, -0.17),
               ncol=2, frameon=True, fontsize=7.3)

    save_fig(fig, "fig7_comparator_heatmap")


def main() -> None:
    m = json.loads((PAPER_DIR / "master_data.json").read_text(encoding="utf-8"))
    make_fig1(m)
    make_fig2()
    make_fig3_stopping(m)
    make_fig4_contrast(m)
    make_fig5_cascade(m)
    make_fig6_geometry(m)
    make_fig7_comparator(m)
    print("[figures] Generated all 7 publication vector PDFs + PNG previews in", FIG_DIR)


if __name__ == "__main__":
    main()
